// argo_export: CPU-only exporter for Argo checkpoints.
// Built as a separate command; it never touches the GPU and never edits the
// legacy snapshot format. It links the original snapshot.cpp with
// ARGO_SNAPSHOT_HOST_TEST so host buffers pass through the same serializer.
#include "decoder.hpp"
#include "snapshot.hpp"
#include "pt_adapter.hpp"
#include "supply.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using argo::Config;
using argo::Span;
using argo::Supply;

const char* const kUsage =
    "usage:\n"
    "  argo_export pack-nf4|dequantize CFG BASE OUT\n"
    "  argo_export merge CFG BASE OUT PRECISION:R:ALPHA:TARGETS ADAPTER\n"
    "  argo_export export --config <file> --source <old snapshot> --out <new weights>\n"
    "      --again <second weights> [--train <file> ...] [--dev <file> ...]\n"
    "  argo_export make-old --config <file> --out <old snapshot> [--kind state|weights]\n"
    "      [--step <n>] [--cursor <n>] [--train <file> ...] [--dev <file> ...]\n"
    "  argo_export identity --config <file> [--snapshot <weights snapshot>]\n"
    "  argo_export --help\n"
    "\n"
    "export validates a legacy ARGOSNP1 snapshot signed either argo.weights.v1\n"
    "(step=0, cursor=0) or with the legacy argo-runner-1 signature derived from\n"
    "--config and --train/--dev, extracts the ordered BF16 weight blocks, writes\n"
    "an argo.weights.v1 snapshot at step=0/cursor=0, reads it back, writes a\n"
    "second snapshot from the read-back bytes, and verifies both files.\n";

struct ParamSpec {
    std::string name;
    uint64_t elements = 0;
    float sigma = 0.f;
};

std::vector<ParamSpec> make_params(const Config& c) {
    std::vector<ParamSpec> params;
    auto add = [&](std::string name, uint64_t out, uint64_t in, float sigma) {
        if (out == 0 || in == 0 || out > std::numeric_limits<uint64_t>::max() / in)
            throw std::runtime_error("invalid parameter shape: " + name);
        const uint64_t count = out * in;
        if (count > uint64_t((std::numeric_limits<int>::max)()))
            throw std::overflow_error("oversize parameter " + name);
        params.push_back({std::move(name), count, sigma});
    };
    const uint64_t w = uint64_t(c.width);
    const uint64_t f = uint64_t(c.ffn);
    const uint64_t d = uint64_t(c.dim());
    const uint64_t kv = uint64_t(c.kv());
    if (kv > (std::numeric_limits<uint64_t>::max() - w) / 2)
        throw std::runtime_error("qkv width overflow");
    const uint64_t qkv = w + 2 * kv;
    const float sigma = .02f / std::sqrt(2.f * float(c.layers));
    add("embedding", uint64_t(c.vocab), w, .02f);
    for (int i = 0; i < c.layers; ++i) {
        const std::string s = "layer." + std::to_string(i) + ".";
        add(s + "attn_norm", w, 1, 0.f);
        add(s + "qkv", qkv, w, .02f);
        add(s + "q_norm", d, 1, 0.f);
        add(s + "k_norm", d, 1, 0.f);
        add(s + "out", w, w, sigma);
        add(s + "ffn_norm", w, 1, 0.f);
        add(s + "gate_up", 2 * f, w, .02f);
        add(s + "down", w, f, sigma);
    }
    add("norm", w, 1, 0.f);
    return params;
}

uint16_t bf16_rne(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    if ((bits & 0x7f800000u) == 0x7f800000u) {
        if (bits & 0x007fffffu) return uint16_t((bits >> 16) | 0x0040u);
        return uint16_t(bits >> 16);
    }
    const uint32_t rounding = 0x7fffu + ((bits >> 16) & 1u);
    return uint16_t((bits + rounding) >> 16);
}

struct HostBuffers {
    std::vector<ParamSpec> params;
    std::vector<std::vector<uint8_t>> weights;
    std::vector<std::vector<uint8_t>> pem;
    std::vector<std::vector<uint8_t>> residual;

    HostBuffers(std::vector<ParamSpec> shape, bool full) : params(std::move(shape)) {
        weights.resize(params.size());
        if (full) {
            pem.resize(params.size());
            residual.resize(params.size());
        }
        for (size_t i = 0; i < params.size(); ++i) {
            const uint64_t bytes = params[i].elements * 2;
            if (bytes > uint64_t((std::numeric_limits<size_t>::max)()) ||
                params[i].elements > uint64_t((std::numeric_limits<size_t>::max)()))
                throw std::runtime_error("parameter block is too large for host memory: " + params[i].name);
            weights[i].resize(size_t(bytes));
            if (full) {
                pem[i].resize(size_t(bytes));
                residual[i].resize(size_t(params[i].elements));
            }
        }
    }

    std::vector<Span> weight_spans() {
        std::vector<Span> out;
        out.reserve(params.size());
        for (size_t i = 0; i < params.size(); ++i)
            out.push_back({params[i].name, weights[i].data(), weights[i].size()});
        return out;
    }

    std::vector<Span> state_spans() {
        if (pem.size() != params.size() || residual.size() != params.size())
            throw std::logic_error("full state buffers were not allocated");
        std::vector<Span> out = weight_spans();
        out.reserve(params.size() * 3);
        for (size_t i = 0; i < params.size(); ++i) {
            out.push_back({params[i].name + ".pem", pem[i].data(), pem[i].size()});
            out.push_back({params[i].name + ".residual", residual[i].data(), residual[i].size()});
        }
        return out;
    }
};

void init_weights(const Config& cfg, HostBuffers& buffers) {
    std::mt19937_64 random(cfg.seed);
    for (size_t pi = 0; pi < buffers.params.size(); ++pi) {
        const ParamSpec& p = buffers.params[pi];
        std::normal_distribution<float> gauss;
        std::vector<uint8_t>& out = buffers.weights[pi];
        for (uint64_t i = 0; i < p.elements; ++i) {
            // Matches Decoder::Impl: a fresh distribution per parameter and no
            // RNG draw when sigma == 0 (the ternary short-circuits in the old code).
            const float value = p.sigma ? gauss(random) * p.sigma : 1.f;
            const uint16_t bits = bf16_rne(value);
            out[size_t(i * 2)] = uint8_t(bits & 0xffu);
            out[size_t(i * 2) + 1] = uint8_t(bits >> 8);
        }
    }
}

void fill_state_pattern(HostBuffers& buffers) {
    for (size_t j = 0; j < buffers.params.size(); ++j) {
        const uint64_t count = buffers.params[j].elements;
        for (uint64_t i = 0; i < count; ++i) {
            const uint32_t v = (uint32_t(i) * 0x9e37u) ^ (uint32_t(j) * 0x45d9u) ^ 0x5a5au;
            buffers.pem[j][size_t(i * 2)] = uint8_t(v & 0xffu);
            buffers.pem[j][size_t(i * 2) + 1] = uint8_t((v >> 8) & 0xffu);
            buffers.residual[j][size_t(i)] =
                uint8_t(uint32_t(i) * 131u + uint32_t(j) * 17u + 7u);
        }
    }
}

void append_u32(std::vector<uint8_t>& out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(uint8_t((v >> (8 * i)) & 0xffu));
}

void append_u64(std::vector<uint8_t>& out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(uint8_t((v >> (8 * i)) & 0xffu));
}

struct TreeIdentity {
    std::string layout_sha256;
    std::string weights_sha256;
    std::string identity;
};

// Canonical identity: the layout digest covers block count, then for each
// ordered weight block: u32 LE name length, name bytes, u64 LE element count,
// u64 LE byte count. The weights digest covers all weight bytes concatenated in
// that same order. The identity is SHA-256 of the ASCII version tag and those
// three strings separated by LF, including a trailing LF.
TreeIdentity tree_identity(const Config& cfg, const std::vector<ParamSpec>& params,
                           const std::vector<std::vector<uint8_t>>& weights) {
    if (params.size() != weights.size()) throw std::logic_error("layout and weight count differ");
    std::vector<uint8_t> layout;
    append_u64(layout, uint64_t(params.size()));
    size_t total = 0;
    for (size_t i = 0; i < params.size(); ++i) {
        if (weights[i].size() != size_t(params[i].elements * 2))
            throw std::logic_error("weight block size disagrees with layout: " + params[i].name);
        if (params[i].name.size() > uint64_t((std::numeric_limits<uint32_t>::max)()))
            throw std::logic_error("parameter name is too long");
        append_u32(layout, uint32_t(params[i].name.size()));
        layout.insert(layout.end(), params[i].name.begin(), params[i].name.end());
        append_u64(layout, params[i].elements);
        append_u64(layout, uint64_t(weights[i].size()));
        if (total > (std::numeric_limits<size_t>::max)() - weights[i].size())
            throw std::overflow_error("total weight byte count overflows host memory");
        total += weights[i].size();
    }
    std::vector<uint8_t> all;
    all.reserve(total);
    for (const auto& w : weights) all.insert(all.end(), w.begin(), w.end());
    TreeIdentity out;
    out.layout_sha256 = argo::sha256_hex(layout.data(), layout.size());
    out.weights_sha256 = argo::sha256_hex(all.data(), all.size());
    const std::string text = "argo.weights.identity.v1\n" + cfg.signature() + "\n" +
                             out.layout_sha256 + "\n" + out.weights_sha256 + "\n";
    out.identity = argo::sha256_hex(text.data(), text.size());
    return out;
}

std::string json_escape(const std::string& text) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : text) {
        switch (c) {
        case '"': out << "\\\""; break;
        case '\\': out << "\\\\"; break;
        case '\b': out << "\\b"; break;
        case '\f': out << "\\f"; break;
        case '\n': out << "\\n"; break;
        case '\r': out << "\\r"; break;
        case '\t': out << "\\t"; break;
        default:
            if (c < 0x20) {
                static const char hex[] = "0123456789abcdef";
                out << "\\u00" << hex[c >> 4] << hex[c & 0xf];
            } else {
                out << static_cast<char>(c);
            }
        }
    }
    out << '"';
    return out.str();
}

std::string file_sha256(const std::string& path) {
    std::ifstream in(fs::u8path(path), std::ios::binary);
    if (!in) throw std::runtime_error("cannot open file for hashing: " + path);
    in.seekg(0, std::ios::end);
    const std::streamoff end = in.tellg();
    if (end < 0) throw std::runtime_error("cannot size file: " + path);
    in.seekg(0, std::ios::beg);
    std::string data(static_cast<size_t>(end), '\0');
    if (!data.empty()) {
        in.read(&data[0], static_cast<std::streamsize>(data.size()));
        if (in.gcount() != static_cast<std::streamsize>(data.size()))
            throw std::runtime_error("cannot read file: " + path);
    }
    return argo::sha256_hex(data.data(), data.size());
}

std::string runner_signature(const Config& cfg, const Supply& train, const Supply* dev) {
    std::string signature = "argo-runner-1";
    auto add = [&](const char* key, const std::string& value) {
        signature += '|';
        signature += key;
        signature += '=';
        signature += std::to_string(value.size());
        signature += ':';
        signature += value;
    };
    add("config", cfg.signature());
    add("train", train.signature());
    add("dev", dev ? dev->signature() : std::string("none"));
    if (signature.empty() || signature.size() > 4096 ||
        signature.find('\0') != std::string::npos)
        throw std::runtime_error("run signature is empty or exceeds snapshot limits");
    return signature;
}

uint32_t get32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
}

uint64_t get64(const uint8_t* p) {
    return uint64_t(get32(p)) | (uint64_t(get32(p + 4)) << 32);
}

struct OldHeader {
    std::string signature;
    uint64_t step = 0;
    uint64_t cursor = 0;
    uint64_t state_bytes = 0;
    uint32_t blocks = 0;
};

// Reads only the fixed header and signature. The original load_snapshot still
// validates the full file, block list, lengths, exact size and SHA-256 digest.
OldHeader read_old_header(const std::string& path) {
    std::ifstream in(fs::u8path(path), std::ios::binary);
    if (!in) throw std::runtime_error("cannot open old snapshot: " + path);
    uint8_t fixed[56];
    in.read(reinterpret_cast<char*>(fixed), sizeof(fixed));
    if (in.gcount() != static_cast<std::streamsize>(sizeof(fixed)))
        throw std::runtime_error("old snapshot: truncated fixed header");
    if (std::memcmp(fixed, "ARGOSNP1", 8) != 0)
        throw std::runtime_error("old snapshot: bad magic");
    const uint32_t version = get32(fixed + 8);
    const uint32_t header_bytes = get32(fixed + 12);
    const uint32_t flags = get32(fixed + 16);
    const uint32_t reserved = get32(fixed + 20);
    OldHeader h;
    h.step = get64(fixed + 24);
    h.cursor = get64(fixed + 32);
    h.state_bytes = get64(fixed + 40);
    h.blocks = get32(fixed + 48);
    const uint32_t signature_bytes = get32(fixed + 52);
    if (version != 1)
        throw std::runtime_error("old snapshot: unsupported version " + std::to_string(version));
    if (signature_bytes == 0 || signature_bytes > 4096)
        throw std::runtime_error("old snapshot: invalid signature length");
    if (header_bytes != 56 + signature_bytes)
        throw std::runtime_error("old snapshot: header size does not match signature length");
    if (flags != 0 || reserved != 0)
        throw std::runtime_error("old snapshot: unsupported header flags");
    if (h.blocks == 0 || h.blocks > 65535)
        throw std::runtime_error("old snapshot: invalid block count");
    h.signature.assign(signature_bytes, '\0');
    in.read(&h.signature[0], static_cast<std::streamsize>(signature_bytes));
    if (in.gcount() != static_cast<std::streamsize>(signature_bytes))
        throw std::runtime_error("old snapshot: truncated signature");
    if (h.signature.find('\0') != std::string::npos)
        throw std::runtime_error("old snapshot: signature contains NUL");
    return h;
}

std::string normalized_path(const std::string& text) {
    if (text.empty()) throw std::invalid_argument("path must not be empty");
    std::error_code ec;
    fs::path path = fs::weakly_canonical(fs::u8path(text), ec);
    if (ec) {
        ec.clear();
        path = fs::absolute(fs::u8path(text), ec);
        if (ec) path = fs::u8path(text);
    }
    std::string out = path.lexically_normal().u8string();
#ifdef _WIN32
    for (char& c : out)
        if (c >= 'A' && c <= 'Z') c = char(c - 'A' + 'a');
#endif
    return out;
}

bool is_nested(const std::string& child, const std::string& parent) {
    if (child.size() <= parent.size()) return false;
    if (child.compare(0, parent.size(), parent) != 0) return false;
    if (parent.back() == '/' || parent.back() == '\\') return true;
    const char sep = child[parent.size()];
    return sep == '/' || sep == '\\';
}

void require_absent_destination(const std::string& path, const char* role) {
    std::error_code ec;
    const fs::file_status status = fs::symlink_status(fs::u8path(path), ec);
    if (!ec) {
        if (status.type() != fs::file_type::not_found)
            throw std::runtime_error(std::string(role) + " already exists: " + path);
    } else if (ec != std::errc::no_such_file_or_directory) {
        throw std::runtime_error("cannot inspect " + std::string(role) + " '" + path +
                                 "': " + ec.message());
    }
    const fs::path parent = fs::u8path(path).parent_path();
    if (!parent.empty()) {
        ec.clear();
        const fs::file_status ps = fs::status(parent, ec);
        if (!ec && fs::exists(ps) && !fs::is_directory(ps))
            throw std::runtime_error(std::string(role) + " parent is not a directory: " + path);
    }
}

void preflight_export_paths(const std::string& source, const std::string& out,
                            const std::string& again) {
    if (out.empty() || again.empty() || source.empty())
        throw std::invalid_argument("export requires non-empty --source, --out and --again");
    const std::string nsource = normalized_path(source);
    const std::string nout = normalized_path(out);
    const std::string nagain = normalized_path(again);
    if (nout == nagain)
        throw std::runtime_error("--out and --again must be different paths");
    if (nout == nsource || nagain == nsource)
        throw std::runtime_error("output path conflicts with --source");
    if (is_nested(nout, nsource) || is_nested(nagain, nsource) ||
        is_nested(nsource, nout) || is_nested(nsource, nagain))
        throw std::runtime_error("output path conflicts with --source");
    if (is_nested(nagain, nout) || is_nested(nout, nagain))
        throw std::runtime_error("--out and --again must not contain one another");
    require_absent_destination(out, "output");
    require_absent_destination(again, "second output");
}

void preflight_make_old_path(const std::string& out) {
    if (out.empty()) throw std::invalid_argument("make-old requires non-empty --out");
    require_absent_destination(out, "output");
}

bool same_weights(const HostBuffers& a, const HostBuffers& b) {
    if (a.weights.size() != b.weights.size()) return false;
    for (size_t i = 0; i < a.weights.size(); ++i) {
        if (a.params[i].name != b.params[i].name ||
            a.params[i].elements != b.params[i].elements ||
            a.weights[i] != b.weights[i])
            return false;
    }
    return true;
}

struct Cleanup {
    std::vector<std::string> paths;
    bool armed = true;
    void disarm() { armed = false; }
    ~Cleanup() {
        if (!armed) return;
        for (const std::string& p : paths) {
            std::error_code ec;
            fs::remove(fs::u8path(p), ec);
        }
    }
};

void verify_readback(const std::string& path, HostBuffers& loaded,
                     const HostBuffers& expected, uint64_t& step, uint64_t& cursor) {
    step = 1;
    cursor = 1;
    auto spans = loaded.weight_spans();
    argo::load_snapshot(path, "argo.weights.v1", step, cursor, spans);
    if (step != 0 || cursor != 0)
        throw std::runtime_error("exported weights snapshot must have step=0 and cursor=0: " + path);
    if (!same_weights(loaded, expected))
        throw std::runtime_error("exported weights read-back differs from validated source weights: " + path);
}

struct Options {
    std::string command, config, source, out, again, snapshot, kind;
    std::vector<std::string> train, dev;
    std::optional<uint64_t> step, cursor;
    bool help = false;
};

void set_once(std::string& slot, std::string value, const std::string& option) {
    if (!slot.empty()) throw std::invalid_argument("duplicate option: " + option);
    slot = std::move(value);
}

uint64_t parse_u64(const std::string& text, const std::string& option) {
    if (text.empty()) throw std::invalid_argument("empty value for " + option);
    for (unsigned char c : text)
        if (c < '0' || c > '9')
            throw std::invalid_argument("invalid non-negative integer for " + option + ": " + text);
    uint64_t value = 0;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value, 10);
    if (parsed.ec != std::errc() || parsed.ptr != text.data() + text.size())
        throw std::invalid_argument("invalid non-negative integer for " + option + ": " + text);
    return value;
}

template <typename T>
void set_once(std::optional<T>& slot, T value, const std::string& option) {
    if (slot) throw std::invalid_argument("duplicate option: " + option);
    slot = std::move(value);
}

Options parse_options(int argc, char** argv) {
    Options opt;
    if (argc < 2) throw std::invalid_argument(std::string("missing command\n") + kUsage);
    opt.command = argv[1];
    if (opt.command == "--help" || opt.command == "-h" || opt.command == "help") {
        opt.help = true;
        return opt;
    }
    if (opt.command != "export" && opt.command != "make-old" && opt.command != "identity")
        throw std::invalid_argument("unknown command: " + opt.command + "\n" + kUsage);
    auto value = [&](int& i) -> std::string {
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + std::string(argv[i]));
        return argv[++i];
    };
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            opt.help = true;
            return opt;
        }
        bool used = false;
        if (arg == "--config") { set_once(opt.config, value(i), arg); used = true; }
        else if (arg == "--train" && opt.command != "identity") { opt.train.push_back(value(i)); used = true; }
        else if (arg == "--dev" && opt.command != "identity") { opt.dev.push_back(value(i)); used = true; }
        else if (arg == "--source" && opt.command == "export") { set_once(opt.source, value(i), arg); used = true; }
        else if (arg == "--out" && opt.command != "identity") { set_once(opt.out, value(i), arg); used = true; }
        else if (arg == "--again" && opt.command == "export") { set_once(opt.again, value(i), arg); used = true; }
        else if (arg == "--snapshot" && opt.command == "identity") { set_once(opt.snapshot, value(i), arg); used = true; }
        else if (arg == "--kind" && opt.command == "make-old") { set_once(opt.kind, value(i), arg); used = true; }
        else if (arg == "--step" && opt.command == "make-old") { set_once(opt.step, parse_u64(value(i), arg), arg); used = true; }
        else if (arg == "--cursor" && opt.command == "make-old") { set_once(opt.cursor, parse_u64(value(i), arg), arg); used = true; }
        if (!used) throw std::invalid_argument("unknown option for " + opt.command + ": " + arg + "\n" + kUsage);
    }
    if (opt.config.empty()) throw std::invalid_argument("missing --config");
    if (opt.command == "export") {
        if (opt.source.empty()) throw std::invalid_argument("missing --source");
        if (opt.out.empty()) throw std::invalid_argument("missing --out");
        if (opt.again.empty()) throw std::invalid_argument("missing --again");
    } else if (opt.command == "make-old") {
        if (opt.out.empty()) throw std::invalid_argument("missing --out");
        if (opt.kind.empty()) opt.kind = "state";
        if (opt.kind != "state" && opt.kind != "weights")
            throw std::invalid_argument("--kind must be state or weights");
        if (!opt.dev.empty() && opt.train.empty())
            throw std::invalid_argument("--dev requires --train");
    }
    return opt;
}

int run_export(const Options& opt) {
    const Config cfg = argo::load_config(opt.config);
    preflight_export_paths(opt.source, opt.out, opt.again);
    const std::vector<ParamSpec> params = make_params(cfg);
    const OldHeader old = read_old_header(opt.source);

    std::string expected_runner;
    uint64_t train_size = 0;
    std::unique_ptr<Supply> dev;
    if (!opt.train.empty()) {
        Supply train(opt.train, cfg.vocab);
        train_size = train.size();
        if (!opt.dev.empty()) dev = std::make_unique<Supply>(opt.dev, cfg.vocab);
        expected_runner = runner_signature(cfg, train, dev.get());
    }

    std::string mode;
    if (old.signature == "argo.weights.v1") {
        mode = "weights";
        if (old.step != 0 || old.cursor != 0)
            throw std::runtime_error("old argo.weights.v1 snapshot must have step=0 and cursor=0");
    } else if (!expected_runner.empty() && old.signature == expected_runner) {
        mode = "runner-state";
        const uint64_t targets = uint64_t(cfg.tokens()) * uint64_t(cfg.accum);
        if (targets == 0) throw std::runtime_error("update token count must be positive");
        if (old.step > cfg.steps)
            throw std::runtime_error("old snapshot exceeds configured schedule");
        if (old.step > (std::numeric_limits<uint64_t>::max)() / targets)
            throw std::runtime_error("old snapshot step overflows the token cursor");
        if (old.cursor != old.step * targets)
            throw std::runtime_error("old snapshot cursor " + std::to_string(old.cursor) +
                                     " does not match step " + std::to_string(old.step));
        if (old.cursor > train_size)
            throw std::runtime_error("old snapshot cursor exceeds available training targets");
    } else if (expected_runner.empty()) {
        throw std::runtime_error(
            "old snapshot signature is not argo.weights.v1; pass --train (and --dev if the "
            "snapshot was created with dev shards) to verify the legacy runner signature");
    } else {
        throw std::runtime_error("old snapshot signature does not match argo.weights.v1 or the "
                                 "legacy runner signature for this config and data");
    }

    HostBuffers source(params, mode == "runner-state");
    uint64_t step = 0, cursor = 0;
    if (mode == "weights") {
        auto spans = source.weight_spans();
        argo::load_snapshot(opt.source, "argo.weights.v1", step, cursor, spans);
    } else {
        auto spans = source.state_spans();
        argo::load_snapshot(opt.source, expected_runner, step, cursor, spans);
    }
    if (step != old.step || cursor != old.cursor)
        throw std::runtime_error("old snapshot changed while it was being verified");

    const TreeIdentity source_identity = tree_identity(cfg, params, source.weights);
    HostBuffers fresh(params, false);
    init_weights(cfg, fresh);
    const TreeIdentity fresh_identity = tree_identity(cfg, params, fresh.weights);

    Cleanup cleanup{{}, true};
    auto out_spans = source.weight_spans();
    argo::save_snapshot(opt.out, "argo.weights.v1", 0, 0, out_spans);
    cleanup.paths.push_back(opt.out);

    HostBuffers loaded(params, false);
    uint64_t readback_step = 0, readback_cursor = 0;
    verify_readback(opt.out, loaded, source, readback_step, readback_cursor);

    auto again_spans = loaded.weight_spans();
    argo::save_snapshot(opt.again, "argo.weights.v1", 0, 0, again_spans);
    cleanup.paths.push_back(opt.again);

    HostBuffers loaded_again(params, false);
    uint64_t again_step = 0, again_cursor = 0;
    verify_readback(opt.again, loaded_again, source, again_step, again_cursor);
    if (!same_weights(loaded, loaded_again))
        throw std::runtime_error("second export read-back differs from first export read-back");

    const std::string out_hash = file_sha256(opt.out);
    const std::string again_hash = file_sha256(opt.again);
    if (out_hash != again_hash)
        throw std::runtime_error("re-exported snapshot file differs from first export");
    cleanup.disarm();

    const bool fresh_equal = source_identity.identity == fresh_identity.identity;
    std::ostringstream json;
    json << "{\"command\":\"export\""
         << ",\"source\":" << json_escape(opt.source)
         << ",\"source_mode\":" << json_escape(mode)
         << ",\"source_signature\":" << json_escape(old.signature)
         << ",\"source_step\":" << step
         << ",\"source_cursor\":" << cursor
         << ",\"config_signature\":" << json_escape(cfg.signature())
         << ",\"layout_sha256\":" << json_escape(source_identity.layout_sha256)
         << ",\"weights_sha256\":" << json_escape(source_identity.weights_sha256)
         << ",\"identity\":" << json_escape(source_identity.identity)
         << ",\"fresh_identity\":" << json_escape(fresh_identity.identity)
         << ",\"fresh_equal\":" << (fresh_equal ? "true" : "false")
         << ",\"out\":" << json_escape(opt.out)
         << ",\"out_sha256\":" << json_escape(out_hash)
         << ",\"again\":" << json_escape(opt.again)
         << ",\"again_sha256\":" << json_escape(again_hash)
         << ",\"file_equal\":true,\"readback_verified\":true"
         << ",\"output_signature\":\"argo.weights.v1\""
         << ",\"output_step\":0,\"output_cursor\":0"
         << ",\"weight_blocks\":" << params.size()
         << ",\"output_blocks\":" << params.size()
         << ",\"weight_bytes\":" << [&]() {
                uint64_t total = 0;
                for (const auto& w : source.weights) total += w.size();
                return total;
            }()
         << "}";
    std::cout << json.str() << '\n' << std::flush;
    return 0;
}

int run_make_old(const Options& opt) {
    const Config cfg = argo::load_config(opt.config);
    preflight_make_old_path(opt.out);
    const std::vector<ParamSpec> params = make_params(cfg);
    const bool full = opt.kind == "state";
    HostBuffers buffers(params, full);
    init_weights(cfg, buffers);

    std::string signature;
    uint64_t step = opt.step.value_or(0);
    uint64_t cursor = opt.cursor.value_or(0);
    if (opt.kind == "weights") {
        if (step != 0 || cursor != 0)
            throw std::invalid_argument("make-old --kind weights requires --step 0 and --cursor 0");
        signature = "argo.weights.v1";
        auto spans = buffers.weight_spans();
        argo::save_snapshot(opt.out, signature, 0, 0, spans);
    } else {
        if (opt.train.empty())
            throw std::invalid_argument("make-old --kind state requires at least one --train file");
        Supply train(opt.train, cfg.vocab);
        std::unique_ptr<Supply> dev;
        if (!opt.dev.empty()) dev = std::make_unique<Supply>(opt.dev, cfg.vocab);
        signature = runner_signature(cfg, train, dev.get());
        const uint64_t targets = uint64_t(cfg.tokens()) * uint64_t(cfg.accum);
        if (targets == 0) throw std::runtime_error("update token count must be positive");
        if (step > cfg.steps) throw std::invalid_argument("--step exceeds configured steps");
        if (step > (std::numeric_limits<uint64_t>::max)() / targets)
            throw std::invalid_argument("--step overflows the token cursor");
        const uint64_t expected_cursor = step * targets;
        if (opt.cursor && *opt.cursor != expected_cursor)
            throw std::invalid_argument("--cursor must equal step*tokens()*accum");
        cursor = expected_cursor;
        if (cursor > train.size())
            throw std::invalid_argument("--cursor exceeds available training targets");
        fill_state_pattern(buffers);
        auto spans = buffers.state_spans();
        argo::save_snapshot(opt.out, signature, step, cursor, spans);
    }

    const TreeIdentity id = tree_identity(cfg, params, buffers.weights);
    uint64_t bytes = 0;
    if (full) {
        for (const auto& w : buffers.weights) bytes += w.size();
        for (const auto& w : buffers.pem) bytes += w.size();
        for (const auto& w : buffers.residual) bytes += w.size();
    } else {
        for (const auto& w : buffers.weights) bytes += w.size();
    }
    std::ostringstream json;
    json << "{\"command\":\"make-old\""
         << ",\"kind\":" << json_escape(opt.kind)
         << ",\"out\":" << json_escape(opt.out)
         << ",\"signature\":" << json_escape(signature)
         << ",\"step\":" << step
         << ",\"cursor\":" << cursor
         << ",\"file_sha256\":" << json_escape(file_sha256(opt.out))
         << ",\"config_signature\":" << json_escape(cfg.signature())
         << ",\"layout_sha256\":" << json_escape(id.layout_sha256)
         << ",\"weights_sha256\":" << json_escape(id.weights_sha256)
         << ",\"identity\":" << json_escape(id.identity)
         << ",\"fresh_identity\":" << json_escape(id.identity)
         << ",\"fresh_equal\":true"
         << ",\"blocks\":" << (full ? params.size() * 3 : params.size())
         << ",\"weight_blocks\":" << params.size()
         << ",\"state_bytes\":" << bytes
         << "}";
    std::cout << json.str() << '\n' << std::flush;
    return 0;
}

int run_identity(const Options& opt) {
    const Config cfg = argo::load_config(opt.config);
    const std::vector<ParamSpec> params = make_params(cfg);
    HostBuffers fresh(params, false);
    init_weights(cfg, fresh);
    const TreeIdentity fresh_id = tree_identity(cfg, params, fresh.weights);

    if (opt.snapshot.empty()) {
        std::cout << "{\"command\":\"identity\",\"config_signature\":" << json_escape(cfg.signature())
                  << ",\"layout_sha256\":" << json_escape(fresh_id.layout_sha256)
                  << ",\"weights_sha256\":" << json_escape(fresh_id.weights_sha256)
                  << ",\"identity\":" << json_escape(fresh_id.identity)
                  << ",\"fresh_identity\":" << json_escape(fresh_id.identity)
                  << ",\"fresh_equal\":true}\n" << std::flush;
        return 0;
    }

    std::ifstream probe(fs::u8path(opt.snapshot), std::ios::binary);
    if (!probe) throw std::runtime_error("cannot open snapshot: " + opt.snapshot);
    probe.close();
    HostBuffers snapshot(params, false);
    uint64_t step = 1, cursor = 1;
    auto spans = snapshot.weight_spans();
    argo::load_snapshot(opt.snapshot, "argo.weights.v1", step, cursor, spans);
    if (step != 0 || cursor != 0)
        throw std::runtime_error("weights snapshot must have step=0 and cursor=0");
    const TreeIdentity snap_id = tree_identity(cfg, params, snapshot.weights);
    const std::string hash = file_sha256(opt.snapshot);
    std::cout << "{\"command\":\"identity\",\"snapshot\":" << json_escape(opt.snapshot)
              << ",\"config_signature\":" << json_escape(cfg.signature())
              << ",\"layout_sha256\":" << json_escape(snap_id.layout_sha256)
              << ",\"weights_sha256\":" << json_escape(snap_id.weights_sha256)
              << ",\"identity\":" << json_escape(snap_id.identity)
              << ",\"fresh_identity\":" << json_escape(fresh_id.identity)
              << ",\"fresh_equal\":" << (snap_id.identity == fresh_id.identity ? "true" : "false")
              << ",\"file_sha256\":" << json_escape(hash) << "}\n" << std::flush;
    return 0;
}

// Host-only conversion, separate from training. A full BF16 destination is
// materialized only here, never by the NF4 training plan.
int convert_adapter(int argc,char** argv) {
    using namespace argo::pt;
    const std::string cmd=argv[1];
    const bool merge=cmd=="merge", unpack=cmd=="dequantize";
    if(argc!=(merge?7:5)) throw std::invalid_argument("pack-nf4|dequantize CFG SOURCE OUT; merge CFG BASE OUT SPEC ADAPTER");
    const Config c=argo::load_config(argv[2]);
    const auto adapter=merge?Adapter(c,argv[5]):Adapter{};
    const bool quant=unpack || adapter.nf4;
    HostBuffers dest(make_params(c),false);
    auto weights=dest.weight_spans();
    std::vector<Packed> packed(weights.size());
    std::vector<Span> compressed; std::array<float,16> book=nf4_book;
    for(size_t i=0;i<weights.size();++i) {
        const auto& w=weights[i];
        if(matrix_name(w.name)) {
            packed[i]=Packed(w.bytes/2); packed[i].append(compressed,w.name);
        } else compressed.push_back(w);
    }
    compressed.push_back({"nf4.codebook",book.data(),sizeof(book)});
    uint64_t step=0,cursor=0;
    const auto id=argo::load_identified(argv[3],quant?nf4_id(c):"argo.weights.v1",step,cursor,quant?compressed:weights);
    if(step || cursor) throw std::invalid_argument("base progress must be zero");
    if(std::memcmp(book.data(),nf4_book.data(),sizeof(book))) throw std::invalid_argument("invalid NF4 codebook");
    std::vector<ParamSpec> shapes;
    double max_error=0, squared=0; size_t count=0;
    for(size_t i=0;i<weights.size();++i) {
        auto& w=weights[i];
        if(!quant || !matrix_name(w.name)) check_base_bf(w.data,w.bytes);
        if(!matrix_name(w.name)) continue;
        const size_t n=w.bytes/2;
        std::vector<uint16_t> buf(n); std::memcpy(buf.data(),w.data,w.bytes);
        if(quant) {
            packed[i].check(n);
            for(size_t j=0;j<n;++j) buf[j]=packed[i].bf(j);
            std::memcpy(w.data,buf.data(),w.bytes);
        } else if(!merge) {
            packed[i].pack(buf.data(),n);
            for(size_t j=0;j<n;++j) {
                const double diff=double(unpack_bf(buf[j]))-unpack_bf(packed[i].bf(j));
                max_error=std::max(max_error,std::abs(diff)); squared+=diff*diff; ++count;
            }
        }
        if(adapter.matches(w.name)) {
            const size_t in=w.name.substr(w.name.rfind('.')+1)=="down"?c.ffn:c.width;
            shapes.push_back({w.name+".A",in*adapter.rank});
            shapes.push_back({w.name+".B",(n/in)*adapter.rank});
        }
    }
    if(merge) {
        HostBuffers factors(shapes,false);
        argo::load_snapshot(argv[6],adapter.id(c,id),step,cursor,factors.weight_spans());
        if(step || cursor) throw std::invalid_argument("adapter progress must be zero");
        size_t idx=0;
        for(auto& w:weights) if(adapter.matches(w.name)) {
            auto read=[](const std::vector<uint8_t>& data) {
                std::vector<uint16_t> v(data.size()/2); std::memcpy(v.data(),data.data(),data.size()); return v;
            };
            auto a=read(factors.weights.at(idx++)); auto b=read(factors.weights.at(idx++));
            const size_t in=a.size()/adapter.rank;
            for(size_t j=0;j<w.bytes/2;++j) {
                auto addr=static_cast<uint8_t*>(w.data)+j*2;
                uint16_t raw; std::memcpy(&raw,addr,2); double x=unpack_bf(raw);
                for(int k=0;k<adapter.rank;++k)
                    x+=double(adapter.scale)*unpack_bf(b[(j/in)*adapter.rank+k])*unpack_bf(a[k*in+j%in]);
                raw=round_bf(float(x)); std::memcpy(addr,&raw,2);
            }
        }
    }
    if(count) {
        // Packing can reallocate codes and scales; refresh the serialized spans.
        compressed.clear();
        for(size_t i=0;i<weights.size();++i) {
            if(matrix_name(weights[i].name)) packed[i].append(compressed,weights[i].name);
            else compressed.push_back(weights[i]);
        }
        compressed.push_back({"nf4.codebook",book.data(),sizeof(book)});
    }
    argo::save_snapshot(argv[4],count?nf4_id(c):"argo.weights.v1",0,0,count?compressed:weights);
    std::cout<<"{\"base_sha256\":\""<<id<<"\",\"quantized_values\":"<<count<<",\"max_abs\":"<<max_error
             <<",\"rmse\":"<<(count?std::sqrt(squared/count):0.)<<"}\n";
    return 0;
}

} // namespace

#include "pt_main.hpp"
static int run_utf8(int argc, char** argv) {
    try {
        if(argc>1 && (std::string(argv[1])=="pack-nf4" || std::string(argv[1])=="dequantize" ||
                      std::string(argv[1])=="merge")) return convert_adapter(argc,argv);
        const Options opt = parse_options(argc, argv);
        if (opt.help) {
            std::cout << kUsage;
            return 0;
        }
        if (opt.command == "export") return run_export(opt);
        if (opt.command == "make-old") return run_make_old(opt);
        return run_identity(opt);
    } catch (const std::exception& e) {
        std::cerr << "argo_export: " << e.what() << '\n';
        return 1;
    }
}
