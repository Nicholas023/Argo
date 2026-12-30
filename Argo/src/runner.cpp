#include "decoder.hpp"
#include "snapshot.hpp"
#include "supply.hpp"

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <cstdio>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using argo::Config;
using argo::Decoder;
using argo::Result;
using argo::Span;
using argo::Supply;

#ifdef _WIN32
#define ARGO_CLI "argo.exe"
#else
#define ARGO_CLI "argo"
#endif
const char* const kUsage =
    "usage:\n"
    "  " ARGO_CLI " plan --config <file>\n"
    "  " ARGO_CLI " manifest --config <file> --train <file> ... [--dev <file> ...]\n"
    "  " ARGO_CLI " train --config <file> --train <file> [--train <file> ...] [--manifest <file>]\n"
    "      [--dev <file> ...] [--eval-every <n> --eval-batches <n>]\n"
    "      [--updates <n>] [--out <dir>] [--init <weights> | --resume <file>] [--save-every <n>]\n"
    "      [--stop-file <path>] [--warmup-steps <n>] [--perf <file>]\n";
#undef ARGO_CLI

struct Options {
    std::string command, config, out, init, resume, stop_file, perf, manifest;
    std::vector<std::string> train, dev;
    std::optional<uint64_t> eval_every, eval_batches, updates, save_every, warmup_steps;
    bool help = false;
};

uint64_t parse_u64(const std::string& text, const std::string& option) {
    if (text.empty()) throw std::invalid_argument("empty value for " + option);
    for (const unsigned char c : text)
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

void set_once(std::string& slot, std::string value, const std::string& option) {
    if (!slot.empty()) throw std::invalid_argument("duplicate option: " + option);
    slot = std::move(value);
}

Options parse_options(int argc, char** argv) {
    Options opt;
    if (argc < 2) throw std::invalid_argument(std::string("missing command\n") + kUsage);
    opt.command = argv[1];
    if (opt.command == "--help" || opt.command == "-h") {
        opt.help = true;
        return opt;
    }
    if (opt.command != "plan" && opt.command != "train" && opt.command != "manifest")
        throw std::invalid_argument("unknown command: " + opt.command + "\n" + kUsage);
    const bool training = opt.command == "train";
    const bool has_data = training || opt.command == "manifest";
    for (int i = 2; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            opt.help = true;
            return opt;
        }
        auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::invalid_argument("missing value for " + arg);
            return argv[++i];
        };
        if (arg == "--config") set_once(opt.config, value(), arg);
        else if (training && arg == "--manifest") set_once(opt.manifest, value(), arg);
        else if (has_data && arg == "--train") opt.train.push_back(value());
        else if (has_data && arg == "--dev") opt.dev.push_back(value());
        else if (training && arg == "--eval-every") set_once(opt.eval_every, parse_u64(value(), arg), arg);
        else if (training && arg == "--eval-batches") set_once(opt.eval_batches, parse_u64(value(), arg), arg);
        else if (training && arg == "--updates") set_once(opt.updates, parse_u64(value(), arg), arg);
        else if (training && arg == "--out") set_once(opt.out, value(), arg);
        else if (training && arg == "--init") set_once(opt.init, value(), arg);
        else if (training && arg == "--resume") set_once(opt.resume, value(), arg);
        else if (training && arg == "--save-every") set_once(opt.save_every, parse_u64(value(), arg), arg);
        else if (training && arg == "--stop-file") set_once(opt.stop_file, value(), arg);
        else if (training && arg == "--warmup-steps") set_once(opt.warmup_steps, parse_u64(value(), arg), arg);
        else if (training && arg == "--perf") set_once(opt.perf, value(), arg);
        else throw std::invalid_argument("unknown option for " + opt.command + ": " + arg);
    }
    return opt;
}

void validate_options(const Options& opt) {
    if (opt.config.empty()) throw std::invalid_argument("missing --config");
    if (opt.command == "plan") return;
    if (opt.train.empty()) throw std::invalid_argument("at least one --train file is required");
    const uint64_t eval_every = opt.eval_every.value_or(0);
    const uint64_t eval_batches = opt.eval_batches.value_or(0);
    if (eval_every > 0 || eval_batches > 0) {
        if (eval_every == 0)
            throw std::invalid_argument("--eval-every must be positive when validation is enabled");
        if (eval_batches == 0)
            throw std::invalid_argument("--eval-batches must be positive when validation is enabled");
        if (opt.dev.empty())
            throw std::invalid_argument("validation requires at least one --dev file");
    }
    if (!opt.init.empty() && !opt.resume.empty()) throw std::invalid_argument("--init and --resume are exclusive");
    if (opt.save_every.value_or(0) > 0 && opt.out.empty())
        throw std::invalid_argument("--save-every requires --out");
}

std::string json_escape(const std::string& text) {
    std::ostringstream out;
    out << '"';
    for (const unsigned char c : text) {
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
                const char* hex = "0123456789abcdef";
                out << "\\u00" << hex[c >> 4] << hex[c & 0xf];
            } else {
                out << static_cast<char>(c);
            }
        }
    }
    out << '"';
    return out.str();
}

std::string number(double value, int precision = 9) {
    if (!std::isfinite(value)) throw std::runtime_error("cannot log a non-finite number");
    std::ostringstream out;
    out << std::setprecision(precision) << value;
    std::string text = out.str();
    if (text.find_first_of(".eE") == std::string::npos) text += ".0";
    return text;
}

std::string make_signature(const Config& cfg, const Supply& train, const Supply* dev) {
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
    if (signature.empty() || signature.size() > 4096 || signature.find('\0') != std::string::npos)
        throw std::runtime_error("run signature is empty or exceeds snapshot limits");
    return signature;
}

// Path-independent so a verified corpus may move between machines. Compare
// exact ordered entries rather than accepting a subset or re-sorting shards.
void check_manifest(const Options& opt, int vocab, const Supply& train, const Supply* dev) {
    if (opt.command != "manifest" && opt.manifest.empty()) return;
    std::ifstream input;
    if (!opt.manifest.empty()) {
        input.open(fs::u8path(opt.manifest), std::ios::binary);
        if (!input) throw std::runtime_error("cannot open data manifest: " + opt.manifest);
    }
    size_t line_no = 0;
    auto entry = [&](const std::string& expected) {
        if (opt.command == "manifest") {
            std::cout << expected << '\n';
            return;
        }
        ++line_no;
        std::string line;
        if (!std::getline(input, line)) throw std::runtime_error("data manifest truncated");
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line_no == 1 && line.compare(0, 3, "\xef\xbb\xbf") == 0) line.erase(0, 3);
        if (expected != line) throw std::runtime_error("data manifest mismatch at line " + std::to_string(line_no));
    };
    entry("argo-data-v1 vocab=" + std::to_string(vocab));
    auto verify = [&](const std::string& kind, const Supply& supply) {
        supply.for_each_shard([&](size_t i, const void* data, size_t bytes) {
            entry(kind + " " + std::to_string(i) + " " + std::to_string(bytes) + " " +
                  argo::sha256_hex(data, bytes));
        });
    };
    verify("train", train);
    if (dev) verify("dev", *dev);
    if (input.is_open() && (input.peek() != EOF || input.bad()))
        throw std::runtime_error("data manifest contains extra entries or cannot be read");
}

int run_data(const Options& opt) {
    Config cfg = argo::load_config(opt.config);
    cfg.validate();

    Supply train(opt.train, cfg.vocab);
    std::unique_ptr<Supply> dev;
    if (!opt.dev.empty()) dev = std::make_unique<Supply>(opt.dev, cfg.vocab);
    check_manifest(opt, cfg.vocab, train, dev.get());
    if (opt.command == "manifest") return 0;
    const std::string signature = make_signature(cfg, train, dev.get());

    const int tokens_per_batch_int = cfg.tokens();
    if (tokens_per_batch_int <= 0) throw std::invalid_argument("config tokens() must be positive");
    if (cfg.accum <= 0) throw std::invalid_argument("config accum must be positive");
    const uint64_t tokens_per_batch = static_cast<uint64_t>(tokens_per_batch_int);
    const uint64_t targets = tokens_per_batch * static_cast<uint64_t>(cfg.accum);
    if (targets == 0 || targets > static_cast<uint64_t>((std::numeric_limits<size_t>::max)() - 1))
        throw std::invalid_argument("update token count is too large");
    const size_t need_train = static_cast<size_t>(targets) + 1;
    const size_t need_eval = static_cast<size_t>(tokens_per_batch) + 1;

    Decoder decoder(cfg);
    const size_t peak_bytes = decoder.bytes();
    const double peak_mib = static_cast<double>(peak_bytes) / (1024.0 * 1024.0);

    uint64_t step = 0;
    uint64_t cursor = 0;
    if (!opt.init.empty()) {
        uint64_t source_step=0, source_cursor=0;
        auto weights=decoder.weights();
        argo::load_snapshot(opt.init, "argo.weights.v1", source_step, source_cursor, weights);
        if (source_step || source_cursor) throw std::runtime_error("initial weights must not carry progress");
    }
    if (!opt.resume.empty()) {
        std::vector<Span> state = decoder.state();
        argo::load_snapshot(opt.resume, signature, step, cursor, state);
        if (step > cfg.steps) throw std::runtime_error("snapshot exceeds configured schedule");
        if (step > (std::numeric_limits<uint64_t>::max)() / targets)
            throw std::runtime_error("snapshot step overflows the token cursor");
        if (cursor != step * targets)
            throw std::runtime_error("snapshot cursor " + std::to_string(cursor) +
                                     " does not match step " + std::to_string(step));
        if (cursor > train.size())
            throw std::runtime_error("snapshot cursor exceeds available training targets");
    }

    if (!opt.out.empty()) {
        std::error_code ec;
        const fs::path directory = fs::u8path(opt.out);
        const bool present = fs::exists(directory, ec);
        if (ec) throw std::runtime_error("cannot inspect output directory: " + ec.message());
        if (present) throw std::runtime_error("output directory already exists: " + opt.out);
        if (!fs::create_directories(directory, ec) && !ec)
            throw std::runtime_error("output directory creation lost race: " + opt.out);
        if (ec) throw std::runtime_error("cannot create output directory: " + ec.message());
    }

    const bool perf_on = !opt.perf.empty();
    const auto close_file = [](std::FILE* stream) { std::fclose(stream); };
    std::unique_ptr<std::FILE, decltype(close_file)> perf(nullptr, close_file);
    if (perf_on) {
#ifdef _WIN32
        perf.reset(_wfopen(fs::u8path(opt.perf).c_str(), L"wbx"));
#else
        perf.reset(std::fopen(opt.perf.c_str(), "wbx"));
#endif
        if (!perf) throw std::runtime_error("cannot create new performance record: " + opt.perf);
    }

    const uint64_t eval_every = opt.eval_every.value_or(0);
    const uint64_t eval_batches = opt.eval_batches.value_or(0);
    const uint64_t save_every = opt.save_every.value_or(0);
    const uint64_t warmup_steps = opt.warmup_steps.value_or(0);
    const bool eval_on = eval_every > 0 && eval_batches > 0;

    std::vector<uint16_t> host(need_train);
    std::vector<uint16_t> eval_host(need_eval);
    std::optional<uint64_t> last_saved_step;

    auto save_at = [&](uint64_t at_step) {
        const fs::path path = fs::u8path(opt.out) / ("step-" + std::to_string(at_step) + ".argo");
        std::error_code ec;
        const bool present = fs::exists(path, ec);
        if (ec) throw std::runtime_error("cannot inspect snapshot path: " + ec.message());
        if (present) throw std::runtime_error("snapshot already exists: " + path.u8string());
        const std::string native = path.u8string();
        argo::save_snapshot(native, signature, at_step, cursor, decoder.state());
        last_saved_step = at_step;
        std::ostringstream out;
        out << "{\"event\":\"save\",\"step\":" << at_step
            << ",\"path\":" << json_escape(native) << "}";
        std::cout << out.str() << '\n' << std::flush;
    };

    const uint64_t start_step = step;
    const uint64_t start_cursor = cursor;
    uint64_t updates = 0;
    uint64_t eval_count = 0;
    uint64_t total_forwards = 0;
    uint64_t total_backwards = 0;
    uint64_t timed_tokens = 0;
    double timed_seconds = 0.0;
    bool stopped = false;
    bool exhausted = false;
    std::string reason;

    for (;;) {
        if (step >= cfg.steps) {
            reason = "target";
            break;
        }
        if (opt.updates && updates >= *opt.updates) {
            reason = "updates";
            break;
        }

        if (!opt.stop_file.empty()) {
            std::error_code ec;
            const bool stop = fs::exists(fs::u8path(opt.stop_file), ec);
            if (ec) throw std::runtime_error("cannot inspect stop file: " + ec.message());
            if (stop) {
                stopped = true;
                reason = "stop";
                break;
            }
        }

        const uint64_t remaining = train.size() - cursor;
        if (remaining < targets) {
            exhausted = true;
            reason = "exhausted";
            break;
        }
        if (step == (std::numeric_limits<uint64_t>::max)())
            throw std::runtime_error("step counter overflow");
        const uint64_t next_step = step + 1;
        const float lr = argo::learning_rate(next_step, cfg.steps, cfg.warmup, cfg.lr);
        if (!std::isfinite(lr) || lr < 0.0f)
            throw std::runtime_error("learning_rate returned an invalid value at step " +
                                     std::to_string(next_step));

        const auto t0 = Clock::now();
        train.read(cursor, static_cast<size_t>(targets), host);
        if (host.size() < need_train)
            throw std::runtime_error("supply read returned too few training tokens");
        const Result result = decoder.update(host.data(), next_step, lr);
        const auto t1 = Clock::now();

        if (!std::isfinite(result.loss) || !std::isfinite(result.norm) ||
            !std::isfinite(result.scale))
            throw std::runtime_error("decoder returned a non-finite result at step " +
                                     std::to_string(next_step));
        if (result.forwards < 0 || result.backwards < 0)
            throw std::runtime_error("decoder returned a negative attention call count at step " +
                                     std::to_string(next_step));

        const double elapsed_s = std::chrono::duration<double>(t1 - t0).count();
        const double elapsed_ms = elapsed_s * 1000.0;
        const double step_rate = elapsed_s > 0.0 ? static_cast<double>(targets) / elapsed_s : 0.0;

        step = next_step;
        cursor += targets;
        ++updates;
        total_forwards += static_cast<uint64_t>(result.forwards);
        total_backwards += static_cast<uint64_t>(result.backwards);
        const bool timed = updates > warmup_steps;
        if (timed) {
            timed_tokens += targets;
            timed_seconds += elapsed_s;
        }

        {
            std::ostringstream out;
            out << "{\"event\":\"step\",\"step\":" << step
                << ",\"loss\":" << number(result.loss)
                << ",\"norm\":" << number(result.norm)
                << ",\"lr\":" << number(lr)
                << ",\"scale\":" << number(result.scale)
                << ",\"forwards\":" << result.forwards
                << ",\"backwards\":" << result.backwards
                << ",\"attention_forwards\":" << result.forwards
                << ",\"attention_backwards\":" << result.backwards
                << ",\"tokens\":" << targets
                << ",\"timed\":" << (timed ? "true" : "false")
                << ",\"elapsed_ms\":" << number(elapsed_ms)
                << ",\"peak_bytes\":" << peak_bytes
                << ",\"peak_mib\":" << number(peak_mib) << "}";
            std::cout << out.str() << '\n' << std::flush;
        }

        if (perf_on) {
            std::ostringstream out;
            out << "{\"event\":\"perf\",\"step\":" << step
                << ",\"timed\":" << (timed ? "true" : "false")
                << ",\"tokens\":" << targets
                << ",\"elapsed_ms\":" << number(elapsed_ms)
                << ",\"rate_tokens_per_s\":" << number(step_rate)
                << ",\"forwards\":" << result.forwards
                << ",\"backwards\":" << result.backwards
                << ",\"peak_bytes\":" << peak_bytes << "}";
            const auto line = out.str() + '\n';
            if (std::fwrite(line.data(), 1, line.size(), perf.get()) != line.size() || std::fflush(perf.get()))
                throw std::runtime_error("failed to write performance record: " + opt.perf);
        }

        if (!opt.out.empty() && save_every > 0 && step % save_every == 0) save_at(step);

        if (eval_on && step % eval_every == 0) {
            const uint64_t available = dev->size() / tokens_per_batch;
            const uint64_t batches = std::min(eval_batches, available);
            const auto e0 = Clock::now();
            double loss_sum = 0.0;
            for (uint64_t b = 0; b < batches; ++b) {
                dev->read(b * tokens_per_batch, static_cast<size_t>(tokens_per_batch), eval_host);
                if (eval_host.size() < need_eval)
                    throw std::runtime_error("supply read returned too few evaluation tokens");
                const float loss = decoder.evaluate(eval_host.data());
                if (!std::isfinite(loss))
                    throw std::runtime_error("decoder returned a non-finite evaluation loss at step " +
                                             std::to_string(step));
                loss_sum += static_cast<double>(loss);
            }
            const auto e1 = Clock::now();
            const double eval_s = std::chrono::duration<double>(e1 - e0).count();
            ++eval_count;
            std::ostringstream out;
            out << "{\"event\":\"eval\",\"step\":" << step << ",\"loss\":";
            if (batches == 0) out << "null";
            else out << number(loss_sum / static_cast<double>(batches));
            out << ",\"batches\":" << batches
                << ",\"requested_batches\":" << eval_batches
                << ",\"tokens\":" << batches * tokens_per_batch
                << ",\"elapsed_ms\":" << number(eval_s * 1000.0)
                << ",\"peak_bytes\":" << peak_bytes
                << ",\"peak_mib\":" << number(peak_mib)
                << ",\"exhausted\":" << (batches < eval_batches ? "true" : "false") << "}";
            std::cout << out.str() << '\n' << std::flush;
        }
    }

    if (!opt.out.empty() && (!last_saved_step || *last_saved_step != step)) save_at(step);

    const double tokens_per_s = timed_seconds > 0.0
                                    ? static_cast<double>(timed_tokens) / timed_seconds
                                    : 0.0;
    std::ostringstream out;
    out << "{\"event\":\"summary\""
        << ",\"reason\":" << json_escape(reason)
        << ",\"start_step\":" << start_step
        << ",\"step\":" << step
        << ",\"updates\":" << updates
        << ",\"tokens\":" << (cursor - start_cursor)
        << ",\"timed_tokens\":" << timed_tokens
        << ",\"timed_s\":" << number(timed_seconds)
        << ",\"tokens_per_s\":" << number(tokens_per_s)
        << ",\"warmup_steps\":" << warmup_steps
        << ",\"forwards\":" << total_forwards
        << ",\"backwards\":" << total_backwards
        << ",\"attention_forwards\":" << total_forwards
        << ",\"attention_backwards\":" << total_backwards
        << ",\"evaluations\":" << eval_count
        << ",\"stopped\":" << (stopped ? "true" : "false")
        << ",\"exhausted\":" << (exhausted ? "true" : "false")
        << ",\"remaining_targets\":" << (train.size() - cursor)
        << ",\"peak_bytes\":" << peak_bytes
        << ",\"peak_mib\":" << number(peak_mib) << "}";
    std::cout << out.str() << '\n' << std::flush;
    return 0;
}

int run(int argc, char** argv) {
    const Options opt = parse_options(argc, argv);
    if (opt.help) {
        std::cout << kUsage;
        return 0;
    }
    validate_options(opt);
    if (opt.command == "plan") {
        const Config cfg = argo::load_config(opt.config);
        std::ostringstream description;
        argo::describe(cfg, description);
        const std::string text = description.str();
        std::cout << text;
        if (text.empty() || text.back() != '\n') std::cout << '\n';
        std::cout.flush();
        return 0;
    }
    return run_data(opt);
}

} // namespace

#ifdef _WIN32
int wmain(int argc, wchar_t** wide) {
#else
int main(int argc, char** argv) {
#endif
    std::ios::sync_with_stdio(false);
    try {
#ifdef _WIN32
        std::vector<std::string> values;
        for (int i=0; i<argc; ++i) values.push_back(fs::path(wide[i]).u8string());
        std::vector<char*> args;
        for (auto& value: values) args.push_back(value.data());
        return run(argc, args.data());
#else
        return run(argc, argv);
#endif
    } catch (const std::exception& error) {
        std::cerr << "argo: " << error.what() << '\n';
        return 1;
    } catch (...) {
        std::cerr << "argo: unknown error\n";
        return 1;
    }
}
