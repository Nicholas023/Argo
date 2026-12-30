// Exercise the real ARGOSNP1 reader/writer without linking or initializing CUDA.
#include "snapshot.hpp"
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <utility>

#ifndef ARGO_SNAPSHOT_HOST_TEST
#error "This test requires host-backed state spans"
#endif

namespace fs = std::filesystem;
namespace {
struct Scratch {
    fs::path dir;
    Scratch() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        for (int n = 0; n < 100; ++n) {
            dir = fs::temp_directory_path() / ("argo-snapshot-" + std::to_string(stamp) + "-" + std::to_string(n));
            if (fs::create_directory(dir)) return;
        }
        throw std::runtime_error("cannot reserve test directory");
    }
    ~Scratch() { std::error_code ec; fs::remove_all(dir, ec); }
};

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

template<class F> void reject(F attempt) {
    try { attempt(); } catch (const std::runtime_error&) { return; }
    throw std::runtime_error("invalid snapshot operation succeeded");
}

std::string read_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(input), {});
}

void test_snapshot() {
    Scratch tmp;
    const auto path = tmp.dir / fs::u8path(u8"\u5b58\u6863") / "step-7.argo";
    const auto file = path.u8string();
    std::array<unsigned char, 3> w{1, 2, 3};
    std::array<unsigned char, 2> m{254, 255};
    std::vector<argo::Span> state{{"w", w.data(), w.size()}, {"m", m.data(), m.size()}};
    argo::save_snapshot(file, "host", 7, 42, state);
    const auto raw = read_file(path);
    // Independent little-endian fixture: fixed header, signature, two blocks, digest.
    require(raw.size() == 131 && argo::sha256_hex(raw.data(), raw.size()) ==
            "baa71adf41f572a2eb14c96e4b76a738a11cb2bb8a87a0ae1c4dde2b77746935",
            "ARGOSNP1 byte layout changed");
    reject([&] { argo::save_snapshot(file, "host", 8, 48, state); });
    require(read_file(path) == raw, "existing checkpoint was replaced");
    w.fill(0); m.fill(0);
    uint64_t step = 0, cursor = 0;
    auto load = [&] { argo::load_snapshot(file, "host", step, cursor, state); };
    reject([&] { argo::load_snapshot(file, "other", step, cursor, state); });
    std::swap(state[0], state[1]);
    reject(load);
    std::swap(state[0], state[1]);
    require(w[0] == 0 && m[0] == 0, "rejected snapshot mutated state");
    load();
    require(step == 7 && cursor == 42 && w == std::array<unsigned char, 3>{1, 2, 3} &&
            m == std::array<unsigned char, 2>{254, 255}, "restore mismatch");
    {
        std::fstream out(path, std::ios::binary | std::ios::in | std::ios::out);
        out.seekp(-1, std::ios::end);
        out.put(static_cast<char>(raw.back() ^ 1));
        out.close();
        require(bool(out), "cannot write corruption fixture");
    }
    w.fill(0); m.fill(0);
    reject(load);
    require(w[0] == 0 && m[0] == 0, "digest not checked before restore");
    fs::resize_file(path, raw.size() - 1);
    reject(load);
    for (const auto& entry : fs::directory_iterator(path.parent_path()))
        require(entry.path() == path, "unexpected temporary file");
}
} // namespace

int main() {
    try {
        test_snapshot();
        std::cout << "snapshot tests passed\n";
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
