#include "supply.hpp"
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

namespace {
namespace fs = std::filesystem;
using argo::Supply;

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}
#define CHECK(condition) \
    check((condition), "check failed at line " + std::to_string(__LINE__) + ": " #condition)

template <class F>
void expect_throw(F&& fn, const char* expression, int line) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "expected exception at line " + std::to_string(line) + ": " + expression);
}
#define EXPECT_THROW(expression) expect_throw([&]() { expression; }, #expression, __LINE__)

void check_close(float actual, double expected, int line, double rel = 1e-5, double abs = 1e-8) {
    const double got = actual;
    if (!(std::fabs(got - expected) <= abs + rel * std::fabs(expected)))
        throw std::runtime_error("close check failed at line " + std::to_string(line) +
                                 ": got " + std::to_string(got) + ", expected " +
                                 std::to_string(expected));
}
#define CHECK_CLOSE(actual, expected) check_close((actual), (expected), __LINE__)

void check_tokens(const std::vector<std::uint16_t>& got,
                  std::initializer_list<std::uint16_t> expected, int line) {
    if (got != std::vector<std::uint16_t>(expected))
        throw std::runtime_error("token mismatch at line " + std::to_string(line));
}
#define CHECK_TOKENS(got, ...) check_tokens((got), {__VA_ARGS__}, __LINE__)

struct TempDir {
    fs::path path;
    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
#ifdef _WIN32
        const unsigned long pid = GetCurrentProcessId();
#else
        const unsigned long pid = static_cast<unsigned long>(::getpid());
#endif
        for (int attempt = 0; attempt < 100; ++attempt) {
            const std::string name = "argo-supply-test-" + std::to_string(pid) + "-" +
                                     std::to_string(stamp) + "-" + std::to_string(attempt);
            const fs::path candidate = fs::temp_directory_path() / name;
            std::error_code error;
            if (fs::create_directory(candidate, error)) {
                path = candidate;
                return;
            }
        }
        throw std::runtime_error("cannot create temporary directory for supply tests");
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    ~TempDir() {
        if (!path.empty()) {
            std::error_code error;
            fs::remove_all(path, error);
        }
    }
};

std::string utf8(const fs::path& path) { return path.u8string(); }

std::vector<std::string> utf8_paths(std::initializer_list<fs::path> files) {
    std::vector<std::string> names;
    names.reserve(files.size());
    for (const fs::path& file : files) names.push_back(utf8(file));
    return names;
}

void write_bytes(const fs::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) throw std::runtime_error("cannot create test file: " + utf8(path));
    if (!bytes.empty()) out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    if (!out) throw std::runtime_error("cannot write test file: " + utf8(path));
}

void write_tokens(const fs::path& path, const std::vector<std::uint16_t>& tokens) {
    std::string bytes(tokens.size() * 2, '\0');
    for (std::size_t i = 0; i < tokens.size(); ++i) {
        bytes[2 * i] = static_cast<char>(tokens[i] & 0xffu);
        bytes[2 * i + 1] = static_cast<char>((tokens[i] >> 8) & 0xffu);
    }
    write_bytes(path, bytes);
}

std::string read_bytes(const fs::path& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read test file: " + utf8(path));
    return std::string(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
}

std::string signature_of(std::initializer_list<fs::path> files, int vocab) {
    const std::vector<std::string> names = utf8_paths(files);
    return Supply(names, vocab).signature();
}

void test_learning_rate() {
    using argo::learning_rate;
    const float peak = 1e-4f;
    const std::uint64_t total = 97656, warmup = 1000;
    const double pi = std::acos(-1.0);

    // Nik reference boundaries.
    CHECK_CLOSE(learning_rate(1, total, warmup, peak), 1e-4 / 1000.0);
    CHECK_CLOSE(learning_rate(warmup, total, warmup, peak), 1e-4);
    CHECK_CLOSE(learning_rate(total, total, warmup, peak), 1e-5);
    float previous = 0.0f;
    for (std::uint64_t step = 1; step <= total; ++step) {
        const float lr = learning_rate(step, total, warmup, peak);
        double expected;
        if (step <= warmup) {
            expected = static_cast<double>(peak) * static_cast<double>(step) /
                       static_cast<double>(warmup);
        } else {
            const double t = static_cast<double>(step - warmup) /
                             static_cast<double>(total - warmup);
            expected = static_cast<double>(peak) *
                       (0.1 + 0.9 * 0.5 * (1.0 + std::cos(pi * t)));
        }
        CHECK_CLOSE(lr, expected);
        CHECK(lr >= 0.0f);
        if (step > 1 && step <= warmup) CHECK(lr >= previous);
        if (step > warmup) CHECK(lr <= previous + 1e-12f);
        previous = lr;
    }

    // Explicit cosine sample: 1 -> peak, 0.5 -> 0.55*peak, 1 -> 0.1*peak.
    CHECK_CLOSE(learning_rate(1, 5, 1, 1.0f), 1.0);
    CHECK_CLOSE(learning_rate(2, 5, 1, 1.0f), 0.1 + 0.45 * (1.0 + std::cos(pi * 0.25)));
    CHECK_CLOSE(learning_rate(3, 5, 1, 1.0f), 0.1 + 0.45 * (1.0 + std::cos(pi * 0.5)));
    CHECK_CLOSE(learning_rate(4, 5, 1, 1.0f), 0.1 + 0.45 * (1.0 + std::cos(pi * 0.75)));
    CHECK_CLOSE(learning_rate(5, 5, 1, 1.0f), 0.1);

    // No warmup, full-length warmup, zero peak.
    CHECK_CLOSE(learning_rate(1, 10, 0, 2.0f), 2.0 * (0.1 + 0.45 * (1.0 + std::cos(pi * 0.1))));
    CHECK_CLOSE(learning_rate(10, 10, 0, 2.0f), 0.2);
    CHECK_CLOSE(learning_rate(1, 4, 4, 1.0f), 0.25);
    CHECK_CLOSE(learning_rate(4, 4, 4, 1.0f), 1.0);
    CHECK(learning_rate(1, 3, 1, 0.0f) == 0.0f);
    CHECK(learning_rate(3, 3, 1, 0.0f) == 0.0f);

    EXPECT_THROW(learning_rate(0, 10, 2, 1.0f));
    EXPECT_THROW(learning_rate(11, 10, 2, 1.0f));
    EXPECT_THROW(learning_rate(1, 0, 0, 1.0f));
    EXPECT_THROW(learning_rate(1, 10, 11, 1.0f));
    EXPECT_THROW(learning_rate(1, 10, 2, -1.0f));
    EXPECT_THROW(learning_rate(1, 10, 2, std::numeric_limits<float>::quiet_NaN()));
    EXPECT_THROW(learning_rate(1, 10, 2, std::numeric_limits<float>::infinity()));
}

void check_all_reads(std::initializer_list<fs::path> paths,
                     const std::vector<std::uint16_t>& stream, int vocab) {
    CHECK(!stream.empty());
    const std::vector<std::string> names = utf8_paths(paths);
    Supply supply(names, vocab);
    const std::uint64_t size = static_cast<std::uint64_t>(stream.size() - 1);
    CHECK(supply.size() == size);

    // Every legal (cursor, targets) pair, including cursor == size and targets == 0.
    for (std::uint64_t cursor = 0; cursor <= size; ++cursor) {
        for (std::uint64_t targets = 0; cursor + targets <= size; ++targets) {
            std::vector<std::uint16_t> dest(3, 0xffffu);
            supply.read(cursor, static_cast<std::size_t>(targets), dest);
            CHECK(dest.size() == static_cast<std::size_t>(targets + 1));
            for (std::size_t k = 0; k < dest.size(); ++k)
                CHECK(dest[k] == stream[static_cast<std::size_t>(cursor + k)]);
        }
    }

    std::vector<std::uint16_t> dest;
    EXPECT_THROW(supply.read(size + 1, 0, dest));
    EXPECT_THROW(supply.read(std::numeric_limits<std::uint64_t>::max(), 0, dest));
    if (size > 0) EXPECT_THROW(supply.read(size - 1, 2, dest));
    EXPECT_THROW(supply.read(0, static_cast<std::size_t>(size + 1), dest));
    EXPECT_THROW(supply.read(0, std::numeric_limits<std::size_t>::max(), dest));

    const std::string signature = supply.signature();
    CHECK(signature.rfind("argo-supply-v1:", 0) == 0);
    CHECK(signature.size() == std::string("argo-supply-v1:").size() + 16);
    for (const char c : signature.substr(std::string("argo-supply-v1:").size()))
        CHECK((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'));
    Supply same(names, vocab);
    CHECK(same.signature() == signature);
    CHECK(supply.signature() == signature);
    CHECK(supply.size() == size);

    // Failed reads did not consume or mutate the supply.
    supply.read(0, static_cast<std::size_t>(size), dest);
    CHECK(dest == stream);
}

void test_supply(const fs::path& dir) {
    const fs::path single = dir / "single.bin";
    write_tokens(single, {1, 2, 3, 4, 5});

    // Empty input list, missing path, invalid vocabularies.
    {
        const std::vector<std::string> none;
        const std::vector<std::string> absent = utf8_paths({dir / "missing.bin"});
        const std::vector<std::string> one = utf8_paths({single});
        EXPECT_THROW(Supply(none, 8));
        EXPECT_THROW(Supply(absent, 8));
        EXPECT_THROW(Supply(utf8_paths({dir}), 8));
        EXPECT_THROW(Supply(one, 0));
        EXPECT_THROW(Supply(one, -1));
        EXPECT_THROW(Supply(one, 65537));
    }

    // Empty and odd-byte shards are rejected.
    write_bytes(dir / "empty.bin", "");
    write_bytes(dir / "odd.bin", std::string("\x00\x01\x02", 3));
    {
        const std::vector<std::string> empty_file = utf8_paths({dir / "empty.bin"});
        const std::vector<std::string> odd_file = utf8_paths({dir / "odd.bin"});
        EXPECT_THROW(Supply(empty_file, 8));
        EXPECT_THROW(Supply(odd_file, 8));
    }

    // Single shard, overwrite/truncate dest, and random-access exhaustion.
    check_all_reads({single}, {1, 2, 3, 4, 5}, 8);
    {
        const std::vector<std::string> names = utf8_paths({single});
        Supply supply(names, 8);
        CHECK(supply.size() == 4);
        std::vector<std::uint16_t> dest(6, 0xeeeeu);
        supply.read(1, 2, dest);
        CHECK(dest.size() == 3);
        CHECK_TOKENS(dest, 2, 3, 4);
        supply.read(supply.size(), 0, dest);
        CHECK(dest.size() == 1);
        CHECK_TOKENS(dest, 5);
    }

    // Vocabulary bounds: 65536 accepts all uint16 values; 1 accepts only zero.
    const fs::path high = dir / "high.bin";
    write_tokens(high, {0, 65535, 1});
    check_all_reads({high}, {0, 65535, 1}, 65536);
    const fs::path too_high = dir / "too-high.bin";
    write_tokens(too_high, {0, 8, 1});
    const fs::path one_ok = dir / "vocab-one.bin";
    write_tokens(one_ok, {0, 0, 0});
    const fs::path one_bad = dir / "vocab-one-bad.bin";
    write_tokens(one_bad, {0, 1});
    {
        const std::vector<std::string> out_of_range = utf8_paths({too_high});
        const std::vector<std::string> bad_one = utf8_paths({one_bad});
        EXPECT_THROW(Supply(out_of_range, 8));
        EXPECT_THROW(Supply(bad_one, 1));
    }
    check_all_reads({one_ok}, {0, 0, 0}, 1);

    // Boundary mismatch: first pair mismatch and later mismatch.
    const fs::path boundary_a = dir / "boundary-a.bin";
    const fs::path boundary_b = dir / "boundary-b.bin";
    write_tokens(boundary_a, {1, 2, 3});
    write_tokens(boundary_b, {4, 5});
    const fs::path mismatch_0 = dir / "mismatch-0.bin";
    const fs::path mismatch_1 = dir / "mismatch-1.bin";
    const fs::path mismatch_2 = dir / "mismatch-2.bin";
    write_tokens(mismatch_0, {1, 2, 3});
    write_tokens(mismatch_1, {3, 4, 5});
    write_tokens(mismatch_2, {6, 7});
    {
        const std::vector<std::string> bad_pair = utf8_paths({boundary_a, boundary_b});
        const std::vector<std::string> bad_later =
            utf8_paths({mismatch_0, mismatch_1, mismatch_2});
        EXPECT_THROW(Supply(bad_pair, 8));
        EXPECT_THROW(Supply(bad_later, 8));
    }

    // Three shards with one overlapping boundary token each: 12 and 15.
    // Tokens: [10 11 12] [12 13 14 15] [15 16] => stream [10..16], size 6.
    const fs::path shard0 = dir / "shard-0.bin";
    const fs::path shard1 = dir / "shard-1.bin";
    const fs::path shard2 = dir / "shard-2.bin";
    write_tokens(shard0, {10, 11, 12});
    write_tokens(shard1, {12, 13, 14, 15});
    write_tokens(shard2, {15, 16});
    const std::vector<std::uint16_t> joined = {10, 11, 12, 13, 14, 15, 16};
    check_all_reads({shard0, shard1, shard2}, joined, 32);
    {
        const std::vector<std::string> names = utf8_paths({shard0, shard1, shard2});
        Supply supply(names, 32);
        CHECK(supply.size() == 6); // (3-1) + (4-1) + (2-1)
        std::vector<std::uint16_t> dest;
        for (std::uint64_t cursor = 0; cursor < supply.size(); ++cursor) {
            supply.read(cursor, 1, dest);
            CHECK_TOKENS(dest, joined[cursor], joined[cursor + 1]);
        }
        // Reads crossing both shard boundaries without repeating boundary tokens.
        supply.read(1, 2, dest); // 11 -> 12 -> 13
        CHECK_TOKENS(dest, 11, 12, 13);
        supply.read(2, 2, dest); // 12 -> 13 -> 14
        CHECK_TOKENS(dest, 12, 13, 14);
        supply.read(4, 1, dest); // 14 -> 15
        CHECK_TOKENS(dest, 14, 15);
        supply.read(5, 1, dest); // 15 -> 16
        CHECK_TOKENS(dest, 15, 16);
        supply.read(supply.size(), 0, dest); // final token only
        CHECK_TOKENS(dest, 16);
        EXPECT_THROW(supply.read(supply.size(), 1, dest));
    }

    // Degenerate one-token shards create equal shard starts and zero targets.
    const fs::path tail_a = dir / "tail-a.bin";
    const fs::path tail_b = dir / "tail-b.bin";
    const fs::path tail_c = dir / "tail-c.bin";
    write_tokens(tail_a, {7, 8});
    write_tokens(tail_b, {8});
    write_tokens(tail_c, {8, 9});
    check_all_reads({tail_a, tail_b, tail_c}, {7, 8, 9}, 16);
    const fs::path solo_a = dir / "solo-a.bin";
    const fs::path solo_b = dir / "solo-b.bin";
    const fs::path solo_c = dir / "solo-c.bin";
    write_tokens(solo_a, {5});
    write_tokens(solo_b, {5});
    write_tokens(solo_c, {5});
    check_all_reads({solo_a}, {5}, 8);
    check_all_reads({solo_a, solo_b, solo_c}, {5}, 8);
    const fs::path lead = dir / "lead.bin";
    write_tokens(lead, {7});
    check_all_reads({lead, tail_a}, {7, 8}, 16);
    const fs::path other_solo = dir / "other-solo.bin";
    write_tokens(other_solo, {6});
    {
        const std::vector<std::string> mismatch = utf8_paths({solo_a, other_solo});
        EXPECT_THROW(Supply(mismatch, 8));
    }

    // Signature: ignores names/paths, covers content, size, sharding and order.
    const fs::path renamed = dir / "renamed.bin";
    write_tokens(renamed, {1, 2, 3, 4, 5});
    const fs::path nested = dir / "nested" / "copy.bin";
    fs::create_directories(nested.parent_path());
    write_tokens(nested, {1, 2, 3, 4, 5});
    const fs::path changed = dir / "changed.bin";
    write_tokens(changed, {1, 2, 3, 4, 6});
    const fs::path longer = dir / "longer.bin";
    write_tokens(longer, {1, 2, 3, 4, 5, 6});
    const std::string base = signature_of({single}, 8);
    CHECK(signature_of({renamed}, 8) == base);
    CHECK(signature_of({nested}, 8) == base);
    CHECK(signature_of({changed}, 8) != base); // same size, different content
    CHECK(signature_of({longer}, 8) != base);  // different size/content

    // Same flattened stream, different sharding/sizes/count => different signature.
    const fs::path whole = dir / "whole.bin";
    const fs::path left = dir / "left.bin";
    const fs::path right = dir / "right.bin";
    write_tokens(whole, {1, 2, 3});
    write_tokens(left, {1, 2});
    write_tokens(right, {2, 3});
    check_all_reads({whole}, {1, 2, 3}, 8);
    check_all_reads({left, right}, {1, 2, 3}, 8);
    CHECK(signature_of({whole}, 8) != signature_of({left, right}, 8));
    CHECK(signature_of({left, right}, 8) == "argo-supply-v1:a0b2e4e0a42b0baa");

    // Both orders are boundary-valid with equal sizes, yet signatures differ.
    const fs::path order_x = dir / "order-x.bin";
    const fs::path order_y = dir / "order-y.bin";
    write_tokens(order_x, {7, 1, 7});
    write_tokens(order_y, {7, 2, 7});
    check_all_reads({order_x, order_y}, {7, 1, 7, 2, 7}, 8);
    check_all_reads({order_y, order_x}, {7, 2, 7, 1, 7}, 8);
    CHECK(signature_of({order_x, order_y}, 8) != signature_of({order_y, order_x}, 8));

    // Windows denies writer opens; Linux excludes cooperating flock writers.
    const fs::path readonly = dir / "readonly.bin";
    write_tokens(readonly, {1, 2, 3});
    const std::string before = read_bytes(readonly);
    {
        const std::vector<std::string> names = utf8_paths({readonly});
        Supply supply(names, 8);
        std::vector<std::uint16_t> dest;
        supply.read(0, 2, dest);
        CHECK_TOKENS(dest, 1, 2, 3);
#ifdef _WIN32
        const std::wstring wide = readonly.wstring();
        HANDLE writer = CreateFileW(wide.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                                    FILE_ATTRIBUTE_NORMAL, nullptr);
        CHECK(writer == INVALID_HANDLE_VALUE);
        if (writer != INVALID_HANDLE_VALUE) CloseHandle(writer);
#else
        Supply reader2(names, 8);
        const int fd = ::open(readonly.c_str(), O_RDWR | O_CLOEXEC);
        CHECK(fd >= 0);
        CHECK(::flock(fd, LOCK_EX | LOCK_NB) == -1 && errno == EWOULDBLOCK);
        CHECK(::close(fd) == 0);
#endif
    }
    CHECK(read_bytes(readonly) == before);
#ifdef _WIN32
    {
        const std::wstring wide = readonly.wstring();
        HANDLE writer = CreateFileW(wide.c_str(), GENERIC_WRITE, 0, nullptr, OPEN_EXISTING,
                                    FILE_ATTRIBUTE_NORMAL, nullptr);
        CHECK(writer != INVALID_HANDLE_VALUE);
        if (writer != INVALID_HANDLE_VALUE) CloseHandle(writer);
    }
#else
    {
        const int fd = ::open(readonly.c_str(), O_RDWR | O_CLOEXEC);
        CHECK(fd >= 0);
        CHECK(::flock(fd, LOCK_EX | LOCK_NB) == 0);
        EXPECT_THROW(Supply(utf8_paths({readonly}), 8));
        CHECK(::close(fd) == 0);
        const fs::path fifo = dir / "not-a-shard";
        if (::mkfifo(fifo.c_str(), 0600) == 0) {
            EXPECT_THROW(Supply(utf8_paths({fifo}), 8));
        } else {
#ifdef __linux__
            // DrvFS may not implement named pipes. Reopen a real pipe through
            // procfs, verify its type, and require the exact fstat rejection.
            const int reason = errno;
            CHECK(reason == ENOTSUP || reason == EPERM || reason == EINVAL || reason == ENOSYS);
            int fds[2];
            CHECK(::pipe(fds) == 0);
            const std::string path = "/proc/self/fd/" + std::to_string(fds[0]);
            struct stat info {};
            CHECK(::stat(path.c_str(), &info) == 0 && S_ISFIFO(info.st_mode));
            bool rejected = false;
            try { Supply supply({path}, 8); }
            catch (const std::runtime_error& e) {
                rejected = e.what() == "not a regular data shard: " + path;
            }
            CHECK(::close(fds[0]) == 0);
            CHECK(::close(fds[1]) == 0);
            CHECK(rejected);
            std::cout << "mkfifo errno=" << reason << "; verified S_IFIFO via pipe and procfs\n";
#else
            throw std::system_error(errno, std::generic_category(), "mkfifo");
#endif
        }
    }
#endif

    // UTF-8 narrow paths (workspace paths can contain non-ASCII characters).
    const fs::path unicode_dir = dir / fs::u8path(u8"\u8bcd\u5143-\u5206\u7247");
    fs::create_directories(unicode_dir);
    const fs::path unicode_file = unicode_dir / "tokens.bin";
    write_tokens(unicode_file, {4, 5, 6});
    check_all_reads({unicode_file}, {4, 5, 6}, 8);
}

} // namespace

int main() {
    try {
        test_learning_rate();
        fs::path temp_path;
        {
            TempDir temp;
            temp_path = temp.path;
            test_supply(temp.path);
        }
        CHECK(!fs::exists(temp_path));
        std::cout << "supply tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "supply tests failed: " << error.what() << '\n';
        return 1;
    }
}
