#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include "snapshot.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_set>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <unistd.h>
#endif

#ifndef ARGO_SNAPSHOT_HOST_TEST
#include <cuda_runtime.h>
#endif

namespace argo {
namespace {
namespace fs = std::filesystem;
using Bytes = std::uint8_t;

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error("snapshot: " + message);
}

constexpr Bytes kMagic[8] = {'A', 'R', 'G', 'O', 'S', 'N', 'P', '1'};
constexpr uint32_t kVersion = 1;
constexpr size_t kFixedHeader = 56;
constexpr size_t kBlockHeader = 16;
constexpr size_t kDigest = 32;
constexpr size_t kMaxSignature = 4096;
constexpr size_t kMaxName = 255;
constexpr uint32_t kMaxBlocks = 65535;
constexpr uint64_t kMaxStateBytes = uint64_t{1} << 36; // 64 GiB
constexpr uint64_t kMaxFileBytes = kMaxStateBytes + kFixedHeader + kMaxSignature +
    uint64_t(kMaxBlocks) * (kBlockHeader + kMaxName) + kDigest;
constexpr size_t kChunk = size_t{1} << 20; // 1 MiB bounded transfer buffer

void put32(Bytes* p, uint32_t v) {
    p[0] = Bytes(v);
    p[1] = Bytes(v >> 8);
    p[2] = Bytes(v >> 16);
    p[3] = Bytes(v >> 24);
}

uint32_t get32(const Bytes* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) |
           (uint32_t(p[3]) << 24);
}

void put64(Bytes* p, uint64_t v) {
    put32(p, uint32_t(v));
    put32(p + 4, uint32_t(v >> 32));
}

uint64_t get64(const Bytes* p) {
    return uint64_t(get32(p)) | (uint64_t(get32(p + 4)) << 32);
}

void append32(std::vector<Bytes>& out, uint32_t v) {
    Bytes b[4];
    put32(b, v);
    out.insert(out.end(), b, b + 4);
}

void append64(std::vector<Bytes>& out, uint64_t v) {
    Bytes b[8];
    put64(b, v);
    out.insert(out.end(), b, b + 8);
}

uint64_t checked_add(uint64_t a, uint64_t b, const char* what) {
    if (a > std::numeric_limits<uint64_t>::max() - b) fail(std::string(what) + " overflows");
    return a + b;
}

#ifdef _WIN32
std::string os_error(unsigned long code) {
    return std::system_category().message(static_cast<int>(code));
}
#else
std::string os_error(int code) {
    return std::generic_category().message(code);
}
#endif

// SHA-256 (FIPS 180-4), streaming, self-contained.
class Sha256 {
    uint32_t state_[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                          0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    Bytes block_[64]{};
    size_t used_ = 0;
    uint64_t total_ = 0;

    static uint32_t rotr(uint32_t x, unsigned n) {
        return (x >> n) | (x << (32 - n));
    }

    void compress(const Bytes* p) {
        static const uint32_t k[64] = {
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
            0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
            0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
            0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
            0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
            0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
            0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
            0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
            0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) |
                   (uint32_t(p[4 * i + 2]) << 8) | uint32_t(p[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = state_[0], b = state_[1], c = state_[2], d = state_[3];
        uint32_t e = state_[4], f = state_[5], g = state_[6], h = state_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t s1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = h + s1 + ch + k[i] + w[i];
            const uint32_t s0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = s0 + maj;
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

public:
    void update(const void* data, size_t bytes) {
        const Bytes* p = static_cast<const Bytes*>(data);
        total_ += bytes;
        if (used_) {
            const size_t take = std::min(bytes, size_t{64} - used_);
            std::memcpy(block_ + used_, p, take);
            used_ += take;
            p += take;
            bytes -= take;
            if (used_ == 64) {
                compress(block_);
                used_ = 0;
            }
        }
        while (bytes >= 64) {
            compress(p);
            p += 64;
            bytes -= 64;
        }
        if (bytes) {
            std::memcpy(block_, p, bytes);
            used_ = bytes;
        }
    }

    std::array<Bytes, kDigest> finish() {
        const uint64_t bits = total_ * 8;
        block_[used_++] = 0x80;
        if (used_ > 56) {
            std::memset(block_ + used_, 0, 64 - used_);
            compress(block_);
            used_ = 0;
        }
        std::memset(block_ + used_, 0, 56 - used_);
        for (int i = 0; i < 8; ++i) block_[56 + i] = Bytes(bits >> (56 - 8 * i));
        compress(block_);
        std::array<Bytes, kDigest> out{};
        for (int i = 0; i < 8; ++i) {
            out[4 * i] = Bytes(state_[i] >> 24);
            out[4 * i + 1] = Bytes(state_[i] >> 16);
            out[4 * i + 2] = Bytes(state_[i] >> 8);
            out[4 * i + 3] = Bytes(state_[i]);
        }
        return out;
    }
};

bool equal_digest(const std::array<Bytes, kDigest>& a, const std::array<Bytes, kDigest>& b) {
    Bytes diff = 0;
    for (size_t i = 0; i < kDigest; ++i) diff = Bytes(diff | (a[i] ^ b[i]));
    return diff == 0;
}

bool valid_name(const std::string& name) {
    if (name.empty() || name.size() > kMaxName) return false;
    for (const unsigned char c : name) {
        if (c < 0x21 || c > 0x7e) return false;
    }
    return true;
}

void validate_signature(const std::string& signature) {
    if (signature.empty() || signature.size() > kMaxSignature) fail("invalid signature length");
    if (signature.find('\0') != std::string::npos) fail("signature contains a NUL byte");
}

uint64_t validate_state(const std::vector<Span>& state) {
    if (state.empty()) fail("state is empty");
    if (state.size() > kMaxBlocks) fail("too many state blocks");
    std::unordered_set<std::string> names;
    names.reserve(state.size());
    uint64_t total = 0;
    for (size_t i = 0; i < state.size(); ++i) {
        const Span& span = state[i];
        if (!valid_name(span.name)) fail("invalid state block name at index " + std::to_string(i));
        if (span.bytes == 0) fail("state block '" + span.name + "' is empty");
        if (!span.data) fail("state block '" + span.name + "' has a null pointer");
        const uint64_t bytes = uint64_t(span.bytes);
        if (bytes > kMaxStateBytes) fail("state block '" + span.name + "' is too large");
        if (total > kMaxStateBytes - bytes) fail("state exceeds the size limit");
        total += bytes;
        if (!names.insert(span.name).second) fail("duplicate state block name: " + span.name);
    }
    return total;
}

struct ParsedHeader {
    std::array<Bytes, kFixedHeader> fixed{};
    std::string signature;
    uint64_t step = 0, cursor = 0, stateBytes = 0;
    uint32_t blockCount = 0, signatureBytes = 0;
};

void parse_fixed_header(ParsedHeader& header) {
    const Bytes* p = header.fixed.data();
    if (std::memcmp(p, kMagic, sizeof(kMagic)) != 0) fail("not an Argo snapshot");
    if (get32(p + 8) != kVersion) fail("unsupported snapshot version");
    const uint32_t headerBytes = get32(p + 12);
    const uint32_t flags = get32(p + 16);
    const uint32_t reserved = get32(p + 20);
    if (flags != 0 || reserved != 0) fail("unsupported snapshot flags");
    header.step = get64(p + 24);
    header.cursor = get64(p + 32);
    header.stateBytes = get64(p + 40);
    header.blockCount = get32(p + 48);
    header.signatureBytes = get32(p + 52);
    if (header.signatureBytes == 0 || header.signatureBytes > kMaxSignature)
        fail("invalid snapshot signature length");
    if (headerBytes != uint32_t(kFixedHeader + header.signatureBytes))
        fail("invalid snapshot header length");
    if (header.blockCount == 0 || header.blockCount > kMaxBlocks) fail("invalid snapshot block count");
    if (header.stateBytes < header.blockCount || header.stateBytes > kMaxStateBytes)
        fail("invalid snapshot state length");
}

uint64_t temp_token() {
    static const uint64_t seed = []() -> uint64_t {
        uint64_t v = uint64_t(std::chrono::high_resolution_clock::now().time_since_epoch().count());
        try {
            std::random_device rd;
            v ^= uint64_t(rd()) << 32;
            v ^= uint64_t(rd());
        } catch (...) {
        }
        return v;
    }();
    static std::atomic<uint64_t> counter{0};
    return seed ^ ((counter.fetch_add(1, std::memory_order_relaxed) + 1) * 0x9e3779b97f4a7c15ULL);
}

class Reader {
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    uint64_t size_ = 0;

    void close_noexcept() noexcept {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

public:
    explicit Reader(const std::string& path) {
#ifdef _WIN32
        const fs::path native = fs::u8path(path);
        const HANDLE h = CreateFileW(native.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                     OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE)
            fail("cannot open '" + path + "' for reading: " + os_error(GetLastError()));
        handle_ = h;
        if (GetFileType(h) != FILE_TYPE_DISK) {
            close_noexcept();
            fail("snapshot path is not a regular file: " + path);
        }
        BY_HANDLE_FILE_INFORMATION info{};
        if (!GetFileInformationByHandle(h, &info) ||
            (info.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0) {
            close_noexcept();
            fail("snapshot path is not a regular file: " + path);
        }
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(h, &size) || size.QuadPart < 0) {
            close_noexcept();
            fail("cannot determine snapshot size: " + path);
        }
        size_ = uint64_t(size.QuadPart);
#else
        int fd = -1;
        do {
            fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
        } while (fd < 0 && errno == EINTR);
        if (fd < 0) fail("cannot open '" + path + "' for reading: " + os_error(errno));
        fd_ = fd;
        struct stat st{};
        if (::fstat(fd, &st) != 0) {
            const int e = errno;
            close_noexcept();
            fail("cannot inspect '" + path + "': " + os_error(e));
        }
        if (!S_ISREG(st.st_mode)) {
            close_noexcept();
            fail("snapshot path is not a regular file: " + path);
        }
        if (st.st_size < 0) {
            close_noexcept();
            fail("cannot determine snapshot size: " + path);
        }
        size_ = uint64_t(st.st_size);
#endif
    }

    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    ~Reader() { close_noexcept(); }

    uint64_t size() const { return size_; }

    uint64_t size_now() const {
#ifdef _WIN32
        LARGE_INTEGER size{};
        if (!GetFileSizeEx(handle_, &size) || size.QuadPart < 0)
            fail("cannot determine snapshot size");
        return uint64_t(size.QuadPart);
#else
        struct stat st{};
        if (::fstat(fd_, &st) != 0) fail("cannot determine snapshot size: " + os_error(errno));
        if (st.st_size < 0) fail("cannot determine snapshot size");
        return uint64_t(st.st_size);
#endif
    }

    void rewind() {
#ifdef _WIN32
        LARGE_INTEGER zero{};
        if (!SetFilePointerEx(handle_, zero, nullptr, FILE_BEGIN))
            fail("cannot seek in snapshot: " + os_error(GetLastError()));
#else
        if (::lseek(fd_, 0, SEEK_SET) != 0) fail("cannot seek in snapshot: " + os_error(errno));
#endif
    }

    void read(void* dst, size_t bytes) {
        Bytes* p = static_cast<Bytes*>(dst);
        size_t left = bytes;
#ifdef _WIN32
        while (left) {
            const DWORD take = DWORD(std::min<size_t>(left, size_t{1} << 30));
            DWORD got = 0;
            if (!ReadFile(handle_, p, take, &got, nullptr)) {
                const DWORD e = GetLastError();
                if (e == ERROR_HANDLE_EOF) fail("snapshot is truncated");
                fail("cannot read snapshot: " + os_error(e));
            }
            if (got == 0) fail("snapshot is truncated");
            p += got;
            left -= got;
        }
#else
        while (left) {
            const ssize_t got = ::read(fd_, p, left);
            if (got < 0) {
                if (errno == EINTR) continue;
                fail("cannot read snapshot: " + os_error(errno));
            }
            if (got == 0) fail("snapshot is truncated");
            p += size_t(got);
            left -= size_t(got);
        }
#endif
    }
};

class Writer {
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
    fs::path temp_;
    bool published_ = false;

    void close_noexcept() noexcept {
#ifdef _WIN32
        if (handle_ != INVALID_HANDLE_VALUE) {
            CloseHandle(handle_);
            handle_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
#endif
    }

public:
    explicit Writer(const fs::path& dest) {
        for (int attempt = 0; attempt < 128; ++attempt) {
            const uint64_t token = temp_token();
#ifdef _WIN32
            const std::wstring suffix = L".partial." + std::to_wstring(GetCurrentProcessId()) +
                                        L"." + std::to_wstring(token);
            fs::path candidate = dest;
            candidate += fs::path(suffix);
            const HANDLE h = CreateFileW(candidate.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                         FILE_ATTRIBUTE_NORMAL, nullptr);
            if (h != INVALID_HANDLE_VALUE) {
                handle_ = h;
                temp_ = candidate;
                return;
            }
            const DWORD e = GetLastError();
            if (e == ERROR_FILE_EXISTS || e == ERROR_ALREADY_EXISTS) continue;
            fail("cannot create temporary snapshot: " + os_error(e));
#else
            const std::string suffix = ".partial." + std::to_string(::getpid()) + "." +
                                       std::to_string(token);
            fs::path candidate = dest;
            candidate += suffix;
            const int fd = ::open(candidate.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
            if (fd >= 0) {
                fd_ = fd;
                temp_ = candidate;
                return;
            }
            const int e = errno;
            if (e == EEXIST) continue;
            fail("cannot create temporary snapshot: " + os_error(e));
#endif
        }
        fail("cannot create a unique temporary snapshot file");
    }

    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;

    ~Writer() {
        close_noexcept();
#ifdef _WIN32
        if (!published_) {
            std::error_code ec;
            fs::remove(temp_, ec);
        }
#else
        if (!temp_.empty()) ::unlink(temp_.c_str());
#endif
    }

    void write(const void* data, size_t bytes) {
        const Bytes* p = static_cast<const Bytes*>(data);
        size_t left = bytes;
#ifdef _WIN32
        while (left) {
            const DWORD take = DWORD(std::min<size_t>(left, size_t{1} << 30));
            DWORD wrote = 0;
            if (!WriteFile(handle_, p, take, &wrote, nullptr) || wrote == 0)
                fail("cannot write temporary snapshot: " + os_error(GetLastError()));
            p += wrote;
            left -= wrote;
        }
#else
        while (left) {
            const ssize_t wrote = ::write(fd_, p, left);
            if (wrote < 0) {
                if (errno == EINTR) continue;
                fail("cannot write temporary snapshot: " + os_error(errno));
            }
            if (wrote == 0) fail("cannot write temporary snapshot: short write");
            p += size_t(wrote);
            left -= size_t(wrote);
        }
#endif
    }

    void publish(const fs::path& dest) {
#ifdef _WIN32
        if (!FlushFileBuffers(handle_))
            fail("cannot flush temporary snapshot: " + os_error(GetLastError()));
        if (!CloseHandle(handle_)) {
            const DWORD e = GetLastError();
            handle_ = INVALID_HANDLE_VALUE;
            fail("cannot close temporary snapshot: " + os_error(e));
        }
        handle_ = INVALID_HANDLE_VALUE;
        if (!MoveFileW(temp_.c_str(), dest.c_str()))
            fail("cannot publish snapshot (destination exists or inaccessible): " +
                 os_error(GetLastError()));
        published_ = true;
#else
        for (;;) {
            if (::fsync(fd_) == 0) break;
            if (errno == EINTR) continue;
            if (errno != EINVAL) fail("cannot flush temporary snapshot: " + os_error(errno));
            break;
        }
        const int rc = ::close(fd_);
        fd_ = -1;
        if (rc != 0) fail("cannot close temporary snapshot: " + os_error(errno));
        if (::link(temp_.c_str(), dest.c_str()) != 0)
            fail("cannot publish snapshot (destination exists or inaccessible): " + os_error(errno));
        published_ = true;
        (void)::unlink(temp_.c_str());
        const fs::path parent = dest.parent_path();
        const std::string dir = parent.empty() ? std::string(".") : parent.string();
        const int dfd = ::open(dir.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY);
        if (dfd >= 0) {
            (void)::fsync(dfd);
            (void)::close(dfd);
        }
#endif
    }
};

} // namespace

std::string tensor_digest(const std::vector<Span>& spans) {
    validate_state(spans); Sha256 hash; std::vector<Bytes> buffer(kChunk);
    for(const auto& span:spans) {
        Bytes lengths[12]; put32(lengths,uint32_t(span.name.size())); put64(lengths+4,span.bytes);
        hash.update(lengths,sizeof(lengths)); hash.update(span.name.data(),span.name.size());
        for(size_t offset=0;offset<span.bytes;) {
            const size_t n=std::min(kChunk,span.bytes-offset);
            const auto* src=static_cast<const Bytes*>(span.data)+offset;
#ifdef ARGO_SNAPSHOT_HOST_TEST
            hash.update(src,n);
#else
            if(cudaMemcpy(buffer.data(),src,n,cudaMemcpyDeviceToHost)!=cudaSuccess) fail("cannot read policy identity");
            hash.update(buffer.data(),n);
#endif
            offset+=n;
        }
    }
    const auto tag=hash.finish(); return sha256_hex(tag.data(),tag.size());
}

std::string sha256_hex(const void* data, size_t bytes) {
    Sha256 sha;
    sha.update(data, bytes);
    static constexpr char hex[] = "0123456789abcdef";
    std::string result;
    result.reserve(2 * kDigest);
    for (auto byte : sha.finish()) {
        result += hex[byte >> 4];
        result += hex[byte & 15];
    }
    return result;
}

void save_snapshot(const std::string& path, const std::string& signature, uint64_t step,
                   uint64_t cursor, const std::vector<Span>& state) {
    validate_signature(signature);
    const uint64_t total = validate_state(state);
    if (path.empty()) fail("snapshot path is empty");
    const fs::path dest = fs::u8path(path);
    if (!dest.has_filename()) fail("invalid snapshot path");
    const fs::path file_name = dest.filename();
    if (file_name == fs::path(".") || file_name == fs::path("..")) fail("invalid snapshot path");
    const fs::path parent = dest.parent_path();
    if (!parent.empty()) {
        std::error_code ec;
        fs::create_directories(parent, ec);
        if (ec) fail("cannot create snapshot directory: " + ec.message());
    }
    std::error_code ec;
    const fs::file_status status = fs::symlink_status(dest, ec);
    if (!ec && status.type() != fs::file_type::not_found)
        fail("destination already exists: " + path);
    if (ec && ec != std::errc::no_such_file_or_directory)
        fail("cannot inspect destination '" + path + "': " + ec.message());

    const uint32_t signatureBytes = uint32_t(signature.size());
    const uint32_t blocks = uint32_t(state.size());
    std::vector<Bytes> header;
    header.reserve(kFixedHeader + signature.size());
    header.insert(header.end(), kMagic, kMagic + sizeof(kMagic));
    append32(header, kVersion);
    append32(header, uint32_t(kFixedHeader + signature.size()));
    append32(header, 0u);
    append32(header, 0u);
    append64(header, step);
    append64(header, cursor);
    append64(header, total);
    append32(header, blocks);
    append32(header, signatureBytes);
    if (header.size() != kFixedHeader) fail("internal snapshot header size error");
    header.insert(header.end(), signature.begin(), signature.end());

    std::vector<Bytes> buffer(kChunk);
    Writer out(dest);
    Sha256 sha;
    sha.update(header.data(), header.size());
    out.write(header.data(), header.size());
    std::array<Bytes, kBlockHeader> block{};
    for (const Span& span : state) {
        put32(block.data(), uint32_t(span.name.size()));
        put32(block.data() + 4, 0u);
        put64(block.data() + 8, uint64_t(span.bytes));
        out.write(block.data(), block.size());
        sha.update(block.data(), block.size());
        out.write(span.name.data(), span.name.size());
        sha.update(span.name.data(), span.name.size());
        uint64_t off = 0;
        while (off < uint64_t(span.bytes)) {
            const size_t take = size_t(std::min<uint64_t>(kChunk, uint64_t(span.bytes) - off));
#ifdef ARGO_SNAPSHOT_HOST_TEST
            // Only check_snapshot uses host-backed spans. The file format and I/O are identical.
            std::memcpy(buffer.data(), static_cast<const Bytes*>(span.data) + size_t(off), take);
#else
            const cudaError_t err = cudaMemcpy(
                buffer.data(), static_cast<const Bytes*>(span.data) + size_t(off), take,
                cudaMemcpyDeviceToHost);
            if (err != cudaSuccess)
                fail("cudaMemcpy failed for state block '" + span.name + "': " +
                     std::string(cudaGetErrorString(err)));
#endif
            out.write(buffer.data(), take);
            sha.update(buffer.data(), take);
            off += take;
        }
    }
    const std::array<Bytes, kDigest> digest = sha.finish();
    out.write(digest.data(), digest.size());
    out.publish(dest);
}

void load_snapshot(const std::string& path, const std::string& signature, uint64_t& step,
                   uint64_t& cursor, const std::vector<Span>& state) {
    (void)load_identified(path, signature, step, cursor, state);
}

std::string load_identified(const std::string& path, const std::string& signature,
                            uint64_t& step, uint64_t& cursor, const std::vector<Span>& state) {
    std::array<Bytes, kDigest> verified{};
    validate_signature(signature);
    const uint64_t total = validate_state(state);
    if (path.empty()) fail("snapshot path is empty");
    Reader in(path);
    if (in.size() > kMaxFileBytes) fail("snapshot exceeds size limit");
    constexpr uint64_t kMinFile = uint64_t(kFixedHeader + kDigest + kBlockHeader + 3);
    if (in.size() < kMinFile) fail("snapshot is truncated");

    ParsedHeader header;
    {
        in.rewind();
        if (in.size_now() != in.size()) fail("snapshot size changed while reading");
        in.read(header.fixed.data(), kFixedHeader);
        parse_fixed_header(header);
        header.signature.assign(header.signatureBytes, '\0');
        in.read(header.signature.data(), header.signatureBytes);
        validate_signature(header.signature);
        if (header.signature != signature) fail("snapshot signature mismatch");
        if (header.blockCount != state.size()) fail("snapshot block count mismatch");
        if (header.stateBytes != total) fail("snapshot state length mismatch");
        uint64_t expected = uint64_t(kFixedHeader) + header.signatureBytes;
        for (const Span& span : state) {
            expected = checked_add(expected, uint64_t(kBlockHeader) + span.name.size(),
                                   "snapshot length");
            expected = checked_add(expected, uint64_t(span.bytes), "snapshot length");
        }
        expected = checked_add(expected, kDigest, "snapshot length");
        if (expected > kMaxFileBytes) fail("snapshot exceeds size limit");
        if (in.size() != expected) fail("snapshot file size mismatch");

        Sha256 sha;
        sha.update(header.fixed.data(), kFixedHeader);
        sha.update(header.signature.data(), header.signature.size());
        std::vector<Bytes> buffer(kChunk);
        std::array<Bytes, kMaxName> name{};
        for (size_t i = 0; i < state.size(); ++i) {
            std::array<Bytes, kBlockHeader> block{};
            in.read(block.data(), kBlockHeader);
            sha.update(block.data(), kBlockHeader);
            const uint32_t nameBytes = get32(block.data());
            const uint32_t reserved = get32(block.data() + 4);
            const uint64_t dataBytes = get64(block.data() + 8);
            if (reserved != 0) fail("unsupported snapshot block flags");
            if (nameBytes == 0 || nameBytes > kMaxName)
                fail("invalid snapshot block name length");
            if (dataBytes != uint64_t(state[i].bytes))
                fail("snapshot block length mismatch at index " + std::to_string(i));
            in.read(name.data(), nameBytes);
            sha.update(name.data(), nameBytes);
            if (state[i].name.size() != nameBytes ||
                std::memcmp(state[i].name.data(), name.data(), nameBytes) != 0)
                fail("snapshot block name or order mismatch at index " + std::to_string(i));
            uint64_t off = 0;
            while (off < dataBytes) {
                const size_t take = size_t(std::min<uint64_t>(kChunk, dataBytes - off));
                in.read(buffer.data(), take);
                sha.update(buffer.data(), take);
                off += take;
            }
        }
        std::array<Bytes, kDigest> tag{};
        in.read(tag.data(), kDigest);
        const std::array<Bytes, kDigest> digest = sha.finish();
        if (!equal_digest(digest, tag)) fail("snapshot integrity digest mismatch");
        verified = digest;
        if (in.size_now() != in.size()) fail("snapshot size changed while reading");
    }

    // The stable file was fully authenticated above. The second pass hashes the
    // exact bytes copied into device memory; any concurrent change is detected.
    in.rewind();
    if (in.size_now() != in.size()) fail("snapshot size changed while reading");
    std::array<Bytes, kFixedHeader> fixed{};
    in.read(fixed.data(), kFixedHeader);
    if (fixed != header.fixed) fail("snapshot changed while reading");
    Sha256 sha;
    sha.update(fixed.data(), kFixedHeader);
    std::vector<Bytes> signatureBytes(header.signature.size());
    in.read(signatureBytes.data(), signatureBytes.size());
    sha.update(signatureBytes.data(), signatureBytes.size());
    if (std::memcmp(signatureBytes.data(), header.signature.data(), signatureBytes.size()) != 0)
        fail("snapshot changed while reading");
    std::vector<Bytes> buffer(kChunk);
    std::array<Bytes, kMaxName> name{};
    for (size_t i = 0; i < state.size(); ++i) {
        const Span& span = state[i];
        std::array<Bytes, kBlockHeader> block{};
        in.read(block.data(), kBlockHeader);
        sha.update(block.data(), kBlockHeader);
        std::array<Bytes, kBlockHeader> want{};
        put32(want.data(), uint32_t(span.name.size()));
        put32(want.data() + 4, 0u);
        put64(want.data() + 8, uint64_t(span.bytes));
        if (block != want) fail("snapshot changed while reading");
        in.read(name.data(), span.name.size());
        sha.update(name.data(), span.name.size());
        if (std::memcmp(name.data(), span.name.data(), span.name.size()) != 0)
            fail("snapshot changed while reading");
        uint64_t off = 0;
        const uint64_t bytes = uint64_t(span.bytes);
        while (off < bytes) {
            const size_t take = size_t(std::min<uint64_t>(kChunk, bytes - off));
            in.read(buffer.data(), take);
            sha.update(buffer.data(), take);
#ifdef ARGO_SNAPSHOT_HOST_TEST
            std::memcpy(static_cast<Bytes*>(span.data) + size_t(off), buffer.data(), take);
#else
            const cudaError_t err = cudaMemcpy(
                static_cast<Bytes*>(span.data) + size_t(off), buffer.data(), take,
                cudaMemcpyHostToDevice);
            if (err != cudaSuccess)
                fail("cudaMemcpy failed for state block '" + span.name + "': " +
                     std::string(cudaGetErrorString(err)));
#endif
            off += take;
        }
    }
    std::array<Bytes, kDigest> tag{};
    in.read(tag.data(), kDigest);
    auto file_sha = sha;
    const std::array<Bytes, kDigest> digest = sha.finish();
    if (!equal_digest(digest, tag) || !equal_digest(digest, verified)) fail("snapshot changed while reading");
    if (in.size_now() != in.size()) fail("snapshot size changed while reading");
    step = header.step;
    cursor = header.cursor;
    file_sha.update(tag.data(), tag.size());
    static constexpr char digits[] = "0123456789abcdef";
    std::string hex;
    for(auto b : file_sha.finish()) { hex += digits[b >> 4]; hex += digits[b & 15]; }
    return hex;
}

} // namespace argo
