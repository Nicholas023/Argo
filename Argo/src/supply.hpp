#pragma once
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <system_error>
#include <unistd.h>
#endif
#include "capabilities.hpp"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace argo {

// Read-only, ordered shards of little-endian uint16 tokens. Adjacent shards must
// overlap in exactly one equal boundary token; duplicate boundaries are not
// counted as prediction targets. Signature covers file count, order, sizes and
// content (FNV-1a integrity check, not an adversarial authenticator).
class Supply {
    struct Shard {
#ifdef _WIN32
        HANDLE file = INVALID_HANDLE_VALUE;
        HANDLE mapping = nullptr;
#else
        int file = -1;
#endif
        const unsigned char* data = nullptr;
        std::uint64_t tokens = 0;

        Shard() = default;
        Shard(const Shard&) = delete;
        Shard& operator=(const Shard&) = delete;
        Shard(Shard&& other) noexcept { swap(other); }
        Shard& operator=(Shard&& other) noexcept {
            Shard tmp(std::move(other));
            swap(tmp);
            return *this;
        }
        void swap(Shard& other) noexcept {
            std::swap(file, other.file);
#ifdef _WIN32
            std::swap(mapping, other.mapping);
#endif
            std::swap(data, other.data);
            std::swap(tokens, other.tokens);
        }
        ~Shard() {
#ifdef _WIN32
            if (data) UnmapViewOfFile(data);
            if (mapping) CloseHandle(mapping);
            if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
#else
            if (data) ::munmap(const_cast<unsigned char*>(data), static_cast<std::size_t>(tokens * 2));
            if (file >= 0) ::close(file);
#endif
        }
    };

    static constexpr std::uint64_t offset_ = 14695981039346656037ull;
    static constexpr std::uint64_t prime_ = 1099511628211ull;

    std::vector<Shard> shards_;
    std::vector<std::uint64_t> starts_; // First prediction target of each shard.
    std::uint64_t size_ = 0;
    std::string signature_;

    static std::uint16_t token_at(const Shard& shard, std::uint64_t index) {
        const std::size_t offset = static_cast<std::size_t>(index * 2);
        return static_cast<std::uint16_t>(
            static_cast<std::uint16_t>(shard.data[offset]) |
            (static_cast<std::uint16_t>(shard.data[offset + 1]) << 8));
    }

    static std::uint64_t mix(std::uint64_t hash, const void* ptr, std::size_t size) {
        const auto* bytes = static_cast<const unsigned char*>(ptr);
        for (std::size_t i = 0; i < size; ++i)
            hash = (hash ^ bytes[i]) * prime_;
        return hash;
    }

    static std::uint64_t mix_u64(std::uint64_t hash, std::uint64_t value) {
        for (int i = 0; i < 8; ++i) {
            hash = (hash ^ (value & 0xffu)) * prime_;
            value >>= 8;
        }
        return hash;
    }

    static std::string hex64(std::uint64_t value) {
        static constexpr char digits[] = "0123456789abcdef";
        std::string text(16, '0');
        for (int i = 15; i >= 0; --i) {
            text[static_cast<std::size_t>(i)] = digits[value & 0xfu];
            value >>= 4;
        }
        return text;
    }

public:
    Supply(const std::vector<std::string>& files, int vocab) {
        if (files.empty())
            throw std::runtime_error("supply requires at least one token shard");
        if (vocab <= 0 || vocab > caps::vocabulary)
            throw std::runtime_error("vocabulary must be in 1..65536");

        shards_.reserve(files.size());
        starts_.reserve(files.size());
        std::uint64_t hash = mix(offset_, "argo-supply-v1", sizeof("argo-supply-v1") - 1);
        hash = mix_u64(hash, static_cast<std::uint64_t>(files.size()));

        for (std::size_t i = 0; i < files.size(); ++i) {
            Shard shard;
            const std::filesystem::path path = std::filesystem::u8path(files[i]);
#ifdef _WIN32
            shard.file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                     OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
            if (shard.file == INVALID_HANDLE_VALUE) {
                const DWORD error = GetLastError();
                throw std::runtime_error("cannot open data shard " + std::to_string(i) +
                                         " (" + files[i] + "): Win32 error " +
                                         std::to_string(static_cast<unsigned long>(error)));
            }

            LARGE_INTEGER length{};
            if (!GetFileSizeEx(shard.file, &length)) {
                const DWORD error = GetLastError();
                throw std::runtime_error("cannot size data shard " + std::to_string(i) +
                                         ": Win32 error " +
                                         std::to_string(static_cast<unsigned long>(error)));
            }
            if (length.QuadPart <= 0)
                throw std::runtime_error("data shard is empty: " + files[i]);
            const std::uint64_t bytes = static_cast<std::uint64_t>(length.QuadPart);
#else
            auto io_error = [&](const char* op) {
                const int code = errno;
                return std::system_error(code, std::generic_category(),
                    std::string("cannot ") + op + " data shard " + std::to_string(i) + " (" + files[i] + ")");
            };
            // O_NONBLOCK prevents a FIFO passed by mistake from hanging the reader.
            shard.file = ::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK);
            if (shard.file < 0) throw io_error("open");
            struct stat info{};
            if (::fstat(shard.file, &info) != 0) throw io_error("stat");
            if (!S_ISREG(info.st_mode))
                throw std::runtime_error("not a regular data shard: " + files[i]);
            // Advisory only: the caller must keep mapped files immutable.
            if (::flock(shard.file, LOCK_SH | LOCK_NB) != 0) throw io_error("lock");
            if (::fstat(shard.file, &info) != 0) throw io_error("size");
            if (info.st_size <= 0)
                throw std::runtime_error("data shard is empty: " + files[i]);
            const std::uint64_t bytes = static_cast<std::uint64_t>(info.st_size);
#endif
            if ((bytes & 1u) != 0)
                throw std::runtime_error("data shard has an odd byte length: " + files[i]);
            if (bytes > std::numeric_limits<std::size_t>::max())
                throw std::runtime_error("data shard is too large to map: " + files[i]);
            shard.tokens = bytes / 2;

#ifdef _WIN32
            shard.mapping = CreateFileMappingW(shard.file, nullptr, PAGE_READONLY, 0, 0, nullptr);
            if (!shard.mapping) {
                const DWORD error = GetLastError();
                throw std::runtime_error("cannot create read-only mapping for shard " +
                                         std::to_string(i) + ": Win32 error " +
                                         std::to_string(static_cast<unsigned long>(error)));
            }
            shard.data = static_cast<const unsigned char*>(
                MapViewOfFile(shard.mapping, FILE_MAP_READ, 0, 0, 0));
            if (!shard.data) {
                const DWORD error = GetLastError();
                throw std::runtime_error("cannot map data shard " + std::to_string(i) +
                                         ": Win32 error " +
                                         std::to_string(static_cast<unsigned long>(error)));
            }
#else
            void* view = ::mmap(nullptr, static_cast<std::size_t>(bytes), PROT_READ,
                                MAP_PRIVATE, shard.file, 0);
            if (view == MAP_FAILED) throw io_error("map");
            shard.data = static_cast<const unsigned char*>(view);
#endif

            if (!shards_.empty() &&
                token_at(shards_.back(), shards_.back().tokens - 1) != token_at(shard, 0))
                throw std::runtime_error("boundary token mismatch between shards " +
                                         std::to_string(i - 1) + " and " + std::to_string(i));

            hash = mix_u64(hash, bytes);
            for (std::uint64_t k = 0; k < shard.tokens; ++k) {
                const std::size_t offset = static_cast<std::size_t>(k * 2);
                const unsigned char lo = shard.data[offset];
                const unsigned char hi = shard.data[offset + 1];
                if ((static_cast<std::uint32_t>(lo) |
                     (static_cast<std::uint32_t>(hi) << 8)) >=
                    static_cast<std::uint32_t>(vocab))
                    throw std::runtime_error("token out of vocabulary in shard " +
                                             std::to_string(i));
                hash = (hash ^ lo) * prime_;
                hash = (hash ^ hi) * prime_;
            }

            const std::uint64_t predictions = shard.tokens - 1;
            if (size_ > std::numeric_limits<std::uint64_t>::max() - predictions)
                throw std::runtime_error("total prediction target count overflow");
            starts_.push_back(size_);
            size_ += predictions;
            shards_.push_back(std::move(shard));
        }
        signature_ = "argo-supply-v1:" + hex64(hash);
    }

    Supply(const Supply&) = delete;
    Supply& operator=(const Supply&) = delete;
    Supply(Supply&&) noexcept = default;
    Supply& operator=(Supply&&) noexcept = default;

    // Total prediction targets: sum(tokens - 1) over all input files.
    std::uint64_t size() const { return size_; }
    // The mapped bytes are borrowed only for the synchronous visitor.
    template<class Visit> void for_each_shard(Visit visit) const {
        for (std::size_t i = 0; i < shards_.size(); ++i) {
            const auto& s = shards_[i];
            visit(i, s.data, static_cast<std::size_t>(s.tokens * 2));
        }
    }
    std::string signature() const { return signature_; }

    // Random-access read of one input token plus `targets` prediction targets.
    // `cursor` counts consumed prediction targets in [0, size()].
    void read(std::uint64_t cursor, std::size_t targets,
              std::vector<std::uint16_t>& dest) const {
        if (cursor > size_ || static_cast<std::uint64_t>(targets) > size_ - cursor ||
            targets >= std::numeric_limits<std::size_t>::max())
            throw std::runtime_error("supply read range out of bounds");
        const std::size_t need = targets + 1;
        dest.resize(need);

        std::size_t out = 0;
        std::uint64_t position = cursor;
        const auto it = std::upper_bound(starts_.begin(), starts_.end(), position);
        if (it == starts_.begin())
            throw std::runtime_error("supply internal cursor mapping failure");
        std::size_t index = static_cast<std::size_t>(it - starts_.begin() - 1);
        while (out < need) {
            if (index >= shards_.size())
                throw std::runtime_error("supply internal cursor mapping failure");
            const Shard& shard = shards_[index];
            const std::uint64_t local = position - starts_[index];
            const std::uint64_t limit =
                index + 1 == shards_.size() ? shard.tokens : shard.tokens - 1;
            if (local > limit)
                throw std::runtime_error("supply internal cursor mapping failure");
            const std::uint64_t count = std::min<std::uint64_t>(
                limit - local, static_cast<std::uint64_t>(need - out));
            for (std::uint64_t k = 0; k < count; ++k)
                dest[out + static_cast<std::size_t>(k)] = token_at(shard, local + k);
            out += static_cast<std::size_t>(count);
            position += count;
            ++index;
        }
    }
};

// 1-based step. Linear warmup to `peak`; cosine decay to 10% of `peak` at
// `total`. warmup == 0 starts at step 1/total of the cosine curve;
// warmup == total ends at peak (no decay phase). Throws on invalid arguments.
inline float learning_rate(std::uint64_t step, std::uint64_t total,
                           std::uint64_t warmup, float peak) {
    if (total == 0)
        throw std::runtime_error("learning rate schedule requires at least one step");
    if (step == 0 || step > total)
        throw std::runtime_error("learning rate step must be in 1..total");
    if (warmup > total)
        throw std::runtime_error("learning rate warmup exceeds total steps");
    if (!std::isfinite(peak) || peak < 0.0f)
        throw std::runtime_error("learning rate peak must be finite and non-negative");

    if (warmup > 0 && step <= warmup)
        return static_cast<float>(static_cast<double>(peak) *
                                  static_cast<double>(step) /
                                  static_cast<double>(warmup));
    constexpr double pi = 3.14159265358979323846;
    const double progress = static_cast<double>(step - warmup) /
                            static_cast<double>(total - warmup);
    const double factor = 0.1 + 0.9 * 0.5 * (1.0 + std::cos(pi * progress));
    return static_cast<float>(static_cast<double>(peak) * factor);
}

} // namespace argo
