#pragma once
#include "decoder.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace argo {

// SHA256(SHA256(concat(u32 name length, u64 bytes, name, payload))).
std::string tensor_digest(const std::vector<Span>& spans);

// SHA-256 of a read-only host buffer, lowercase hexadecimal.
std::string sha256_hex(const void* data, size_t bytes);

// Saves a checkpoint of ordered device-resident state. The file is written to
// an exclusive sibling temporary file, flushed, and published atomically without
// replacing an existing destination. Throws on any failure and leaves no
// destination behind on failure.
//
// Limits: signature 1..4096 bytes without NUL; 1..65535 uniquely named
// visible-ASCII blocks with names of at most 255 bytes; every block non-empty
// with a non-null device pointer; total state at most 64 GiB.
void save_snapshot(const std::string& path, const std::string& signature,
                   uint64_t step, uint64_t cursor, const std::vector<Span>& state);

// Restores a checkpoint into the ordered device-resident state. Header,
// signature, metadata, block names/order/lengths, exact file size and the
// SHA-256 digest are validated before a stable file is copied into device
// memory. step and cursor are updated only after all data is copied and the
// digest is verified again. Throws on any failure; callers must not continue
// training after an exception. A concurrent modification during the copy can
// leave device state partially overwritten, but it is detected and throws.
void load_snapshot(const std::string& path, const std::string& signature,
                   uint64_t& step, uint64_t& cursor, const std::vector<Span>& state);


// As load_snapshot, returning SHA-256 over the entire verified file (including trailer).
std::string load_identified(const std::string& path, const std::string& signature,
                            uint64_t& step, uint64_t& cursor, const std::vector<Span>& state);

} // namespace argo
