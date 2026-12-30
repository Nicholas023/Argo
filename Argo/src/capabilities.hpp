#pragma once
#include <cstdint>
#include <limits>
#include <vela/limits.hpp>

namespace argo::caps {
using Vela = vela::Limits;
constexpr int vocabulary = 1 + int((std::numeric_limits<std::uint16_t>::max)());
constexpr int row_limit = INT_MAX / Vela::head_dim;
constexpr int width_limit = Vela::heads * Vela::head_dim;
constexpr bool valid_vocab(int v) { return v >= 8 && v <= vocabulary && v % 8 == 0; }
static_assert(width_limit <= 1024, "embedding backward needs one thread per channel");
static_assert(1 + (row_limit - 1) / 65535 <= 65535, "gate grid.z overflow");
} // namespace argo::caps
