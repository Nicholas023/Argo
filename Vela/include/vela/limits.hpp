#pragma once
#include <climits>

namespace vela {
// CPU-only: keep offline planning and the device launch contract identical.
struct Limits {
    static constexpr int sequence = 8192, heads = 12, head_dim = 64;
    static constexpr int grid_z = 65535;
    // One batch per grid.z slice. Q/O offsets are signed BF16 element indices.
    static constexpr int max_batch(int t, int h) noexcept {
        if (t < 1 || t > sequence || h < 1 || h > heads) return 0;
        const int by_index = INT_MAX / (t * h * head_dim);
        return by_index < grid_z ? by_index : grid_z;
    }
};
} // namespace vela
