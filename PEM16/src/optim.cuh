#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime_api.h>

namespace wish {
using B = __nv_bfloat16;

// AdamW interprets beta and rho as beta1 and beta2, respectively.
struct Opt {
    float lr, beta, rho, decay, eps;
    float grad_scale = 1.f; // [0,1], e.g. global norm clipping before the update
};

// Device buffers, contiguous, n elements each. Default stream unless specified.
// Zero-initialize all optimizer buffers; the first update uses step=1.
// Keep tensor ordering, seed, step AND residuals when resuming. Use a distinct
// seed per independently launched parameter group to decorrelate rounding.
// State: high byte unsigned E5M3, low byte signed direction in [-127,127].
// Residual: signed distance to w on the 15-mantissa-bit grid (not a float).
void pem(B* w, const B* g, unsigned short* state, signed char* residual, int n,
         Opt opt, unsigned long long seed, unsigned long long step,
         cudaStream_t stream = nullptr);

void adam(B* w, const B* g, float* m, float* v, signed char* residual, int n,
          Opt opt, unsigned long long step, unsigned long long seed = 0,
          cudaStream_t stream = nullptr);

void test_optim();
} // namespace wish
