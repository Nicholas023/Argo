#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace argo::layers {
using B = __nv_bfloat16;
// Decode a single row-major matrix. One f32 scale per 64 weights.
void unpack_nf4(const uint8_t* codes,const float* scales,const float* book,B* out,int n,cudaStream_t stream);

// Device pointers are contiguous and row-major; work is enqueued on `stream`.
// Except for the aliases explicitly allowed below, buffers must not overlap.
// Invalid arguments throw std::invalid_argument, failed launches throw
// std::runtime_error. No function allocates memory or synchronizes the host.
// See capabilities.hpp for row and width limits. c is a positive multiple of 32,
// f a positive multiple of 8; token IDs are uint16. Widths count BF16 elements.

// Weighted RMSNorm: inv = rsqrt(mean_r(x[r,:]^2) + eps),
// y[r,c] = B((x[r,c] * inv) * w[c]). eps is finite and nonnegative.
void rms(const B* x, const B* w, B* y, int n, int c, float eps, cudaStream_t stream);

// Backward of `rms`. dx may alias dy. `partial` is scratch for n*c floats.
// dx[r,c] = inv * (dy[r,c]*w[c] - x[r,c]*coeff),
// coeff = (sum_j dy[r,j]*w[j]*x[r,j]) * inv^2 / c.
// dw[c] sums dy[r,c]*x[r,c]*inv in a fixed reduction order and is rounded
// once. `accumulate` affects only dw: true adds to it, false overwrites it.
void rms_back(const B* x, const B* w, const B* dy, B* dx, B* dw,
              float* partial, int n, int c, float eps, bool accumulate,
              cudaStream_t stream);

// Elementwise residual add: x[i] = B(x[i] + y[i]); count > 0. x may equal y.
void add(B* x, const B* y, int count, cudaStream_t stream);

// SwiGLU over packed rows [n, 2*f]: the first f columns are gate, the next f
// are up. Preserves the eager BF16 rounding points:
//   out[r,c] = B(B(gate / (1 + exp(-gate))) * up). out must not alias packed.
void gate(const B* packed, B* out, int n, int f, cudaStream_t stream);

// Backward of `gate`: dy is [n, f], dx is packed [n, 2*f]. dx may overwrite
// `packed`; dy must not alias packed or dx.
void gate_back(const B* packed, const B* dy, B* dx, int n, int f, cudaStream_t stream);

// Gather embedding rows: y[r,:] = w[ids[r],:]. Every id must be below the
// caller's vocabulary row count.
void embed(const B* w, const uint16_t* ids, B* y, int n, int c, cudaStream_t stream);

// Accumulate embedding gradients into an existing BF16 dw[vocab, c]. For each
// vocabulary row, occurrences are summed in ascending token order in FP32,
// then added to the old dw value and rounded once to BF16. The result is
// deterministic. `ids` values must be below vocab (not device-checked).
// `scratch` needs at least 3*n + 2*vocab ints (this implementation uses
// 2*vocab + n) and must not alias any other buffer.
void embed_back(const B* dy, const uint16_t* ids, B* dw, int* scratch,
                int n, int c, int vocab, cudaStream_t stream);
}  // namespace argo::layers
