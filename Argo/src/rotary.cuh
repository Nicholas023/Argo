#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace argo::rotary {
using B = __nv_bfloat16;

// Device buffers are contiguous CUDA memory owned by the caller. No allocation is
// performed here. Shapes are checked and failures throw std::exception.
// packed: [n, (h + 2g) * d] = Q(h) K(g) V(g); q: [n, h, d] BTHD; k,v: [n, g, d].
// qw,kw: [d] BF16 RMSNorm scales shared by all heads; cos,sin: [t, d/2] BF16.
// d must be 64 (Vela head width). g divides h. Position is row % t.
// Outputs q,k,v must not overlap packed or each other.
void forward(const B* packed, const B* qw, const B* kw, const B* cos, const B* sin,
             B* q, B* k, B* v, int n, int t, int h, int g, int d, float eps,
             cudaStream_t stream);

// dx always overwrites and may equal packed. accumulate adds to dqw/dkw instead
// of overwriting them; both weight gradients are always written.
// scratch holds partial_count(n, h, g, d) floats, which is at most n*(h+g)*d.
// dq,dk,dv and dx must be disjoint from each other unless dx equals packed.
void backward(const B* packed, const B* qw, const B* kw, const B* cos, const B* sin,
              const B* dq, const B* dk, const B* dv, B* dx, B* dqw, B* dkw,
              float* scratch, int n, int t, int h, int g, int d, float eps,
              bool accumulate, cudaStream_t stream);

// Exact scratch size in float elements; usable offline without a device.
size_t partial_count(int n, int h, int g, int d);

// logits: [rows, vocab] BF16, replaced in place by grad_scale * (softmax - target).
// losses: [rows] float, unnormalized positive cross entropy (not scaled).
// vocab is a multiple of 8 in [8, 65536]; any positive rows are accepted.
// Out-of-range labels produce NaN loss and an unmodified softmax gradient.
void nll(B* logits, const uint16_t* labels, float* losses, int rows, int vocab,
         float grad_scale, cudaStream_t stream);

}  // namespace argo::rotary
