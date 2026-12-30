#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace wish {
using B = __nv_bfloat16;

// Default stream. Inputs and outputs are non-overlapping contiguous device buffers.
// RMSNorm has no affine parameters. add=true preserves the residual gradient.
void rms(const B* x, B* y, int T, int C);
void rms_backward(const B* x, const B* dy, B* dx, int T, int C, bool add);
void gelu(const B* x, B* y, int n);
void gelu_backward(const B* x, const B* dy, B* dx, int n);
void add(B* y, const B* x, int n);

// weights/dw: [256,C], positions/dp: [T,C], ids: [T]. Both gradients accumulate.
void embedding(const B* weights, const B* positions, const unsigned char* ids,
               B* out, int T, int C);
void embedding_backward(const B* dy, const unsigned char* ids, B* dw, B* dp,
                        int T, int C);

// One unscaled loss per row. Optional dlogits = factor * (probability - target).
void cross_entropy(const B* logits, const unsigned char* targets, B* dlogits,
                   float* losses, int T, float factor);

void test_ops();
}  // namespace wish
