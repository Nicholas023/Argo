#pragma once

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>

namespace wish {
using B = __nv_bfloat16;

// Single sequence, row-major. All buffers are disjoint and caller-owned.
// T: sequence length (1..512), C: channels (1..1024), H: heads dividing C.
// The handle must use host scalar pointers; all work follows its CUDA stream.
// qkv[T,3,C] -> prob[H,T,T] (retained for backward), y[T,C].
void attend(cublasHandle_t h, const B* qkv, B* prob, B* y, int T, int C, int H);

// dy[T,C] -> dqkv[T,3,C] (overwrite). dprob[H,T,T] is scratch.
void attend_backward(cublasHandle_t h, const B* qkv, const B* prob, const B* dy,
                     B* dqkv, B* dprob, int T, int C, int H);

void test_attention();
}  // namespace wish
