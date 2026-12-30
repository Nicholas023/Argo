#pragma once
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <cstddef>

namespace argo::math {
using B=__nv_bfloat16;
void combine(const float* src,B* dst,int n,bool accumulate,cudaStream_t stream);
size_t partials(size_t n);
void square_sum(const B* x,int n,float* partial,cudaStream_t stream);
void sum(const float* x,int n,float* result,cudaStream_t stream);
}
