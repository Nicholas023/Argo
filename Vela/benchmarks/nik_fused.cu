// Nik-only benchmark operators. Not linked into libvela.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace {
using B = __nv_bfloat16;
constexpr int H = 2048, V = 36864;

template<bool Backward>
__global__ void gate(const B* in, const B* dy, B* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = i + (i / H) * H;
    const float x = float(in[p]), up = float(in[p + H]);
    const float den = 1.f + expf(-x);
    // Preserve the eager BF16 rounding points for SiLU and dSiLU input.
    const float silu = float(B(x / den));
    if constexpr (Backward) {
        const float s = 1.f / den;
        const float g = float(dy[i]);
        out[p] = B(float(B(up*g)) * (s * (1.f + x * (1.f - s))));
        out[p + H] = B(g * silu);
    } else {
        out[i] = B(silu * up);
    }
}

template<bool Max>
__device__ __forceinline__ float warp_reduce(float v) {
    #pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        float a = __shfl_down_sync(0xffffffffu, v, d);
        v = Max ? fmaxf(v,a) : v+a;
    }
    return v;
}

template<bool Max>
__device__ __forceinline__ float block_reduce(float v, float* sm) {
    int t = threadIdx.x;
    float a = warp_reduce<Max>(v);
    if ((t & 31) == 0) sm[t >> 5] = a;
    __syncthreads();
    if (t < 32) {
        float r = warp_reduce<Max>(sm[t]);
        if (!t) sm[0] = r;
    }
    __syncthreads();
    float r = sm[0];
    __syncthreads();
    return r;
}

// Each CTA owns a complete row. Only the private GEMM result is overwritten.
__global__ void nll(B* logits, const int64_t* labels, float* loss, float scale) {
    constexpr int N = 1024, R = V/N;
    __shared__ float sm[32];
    const int t = threadIdx.x;
    const int64_t label = labels[blockIdx.x];
    B* row = logits + blockIdx.x * V;
    const float target = label >= 0 && label < V ? float(row[label]) : __int_as_float(0x7fc00000);
    float z[R], m = -CUDART_INF_F;
    #pragma unroll
    for (int j=0; j<R; ++j) {
        z[j] = float(row[t+j*N]);
        m = fmaxf(m, z[j]);
    }
    m = block_reduce<true>(m,sm);
    float sum = 0.f;
    #pragma unroll
    for (int j=0; j<R; ++j) {
        z[j] = expf(z[j]-m);
        sum += z[j];
    }
    sum = block_reduce<false>(sum,sm);
    if (!t) loss[blockIdx.x] = (m - target) + logf(sum);
    const float inv = 1.f/sum;
    #pragma unroll
    for (int j=0; j<R; ++j) {
        int i=t+j*N;
        row[i] = B((z[j]*inv - float(i==label))*scale);
    }
}
}

extern "C" __declspec(dllexport) int nik_gate(int rows, const B* x, const B* dy, B* y, cudaStream_t stream) {
    if (rows < 1 || rows > 24576 || !x || !y) return int(cudaErrorInvalidValue);
    if (dy) gate<true><<<rows*(H/256),256,0,stream>>>(x,dy,y);
    else gate<false><<<rows*(H/256),256,0,stream>>>(x,nullptr,y);
    return int(cudaGetLastError());
}

extern "C" __declspec(dllexport) int nik_nll(int rows, B* z, const int64_t* labels, float* out,
                                              float scale, cudaStream_t stream) {
    if (rows < 1 || rows > 2048 || !z || !labels || !out) return int(cudaErrorInvalidValue);
    nll<<<rows,1024,0,stream>>>(z,labels,out,scale);
    return int(cudaGetLastError());
}
