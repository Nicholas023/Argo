// Nik 12Q/4KV, D=64. One warp per head, adjacent rotary pairs per lane.
#include <cuda_runtime.h>
#include <cuda_bf16.h>

namespace {
using P = __nv_bfloat162;
constexpr int Group = 16;

__device__ __forceinline__ float warp_sum(float a) {
    #pragma unroll
    for (int i=16; i; i>>=1) a += __shfl_xor_sync(0xffffffffu, a, i);
    return a;
}

__device__ __forceinline__ float inv_rms(float2 x) {
    return rsqrtf(warp_sum(x.x*x.x + x.y*x.y) * (1.f/64) + 1.e-6f);
}

// Preserve the two BF16 multiplications and add/subtract of eager RoPE.
template<bool Back>
__device__ __forceinline__ P rotate(P x, __nv_bfloat16 c, __nv_bfloat16 s) {
    P a = __hmul2(x, P(c,c));
    P b = __hmul2(P(x.y,x.x), P(s,s));
    if constexpr (Back) return P(__hadd(a.x,b.x),__hsub(a.y,b.y));
    return P(__hsub(a.x,b.x),__hadd(a.y,b.y));
}

__global__ void prepare(int rows, int t, const P* x, const P* wq, const P* wk,
                        const __nv_bfloat16* cos, const __nv_bfloat16* sin, P* q, P* k, P* v) {
    int lane = threadIdx.x % 32, id = blockIdx.x*8 + threadIdx.x/32;
    int row = id/16, h = id%16;
    if (row >= rows) return;
    bool key = h >= 12;
    int z = (key ? row*4+h-12 : row*12+h)*32+lane;
    float2 a = __bfloat1622float2(x[(row*20+h)*32+lane]);
    float2 w = __bfloat1622float2((key ? wk : wq)[lane]);
    float r = inv_rms(a);
    P u = __floats2bfloat162_rn(a.x*r*w.x, a.y*r*w.y);
    int c = (row%t)*32+lane;
    (key ? k : q)[z] = rotate<false>(u, cos[c], sin[c]);
    if (key) v[z] = x[(row*20+h+4)*32+lane];
}

// Fixed partial ownership: a warp sums Group consecutive tokens for one head.
__global__ void grad(int rows, int t, const P* x, const P* wq, const P* wk,
                     const __nv_bfloat16* cos, const __nv_bfloat16* sin,
                     const P* dq, const P* dk, const P* dv, P* dx, float2* part) {
    int lane = threadIdx.x%32, id = blockIdx.x*8 + threadIdx.x/32;
    int begin = id/16*Group, h = id%16;
    bool key = h >= 12;
    float2 w = __bfloat1622float2((key ? wk : wq)[lane]);
    float2 dw = {0.f,0.f};
    #pragma unroll 2
    for (int j=0; j<Group; ++j) {
        int row = begin + j;
        if (row >= rows) break;
        int z = (key ? row*4+h-12 : row*12+h)*32+lane;
        int c = (row%t)*32+lane, p = (row*20+h)*32+lane;
        float2 a = __bfloat1622float2(x[p]);
        float2 g = __bfloat1622float2(rotate<true>((key ? dk : dq)[z],cos[c],sin[c]));
        float r = inv_rms(a);
        a.x *= r; a.y *= r;
        dw.x += g.x*a.x; dw.y += g.y*a.y;
        g.x *= w.x; g.y *= w.y;
        float dot = warp_sum(a.x*g.x + a.y*g.y) * (1.f/64);
        dx[p] = __floats2bfloat162_rn((g.x - a.x*dot)*r, (g.y - a.y*dot)*r);
        if (key) dx[p+4*32] = dv[z];
    }
    part[id*32+lane] = dw;
}

__global__ void finish(int groups, const float2* part, P* dwq, P* dwk) {
    __shared__ float2 sm[8][32];
    int lane = threadIdx.x%32, warp = threadIdx.x/32;
    int d = blockIdx.x ? 4 : 12;
    float2 acc = {0.f,0.f};
    for (int i=warp; i<groups*d; i+=8) {
        int h = i%d + (blockIdx.x ? 12 : 0);
        float2 p = part[(i/d*16+h)*32+lane];
        acc.x += p.x; acc.y += p.y;
    }
    sm[warp][lane] = acc;
    __syncthreads();
    if (!warp) {
        #pragma unroll
        for (int j=1;j<8;++j) { acc.x += sm[j][lane].x; acc.y += sm[j][lane].y; }
        (blockIdx.x ? dwk : dwq)[lane] = __floats2bfloat162_rn(acc.x,acc.y);
    }
}
} // namespace

extern "C" __declspec(dllexport) int nik_qkv(int b, int t, const P* x, const P* wq, const P* wk,
        const __nv_bfloat16* cos, const __nv_bfloat16* sin, P* q, P* k, P* v,
        P* dx, P* dwq, P* dwk, float2* part, cudaStream_t stream) {
    if (b<1 || b>3 || t<1 || t>8192 || !x || !wq || !wk || !cos || !sin || !q || !k || !v)
        return int(cudaErrorInvalidValue);
    if (!dx) {
        prepare<<<b*t*2,256,0,stream>>>(b*t,t,x,wq,wk,cos,sin,q,k,v);
    } else {
        if (!dwq || !dwk || !part) return int(cudaErrorInvalidValue);
        int groups = (b*t+Group-1)/Group;
        grad<<<groups*2,256,0,stream>>>(b*t,t,x,wq,wk,cos,sin,q,k,v,dx,part);
        auto e = cudaGetLastError();
        if (e != cudaSuccess) return int(e);
        finish<<<2,256,0,stream>>>(groups,part,dwq,dwk);
    }
    return int(cudaGetLastError());
}
