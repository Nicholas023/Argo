#include "reduce.cuh"
#include <stdexcept>

namespace argo::math {
namespace {
constexpr int lanes=256, stride=lanes*4;
__global__ void cast(const float* src,B* dst,int n,bool accumulate) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) dst[i]=__float2bfloat16(src[i]+(accumulate?__bfloat162float(dst[i]):0.f));
}
__device__ float block_sum(float v) {
    __shared__ float warp[lanes/32];
    for(int i=16;i;i>>=1) v+=__shfl_down_sync(~0u,v,i);
    if(!(threadIdx.x%32)) warp[threadIdx.x/32]=v;
    __syncthreads();
    v=threadIdx.x<lanes/32 ? warp[threadIdx.x] : 0.f;
    for(int i=16;i;i>>=1) v+=__shfl_down_sync(~0u,v,i);
    return v;
}
__global__ void norm_part(const B* g,int n,float* dst) {
    float v=0.f;
    #pragma unroll
    for(int j=0;j<stride;j+=lanes) {
        unsigned i=blockIdx.x*stride+threadIdx.x+j;
        if(i<unsigned(n)){ float t=__bfloat162float(g[i]); v+=t*t; }
    }
    v=block_sum(v); if(!threadIdx.x) dst[blockIdx.x]=v;
}
__global__ void finalize(const float* src,int n,float* dst) {
    float v=0.f; for(int i=threadIdx.x;i<n;i+=lanes) v+=src[i];
    v=block_sum(v); if(!threadIdx.x) *dst=v;
}
void check() { auto e=cudaGetLastError(); if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
}
size_t partials(size_t n) {return (n+stride-1)/stride;}
void combine(const float* src,B* dst,int n,bool accumulate,cudaStream_t s){
    cast<<<(unsigned(n)+lanes-1)/lanes,lanes,0,s>>>(src,dst,n,accumulate); check();
}
void square_sum(const B* g,int n,float* dst,cudaStream_t s){
    norm_part<<<unsigned(partials(n)),lanes,0,s>>>(g,n,dst); check();
}
void sum(const float* x,int n,float* out,cudaStream_t s){
    finalize<<<1,lanes,0,s>>>(x,n,out); check();
}
} // namespace argo::math
