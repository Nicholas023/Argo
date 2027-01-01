#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>
namespace {
__global__ void pairwise(float* a,const float* b,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<n) a[i]=__fdividef(a[i],b[i]);
}
void ok(cudaError_t rc){if(rc!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(rc));}
struct Temp {
    float* p=nullptr; explicit Temp(size_t bytes){ok(cudaMalloc(&p,bytes));}
    ~Temp(){cudaFree(p);}
};
}
// Mirror only the target arithmetic primitive; no training or optimizer code.
void device_division(std::vector<float>& a,const std::vector<float>& b) {
    if(a.empty() || a.size()!=b.size()) throw std::runtime_error("division shape");
    const size_t bytes=a.size()*sizeof(float);Temp l(bytes),r(bytes);
    ok(cudaMemcpy(l.p,a.data(),bytes,cudaMemcpyHostToDevice));
    ok(cudaMemcpy(r.p,b.data(),bytes,cudaMemcpyHostToDevice));
    pairwise<<<unsigned((a.size()+255)/256),256>>>(l.p,r.p,int(a.size()));ok(cudaGetLastError());
    ok(cudaMemcpy(a.data(),l.p,bytes,cudaMemcpyDeviceToHost));
}
