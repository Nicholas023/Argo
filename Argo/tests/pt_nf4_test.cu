#include "layers.cuh"
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
void check(cudaError_t e) { if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e)); }
template<class T> struct Buffer {
    T* ptr=nullptr; size_t n;
    explicit Buffer(const std::vector<T>& x):n(x.size()) {
        check(cudaMalloc(&ptr,n*sizeof(T))); check(cudaMemcpy(ptr,x.data(),n*sizeof(T),cudaMemcpyHostToDevice));
    }
    Buffer(const Buffer&)=delete;
    ~Buffer(){cudaFree(ptr);}
};
uint16_t nearest(float f) {
    uint32_t bits; std::memcpy(&bits,&f,sizeof(bits));
    const uint32_t low=bits%65536,hi=bits/65536;
    return uint16_t(hi+(low>32768 || (low==32768 && hi%2)));
}
}
int main() try {
    using namespace argo::layers;
    std::vector<float> book={-1.f,-.696192801f,-.525073051f,-.394917488f,-.284441382f,-.18477343f,-.091050036f,0.f,
        .07958030f,.160930201f,.246112302f,.337915242f,.440709829f,.562617004f,.722956836f,1.f};
    Buffer<float> table(book); size_t checked=0;
    for(int n:{1,2,63,64,65,129,255,257,1048579}) {
        std::vector<uint8_t> ids(n), packed((n+1)/2);
        std::vector<float> scales((n+63)/64);
        for(int k=0;k<int(scales.size());k++) scales[k]=(k%3==1)?0.f:float(17+k%157)/128.f;
        for(int i=0;i<n;++i) {
            ids[i]=scales[i/64]==0?7:uint8_t((i*7+i/13+9)%16);
            if(i%2) packed[i/2]+=uint8_t(16*ids[i]); else packed[i/2]=ids[i];
        }
        Buffer<uint8_t> code(packed); Buffer<float> scale(scales);
        std::vector<uint16_t> output(n+32,0x55aa); Buffer<uint16_t> dst(output);
        auto values=reinterpret_cast<B*>(dst.ptr+16);
        bool caught=false;
        try {unpack_nf4(nullptr,scale.ptr,table.ptr,values,n,nullptr);} catch(const std::invalid_argument&){caught=true;}
        if(!caught) throw std::runtime_error("null codes accepted");
        unpack_nf4(code.ptr,scale.ptr,table.ptr,values,n,nullptr);
        check(cudaMemcpy(output.data(),dst.ptr,output.size()*2,cudaMemcpyDeviceToHost));
        for(int i=-16;i<n+16;++i) {
            const uint16_t expected=i<0 || i>=n ? 0x55aa : nearest(book[ids[i]]*scales[i/64]);
            if(output[i+16]!=expected) throw std::runtime_error("NF4 mismatch size="+std::to_string(n)+" at "+std::to_string(i));
        }
        checked+=n;
    }
    std::cout<<"[OK] nf4 exact BF16 elements="<<checked<<" shapes=9 guards=288 null-rejections=9\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
