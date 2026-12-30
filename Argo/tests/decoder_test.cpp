#include "decoder.hpp"
#include "layers.cuh"
#include "tensor.hpp"
#include <algorithm>
#include <cstring>
#include <cuda_runtime_api.h>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>

namespace fs=std::filesystem;
using Bytes=std::vector<char>;
static void require(bool ok,const char* msg) { if(!ok) throw std::runtime_error(msg); }
static Bytes readback(const std::vector<argo::Span>& spans) {
    Bytes b;
    for(const auto& p:spans) {
        size_t offset=b.size(); b.resize(offset+p.bytes);
        auto e=cudaMemcpy(b.data()+offset,p.data,p.bytes,cudaMemcpyDeviceToHost);
        require(e==cudaSuccess,cudaGetErrorString(e));
    }
    return b;
}
static void write(const fs::path& p,const Bytes& bytes) {
    std::ofstream f(p,std::ios::binary); f.exceptions(std::ios::badbit|std::ios::failbit);
    f.write(bytes.data(),bytes.size()); f.close();
}

// Compare a single split grid to two smaller, unsplit launches, including the padded tail.
static void gate_boundary() {
    using namespace argo::layers;
    constexpr int n=65537, f=8, cut=32768;
    constexpr size_t m=size_t(n)*f;
    auto check=[](cudaError_t e){require(e==cudaSuccess,cudaGetErrorString(e));};
    std::vector<B> host(3*m);
    for(size_t i=0;i<host.size();++i) host[i]=__float2bfloat16(float(int(i%97)-48)/32.f);
    B* p=nullptr;
    check(cudaMalloc(reinterpret_cast<void**>(&p),6*m*sizeof(B)));
    check(cudaMemcpy(p,host.data(),3*m*sizeof(B),cudaMemcpyHostToDevice));
    auto launch=[&](int first,int rows) {
        const int j=first*f;
        gate(p+2*j,p+3*m+j,rows,f,nullptr);
        gate_back(p+2*j,p+2*m+j,p+4*m+2*j,rows,f,nullptr);
    };
    auto output=[&](Bytes& bytes) {
        bytes.resize(3*m*sizeof(B));
        check(cudaMemcpy(bytes.data(),p+3*m,bytes.size(),cudaMemcpyDeviceToHost));
    };
    Bytes reference,actual;
    launch(0,cut); launch(cut,n-cut); output(reference);
    check(cudaMemset(p+3*m,0xff,3*m*sizeof(B)));
    launch(0,n); output(actual);
    check(cudaFree(p));
    require(actual==reference,"gate split grid mismatch");
    std::cout<<"[OK] gate forward/backward: 65537 rows vs two unsplit launches\n";
}

int main(int argc,char** argv) try {
    require(argc==2 || argc==3,"check_decoder config [new-fixture-dir]");
    auto base=argo::load_config(argv[1]);
    std::vector<uint16_t> ids(size_t(base.tokens())*base.accum+1);
    for(size_t i=0;i<ids.size();++i) ids[i]=uint16_t((i%7==0?5:i*73+i*i*13+17)%base.vocab);
    {
        using namespace argo;
        uint32_t base[8]={}; TensorView v(base,sizeof(base),3,0,Shape(2,4,DType::fp32),0);
        require(v.rows(1,1).data()==base+4,"row offset");
        bool over=false; try {v.rows(1,1).rows(1,1);} catch(const std::out_of_range&) {over=true;}
        require(over,"slice escaped view");
        over=false; try {Shape s(~size_t(0),3);} catch(const std::overflow_error&) {over=true;}
        require(over,"shape overflow");
    }
    if(base.accum==2) {
        gate_boundary();
        auto c=base; c.accum=1;
        argo::Decoder joint(base),left(c),right(c);
        auto both=joint.update(ids.data(),1,c.lr);
        auto a=left.update(ids.data(),1,c.lr), b=right.update(ids.data()+c.tokens(),1,c.lr);
        require(std::abs(both.loss-0.5f*(a.loss+b.loss))<1e-5f,"accum loss");
        auto g=readback(joint.gradients()), x=readback(left.gradients()), y=readback(right.gradients());
        auto bf=[](const char* p) {
            uint32_t bits=0; std::memcpy(&bits,p,2); bits<<=16; float f; std::memcpy(&f,&bits,4); return f;
        };
        size_t pos=0; double worst=0;
        for(const auto& block:joint.gradients()) {
            double err=0,mag=0;
            for(size_t j=0;j<block.bytes;j+=2,pos+=2) {
                double m=.5*(bf(&x[pos])+bf(&y[pos])), diff=m-bf(&g[pos]);
                err+=diff*diff; mag+=m*m;
            }
            require(err<=.0004*mag,"accum parameter error exceeds 2 percent");
            if(mag>0) worst=std::max(worst,std::sqrt(err/mag));
        }
        std::cout<<"[OK] two independent gradients vs accumulated, worst relative L2="<<worst<<"\n";
    }
    Bytes before,grad,after; argo::Result ref{};
    for(int mode=0;mode<5;++mode) {
        auto c=base; c.full=mode==3;
        if(mode==1) c.keep=0;
        if(mode==2 || c.full) c.keep=c.layers;
        argo::Decoder decoder(c);
        auto init=readback(decoder.state());
        if(mode==0) before=init; else require(before==init,"initialization not reproducible");
        float eval=decoder.evaluate(ids.data());
        auto r=decoder.update(ids.data(),1,c.lr);
        auto g=readback(decoder.gradients()), s=readback(decoder.state());
        require(c.accum!=1 || r.loss==eval,"evaluation vs training loss");
        require(r.forwards==c.accum*(2*c.layers-c.keep) && r.backwards==c.accum*c.layers,"call count");
        require(std::isfinite(r.loss) && r.norm>0 && r.scale>0 && r.scale<=1 && s!=init,"invalid update");
        if(mode==0) { ref=r; grad=g; after=s; }
        else require(r.loss==ref.loss && r.norm==ref.norm && grad==g && after==s,"replay mismatch");
        if(mode==0 && argc==3) {
            fs::path dir=argv[2]; require(fs::create_directory(dir),"expected fresh fixture directory");
            before.resize(g.size()); write(dir/"weights.bin",before); before=init;
            s.resize(g.size()); write(dir/"after.bin",s); write(dir/"grads.bin",grad);
            auto ptr=reinterpret_cast<const char*>(ids.data());
            write(dir/"ids.bin",Bytes(ptr,ptr+ids.size()*sizeof(uint16_t)));
            std::ofstream stats(dir/"stats.txt"); stats.exceptions(std::ios::badbit|std::ios::failbit);
            stats<<std::setprecision(10)<<r.loss<<" "<<r.norm<<" "<<r.scale<<"\n"; stats.close();
        }
        std::cout<<"mode="<<mode<<" fwd="<<r.forwards<<" bwd="<<r.backwards<<" loss="<<r.loss<<" norm="<<r.norm<<" bytes="<<decoder.bytes()<<"\n";
    }
    std::cout<<"[OK] decoder gradients and state: recompute, selective, full, repeat\n";
    return 0;
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
