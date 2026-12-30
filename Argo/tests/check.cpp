#include "trainer.hpp"
#include "model.hpp"
#include "attention.cuh"
#include "optim.cuh"
#include "ops.cuh"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>

namespace {
using namespace wish;
namespace fs=std::filesystem;
void require(bool ok,const std::string& msg) { if(!ok) throw std::runtime_error(msg); }

void test_model() {
    Settings cfg; cfg.shape={32,64,2,2}; Model m(cfg); m.initialize();
    const Shape s=cfg.shape; const int n=s.parameters();
    std::vector<Byte> x(s.T+1);
    for(int i=0;i<=s.T;i++) x[i]=Byte((i*i+3*i)%21+97);
    auto future=x; std::fill(future.begin()+12,future.end(),0);
    require(m.predict(x.data(),11)==m.predict(future.data(),11),"future information leaked");
    auto initial=m.sequence(x.data(),true);
    std::vector<B> w(n),g(n),v(n);
    check(cudaMemcpy(w.data(),m.w.data(),m.w.bytes(),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(g.data(),m.g.data(),m.g.bytes(),cudaMemcpyDeviceToHost));
    // Central directional differences. Use the *actual* rounded BF16 perturbation,
    // and separate embedding, attention, MLP, second block, and output head.
    const int a=(256+s.T)*s.C, f=s.C*s.C;
    const int bounds[]={0,a,a+3*f,a+4*f,a+8*f,a+12*f,a+24*f,n};
    for(int k=0;k<7;k++) {
        const int lo=bounds[k], hi=bounds[k+1]; double ss=0;
        for(int i=lo;i<hi;i++) { double z=__bfloat162float(g[i]); ss+=z*z; }
        require(ss>0 && std::isfinite(ss),"missing gradient in group "+std::to_string(k));
        double projected=0, measured=0;
        for(float sign:{-1.f,1.f}) {
            for(int i=lo;i<hi;i++) {
                const float grad=__bfloat162float(g[i]);
                v[i]=__float2bfloat16(__bfloat162float(w[i])+sign*.025f*grad/float(std::sqrt(ss)));
                projected+=sign*double(__bfloat162float(v[i]))*grad;
            }
            check(cudaMemcpy(m.w.data()+lo,v.data()+lo,(hi-lo)*sizeof(B),cudaMemcpyHostToDevice));
            measured+=sign*m.sequence(x.data(),false);
        }
        check(cudaMemcpy(m.w.data()+lo,w.data()+lo,(hi-lo)*sizeof(B),cudaMemcpyHostToDevice));
        std::cout<<"gradient group "<<k<<": finite difference="<<measured<<" backward="<<projected<<"\n";
        require(std::abs(measured-projected)<.12*std::abs(projected)+.0003,"model gradient mismatch");
    }
    m.clear_grad();
    for(int i=1;i<=40;i++) { m.accumulate(x.data()); m.update(i); }
    const float after=m.sequence(x.data(),false);
    std::cout<<"overfit: "<<initial<<" -> "<<after<<"\n";
    require(after<initial*.45f,"model failed to learn");
}

std::string bytes(const fs::path& p) {
    std::ifstream in(p,std::ios::binary); require(bool(in),"cannot open test result");
    return std::string(std::istreambuf_iterator<char>(in),std::istreambuf_iterator<char>());
}
void expect_error(std::vector<std::string> args,const std::string& expected) {
    try { run(args); } catch(const std::exception& e) {
        require(std::string(e.what()).find(expected)!=std::string::npos,e.what()); return;
    }
    throw std::runtime_error("expected rejection: "+expected);
}
void test_resume() {
    auto dir=fs::path("wish-check-"+std::to_string(std::random_device{}()));
    require(fs::create_directory(dir),"cannot create unique test directory");
    const auto data=(dir/"data.txt").u8string();
    { std::ofstream text(data); for(int i=0;i<50;i++) text<<"we learn a little every day.\n"; }
    for(std::string name:{"pem","adamw"}) {
        auto a=(dir/(name+"-full")).u8string(), b=(dir/(name+"-part")).u8string(), c=(dir/(name+"-end")).u8string();
        auto start=[&](std::string n,std::string save) {
            run({"train","--data",data,"--optim",name,"--steps",n,"--save",save,"--accum","2","--seed","31"});
        };
        start("7",a); start("3",b);
        run({"train","--data",data,"--resume",b,"--steps","4","--save",c});
        require(bytes(a)==bytes(c),name+" resume not byte-identical");
        expect_error({"train","--data",data,"--save",a},"already exists");
        { std::fstream f(c,std::ios::in|std::ios::out|std::ios::binary);
          f.seekg(80); char x=char(f.get()^1); f.seekp(80); f.put(x); }
        expect_error({"generate","--load",c},"checksum");
        fs::remove(a); fs::remove(c);
        if(name=="adamw") {
            { std::fstream edit(data,std::ios::binary|std::ios::in|std::ios::out); edit.put('!'); }
            expect_error({"train","--data",data,"--resume",b},"Corpus changed");
        }
        fs::remove(b);
    }
    fs::remove(data); fs::remove(dir);
}
} // namespace

int main() {
    try {
        wish::test_optim(); std::cout<<"[OK] PEM-16 & AdamW\n";
        wish::test_ops(); std::cout<<"[OK] operators\n";
        wish::test_attention(); std::cout<<"[OK] attention\n";
        test_model(); std::cout<<"[OK] causal model, derivatives & learning\n";
        test_resume(); std::cout<<"[OK] resume, checksum & corpus checks\n";
        wish::check(cudaDeviceSynchronize());
    } catch(const std::exception& e) {
        std::cerr<<"[FAIL] "<<e.what()<<"\n"; return 1;
    }
    return 0;
}
