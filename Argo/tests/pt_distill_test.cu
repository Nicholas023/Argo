#include "rotary.cuh"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <vector>
using argo::rotary::B;
void ck(cudaError_t result) {if(result!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));}
template<class T> struct Array {
    T* p=nullptr;
    explicit Array(const std::vector<T>& data) {
        ck(cudaMalloc(&p,data.size()*sizeof(T)));
        ck(cudaMemcpy(p,data.data(),data.size()*sizeof(T),cudaMemcpyHostToDevice));
    }
    ~Array(){cudaFree(p);}
    void read(std::vector<T>& data) const {ck(cudaMemcpy(data.data(),p,data.size()*sizeof(T),cudaMemcpyDeviceToHost));}
};
struct Error {
    double atol,rtol,absolute=0,relative=0; size_t ai=0,ri=0,count=0;
    void add(double got,double ref) {
        double err=std::abs(got-ref),rel=err/std::max(std::abs(ref),1e-30);
        if(err>absolute){absolute=err;ai=count;} if(rel>relative){relative=rel;ri=count;}
        if(!std::isfinite(err)||err>atol+rtol*std::abs(ref)) {
            std::cerr<<"failure at "<<count<<" got="<<got<<" ref="<<ref<<" diff="<<err<<"\n";
            throw std::runtime_error("distill mismatch");
        }
        ++count;
    }
    void print(const char* name) const {std::cout<<name<<" n="<<count<<" max_abs="<<absolute<<" at="<<ai<<" max_rel="<<relative<<" at="<<ri<<"\n";}
};
int main() try {
    std::cout<<std::setprecision(14); Error loss{3e-5,2e-5},grad{2e-6,6e-3};
    constexpr int rows=5;
    for(int v:{8,512,1032,36864,36872,65536}) for(float temp:{.25f,1.f,2.5f,8.f,100.f}) for(float mix:{0.f,.375f,1.f}) {
        std::vector<B> s(rows*v); std::vector<float> t(rows*v),weight{1,.125f,0,.333f,.035f},l(rows);
        std::vector<uint16_t> y{0,1,uint16_t(v/2),uint16_t(v-1),uint16_t(v-2)};
        for(int i=0;i<rows*v;++i) {
            s[i]=__float2bfloat16(float(2*std::sin(i*.0667)+.375*std::cos(.18*i)));
            t[i]=i<v?__bfloat162float(s[i]):float(2.25*std::cos(.31*i));
        }
        Array<B> logits(s); Array<float> teacher(t),w(weight),result(l); Array<uint16_t> labels(y);
        argo::rotary::distill(logits.p,teacher.p,labels.p,w.p,result.p,rows,v,temp,mix,nullptr);
        auto g=s; logits.read(g); result.read(l);
        for(int i=0;i<rows;++i) {
            double h=0,p=0,q=0;
            for(int j=i*v;j<(i+1)*v;++j) {
                double x=__bfloat162float(s[j]); h+=std::exp(x);p+=std::exp(double(t[j])/temp);q+=std::exp(x/temp);
            }
            double kl=0;
            for(int j=0;j<v;++j) {
                int k=i*v+j; double z=__bfloat162float(s[k]),p0=std::exp(double(t[k])/temp)/p,q0=std::exp(z/temp)/q;
                kl+=p0*std::log(p0/q0);
                grad.add(__bfloat162float(g[k]),weight[i]*((1.-mix)*(std::exp(z)/h-(j==y[i]))+double(mix)*temp*(q0-p0)));
            }
            loss.add(l[i],(1.-mix)*(std::log(h)-__bfloat162float(s[i*v+y[i]]))+double(mix)*temp*temp*kl);
        }
    }
    loss.print("distill.loss");grad.print("distill.grad"); return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
