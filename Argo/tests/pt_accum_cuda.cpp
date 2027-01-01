#include "pt_cpu_ref.hpp"
#include "pt_data.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <iostream>
#include <iomanip>
using namespace argo; using namespace argo::pt; using namespace ptcpu_test;
void device_division(std::vector<float>&,const std::vector<float>&);
namespace {
template<class T> std::vector<T> pull(Span v) {
    std::vector<T> x(v.bytes/sizeof(T));
    require(v.bytes==x.size()*sizeof(T) && cudaMemcpy(x.data(),v.data,v.bytes,cudaMemcpyDeviceToHost)==cudaSuccess,v.name);return x;
}
struct Error {
    double a,r,ma=0,mr=0; size_t n=0;std::string ai,ri;
    void test(double x,double y,const std::string& id) {
        double e=std::abs(x-y),v=e/std::max(std::abs(y),1e-30);++n;
        if(e>ma){ma=e;ai=id;}if(v>mr){mr=v;ri=id;}
        require(e<=a+r*std::abs(y),id+": got "+std::to_string(x)+" expected "+std::to_string(y));
    }
    void show(const char* label) {std::cout<<label<<" count="<<n<<" max_abs="<<ma<<" at="<<ai<<" max_rel="<<mr<<" at="<<ri<<"\n";}
};
struct Observed {std::vector<double> params,grad;Result r;};
Observed execute(const Config& c,const Corpus& source,Error& fp) {
    Decoder model(c,Enabled{}); Update data(c,source,0);auto micros=data.views();
    require(data.mass==8 && data.targets==6,"bad mass");
    double f=0; size_t row=0;
    for(auto b:micros) {
        const auto score=model.score(b);
        for(int j=0;j<c.batch;++j,++row) {
            auto& record=source.rows[row];
            for(int k=0;k<c.seq;++k) {
                const int t=j*c.seq+k; bool valid=k+1<int(record.tokens.size());
                double w=valid?record.weights[k+1]/8.:0;
                require(b.coefficient[t]==w && (!valid || b.labels[t]==record.tokens[k+1]),"misaligned supervision");
                f+=w*score.nll[t];
            }
        }
    }
    auto state=model.state();auto layout=specs(c); auto n=layout.size();Observed out;
    std::vector<std::vector<uint16_t>> base;
    for(auto w:model.weights()) {base.push_back(pull<uint16_t>(w));for(auto x:base.back())out.params.push_back(f32(x));}
    const float lr=.0005f;auto result=model.update(micros,1,lr);out.r=result;
    fp.test(result.loss,f,"weighted_loss"); auto grads=model.gradients();double sq=0; size_t group=0,checked=0,divergent=0;
    for(auto g:grads) for(uint16_t z:pull<uint16_t>(g)){double v=f32(z);sq+=v*v;out.grad.push_back(v);}
    fp.test(result.norm,std::sqrt(sq),"norm");fp.test(result.scale,c.clip/std::sqrt(sq),"clip");
    require(result.scale<1 && out.params.size()==out.grad.size(),"unclipped or missing gradient");
    for(bool matrix:{true,false}) for(size_t j=0;j<n;++j) {
        const auto& s=layout[j]; if(s.matrix!=matrix) continue;
        require(state[j].name==s.name && state[n+2*j].name==s.name+".pem","state order");
        auto w=base[j];std::vector<uint16_t> pem(w.size());std::vector<int8_t> residual(w.size());
        std::vector<double> g;for(auto v:pull<uint16_t>(grads[j])) g.push_back(f32(v));
        Config local=c; if(!matrix) local.decay=0;
        std::vector<float> numerator,denominator;
        for(double z:g) {
            const float delta=(1.f-local.beta)*f32(bf16(float(z)*result.scale));
            numerator.push_back(delta);denominator.push_back(std::max(local.opt_eps,std::abs(delta)));
        }
        auto precise=numerator; device_division(numerator,denominator);
        for(size_t k=0;k<g.size();++k) {
            const float exact=precise[k]/denominator[k];
            require(std::abs(numerator[k]-exact)<=2.f*std::abs(std::nextafter(exact,INFINITY)-exact),"division ULP");
            if(numerator[k]!=exact)++divergent;
        }
        RefPem::step(w,pem,residual,g,0,g.size(),lr,local,result.scale,c.seed+group++,1,&numerator);
        require(w==pull<uint16_t>(state[j]),s.name+" PEM weights");
        require(pem==pull<uint16_t>(state[n+2*j]),s.name+" PEM state");
        require(residual==pull<int8_t>(state[n+2*j+1]),s.name+" PEM residual");checked+=5*w.size();
    }
    std::cout<<"accum="<<c.accum<<" norm="<<result.norm<<" scale="<<result.scale<<" fast_div_differences="<<divergent<<" PEM bytes="<<checked<<"\n";
    return out;
}
double reference(Config c,const Corpus& rows,const std::vector<double>& params) {
    auto b=Update(c,rows,0).batches.front();
    auto loss=RefModel(c,params).nlls(b.input.data(),b.labels.data()); double sum=0;
    for(int i=0;i<c.tokens();++i) sum+=b.coefficient[i]*loss[i];return sum;
}
}
int main() try {
    Config c=small_cfg();c.vocab=64;c.ffn=32;c.seq=12;c.chunk=7;c.batch=4;c.clip=.5;c.validate();
    Corpus data; data.rows={{1,1,0,0,{1,2,8,9,4},{0,0,.25f,.5f,0}},
        {2,1,0,0,{1,7,4},{0,0,0}}, {3,2,0,0,{1,2,7,11,4,15},{0,0,0,2.f,1.f,3.f}},
        {4,1,0,0,{8,3,5},{0,0,1.25f}}};
    std::cout<<std::setprecision(12);Error fp{3e-5,2e-5},ordered{.002,.02},central{.008,.06};
    auto merged=execute(c,data,fp);auto s=c;s.accum=2;s.batch=2;s.validate();auto split=execute(s,data,fp);
    require(merged.params==split.params,"parameter mismatch");fp.test(merged.r.loss,split.r.loss,"loss");
    require(std::abs(split.r.norm/merged.r.norm-1)<.01,"merged preclip norm");
    size_t at=0;auto x=merged.params;
    auto check=[&](size_t j,const std::string& tag,bool peak) {
        double old=x[j]; x[j]=old+1e-5;double a=reference(c,data,x);x[j]=old-1e-5;double d=reference(c,data,x);x[j]=old;
        double expected=(a-d)/2e-5; std::string where=tag+":"+std::to_string(j);
        for(const auto* path:{&merged,&split}) {
            central.test(path->grad[j],expected,where);
            if(peak) require(path->grad[j]*expected>0,where+" gradient sign");
        }
    };
    for(const auto& block:specs(c)) {
        size_t peak=at,row=at;
        for(size_t j=at;j<at+block.count;++j) {
            ordered.test(split.grad[j],merged.grad[j],block.name+":"+std::to_string(j-at));
            if(std::abs(merged.grad[j])>std::abs(merged.grad[peak])) peak=j;
            if(!at) {
                if(std::abs(merged.grad[j])>std::abs(merged.grad[row])) row=j;
                if((j+1)%c.width==0) {check(row,"tied",true);row=j+1;}
            }
        }
        check(peak,block.name,true);check(at,block.name,false);check(at+block.count-1,block.name,false);at+=block.count;
    }
    fp.show("fp32");ordered.show("all_bf16");central.show("backbone_fd");return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n";return 1;}
