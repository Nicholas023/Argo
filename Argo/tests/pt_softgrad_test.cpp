#include "pt_cpu_ref.hpp"
#include <algorithm>
#include <iostream>
#include <iomanip>
#include <stdexcept>
using namespace argo; using namespace argo::pt; using namespace ptcpu_test;
namespace {
struct Table : Teacher {
    std::vector<float> logits;
    Table(int n, float mix) : logits(n) {
        temperature=2.25f;lambda=mix;
        for(int i=0;i<n;++i) logits[i]=float(.6*std::sin(.21*i)-.7*std::cos(i*.8));
    }
    void read(int first,int rows,int vocab,float* dst) const override {
        if((first+rows)*vocab>int(logits.size())) throw std::out_of_range("row");
        std::copy_n(logits.data()+first*vocab,rows*vocab,dst);
    }
};
// Float64 row-wise decoder and dense tied output. Does not call kd_row,
// the production forward, or the production backward. Only used for small logits.
double evaluate(const Config& c, const std::vector<double>& w,Micro b,const Table& soft) {
    RefModel reference(c,w); std::vector<double> h;
    const auto hard=reference.nlls(b.input,b.labels,&h);
    const double T=soft.temperature, mix=soft.lambda;
    double value=0;
    for(int i=0;i<c.tokens();++i) {
        if(!b.coefficient[i]) continue;
        std::vector<double> p(c.vocab),q(c.vocab); double a=0,d=0;
        for(int v=0;v<c.vocab;++v) {
            double z=0;for(int j=0;j<c.width;++j) z+=h[i*c.width+j]*w[v*c.width+j];
            d+=q[v]=std::exp(z/T); a+=p[v]=std::exp(soft.logits[i*c.vocab+v]/T);
        }
        double kl=0; for(int j=0;j<c.vocab;++j) kl+=(p[j]/a)*std::log((p[j]/a)/(q[j]/d));
        value+=b.coefficient[i]*((1-mix)*hard[i]+mix*T*T*kl);
    }
    return value;
}
void test(float mix) {
    Config c=small_cfg();c.seq=5;c.chunk=3;c.validate();
    CpuDecoder model(c,Enabled{0,nullptr,true});Table table(c.tokens()*c.vocab,mix);
    uint16_t in[]={1,3,6,1,0},lab[]={3,6,1,0,0}; float weights[]={0,.25f,.75f,0,0};
    Micro b{in,lab,weights,nullptr,&table};auto params=model.parameters();
    const double loss=evaluate(c,params,b,table); const auto result=model.update({b},1,.002f);
    if(!(std::abs(result.loss-loss)<=3e-5+2e-5*std::abs(loss))) throw std::runtime_error("soft loss");
    auto g=grad_values(model); size_t at=0,n=0,ai=0,ri=0; double ma=0,mr=0;
    for(const auto& sp:specs(c)) {
        size_t peak=at; for(size_t j=at;j<at+sp.count;++j) if(std::abs(g[j])>std::abs(g[peak])) peak=j;
        if(!g[peak]) throw std::runtime_error("inactive "+sp.name);
        auto compare=[&](size_t j) {
            double v=params[j]; params[j]=v+1e-5;double up=evaluate(c,params,b,table);
            params[j]=v-1e-5;double down=evaluate(c,params,b,table);params[j]=v;
            double fd=(up-down)/2e-5,d=std::abs(g[j]-fd),r=d/std::max(std::abs(fd),1e-30);
            if(!(d<=2e-6+2e-4*std::abs(fd))) throw std::runtime_error(sp.name+" at "+std::to_string(j));
            if(d>ma){ma=d;ai=j;} if(r>mr){mr=r;ri=j;} ++n;
        };
        if(!at) for(size_t j=0;j<sp.count;++j)compare(j);
        else {compare(peak); for(size_t j=0;j<11;++j) compare(at+j*(sp.count-1)/10);}
        at+=sp.count;
    }
    std::cout<<std::setprecision(14)<<"lambda="<<mix<<" n="<<n<<" loss_abs="<<std::abs(loss-result.loss)
        <<" max_abs="<<ma<<" at="<<ai<<" max_rel="<<mr<<" at="<<ri<<"\n";
}
}
int main() try {test(.375f); test(1);return 0;} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
