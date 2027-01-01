#include "pt_cpu_ref.hpp"
#include "pt_pairs.hpp"
#include <iomanip>
#include <iostream>

using namespace argo; using namespace argo::pt; using namespace ptcpu_test;
// The independent row-wise decoder does not call PairReplay, loss kernels or
// training forward. Differentiate its scalar objective at unrounded parameters.
static double oracle(const Config& c,const std::vector<double>& w,const Batch& b,const std::string& method) {
    RefModel ref(c,w); std::vector<double> h;
    auto nll=ref.nlls(b.input.data(),b.labels.data(),&h);
    const double a=-nll[1]-nll[2], d=-nll[c.seq+1];
    if(method=="rm") {
        double gap=0;
        for(int j=0;j<c.width;++j) gap+=(h[3*c.width+j]-h[(c.seq+2)*c.width+j])*w[w.size()-c.width+j];
        return std::log1p(std::exp(-gap));
    }
    if(method=="dpo") return std::log1p(std::exp(.7*(d-a-1.5)));
    if(method=="simpo") return std::log1p(std::exp(.35+1.3*(d-a*.5)));
    auto odds=[](double u){return std::exp(u)/(1-std::exp(u));};
    return -a*.5+.8*std::log1p(odds(d)/odds(a*.5));
}
static void check(const std::string& spec) {
    PairEngine engine(spec,spec.substr(0,3)=="dpo"); const auto& method=engine.spec.method;
    auto c=small_cfg(); c.seq=5;c.batch=2;c.accum=2;c.chunk=3; c.validate();
    CpuDecoder m(c,Enabled{engine.spec.rm()?1:0});
    Row a{1,4,5,1,{1,2,3,4},{0,0,1,1}},d{2,5,5,0,{1,2,6},{0,0,1}};
    Group g{5,{&d,&a},{5,4},3}; Batch b(c,{&a,&d}); Progress step;
    if(method=="dpo") engine.refs[&g]={-3.,-1.5};
    auto w=m.parameters(); auto out=engine.run(m,c,g,step,true,std::cout);
    auto grad=grad_values(m); require(grad.size()==w.size(),"gradient shape");
    auto f=oracle(c,w,b,method);
    require(std::abs(f-out[0])<=3e-5+2e-5*std::abs(f),"pair loss");
    int n=0; size_t ai=0,ri=0,at=0; double ma=0,mr=0;
    for(const auto& span:m.weights()) {
        const size_t end=at+span.bytes/2;
        auto test=[&](size_t j) {
            const double orig=w[j]; const double h=1e-5;
            w[j]=orig+h; const double up=oracle(c,w,b,method);
            w[j]=orig-h; const double down=oracle(c,w,b,method); w[j]=orig;
            double fd=(up-down)/(2*h), diff=std::abs(fd-grad[j]), rel=diff/std::max(std::abs(fd),1e-30);
            if(diff>ma){ma=diff;ai=j;} if(rel>mr){mr=rel;ri=j;} ++n;
            require(std::isfinite(diff) && diff<=2e-6+2e-4*std::abs(fd),method+" "+span.name+" at "+std::to_string(j));
        };
        size_t peak=at; for(size_t j=at+1;j<end;++j) if(std::abs(grad[j])>std::abs(grad[peak])) peak=j;
        require(grad[peak]!=0,"missing gradient: "+span.name); test(peak);
        for(size_t j=0;j<11;++j) test(at+(end-at-1)*j/10);
        at=end;
    }
    std::cout<<method<<" n="<<n<<" loss_abs="<<std::abs(f-out[0])<<" max_abs="<<ma<<" at="<<ai<<" max_rel="<<mr<<" at="<<ri<<"\n";
}
int main() try {
    std::cout<<std::setprecision(15);
    for(auto method:{"dpo:.7","orpo:.8","simpo:1.3:.35","rm"}) check(method);
    return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
