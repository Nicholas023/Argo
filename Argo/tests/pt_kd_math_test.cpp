#include "pt_kd_math.hpp"
#include <algorithm>
#include <array>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>

namespace {
using Row=std::array<double,5>; using Teacher=std::array<float,5>;
constexpr int label=2;
// Independent probability-space evaluation. Inputs are bounded to keep all
// probability ratios representable even for the lowest temperature in this test.
Row prob(Row z,double t) {
    double sum=0; for(auto& v:z) {v=std::exp(v/t); sum+=v;}
    for(auto& v:z) v/=sum; return z;
}
double ref(Row z,Teacher y,double t,double w) {
    Row raw{}; std::copy(y.begin(),y.end(),raw.begin());
    Row p=prob(raw,t), q=prob(z,t); double kl=0;
    for(int i=0;i<5;++i) kl+=p[i]*std::log(p[i]/q[i]);
    return -(1-w)*std::log(prob(z,1)[label])+w*t*t*kl;
}
struct Error {
    double a=0,r=0; int n=0,i=0,j=0;
    void check(double got,double want,double atol=1e-10,double rtol=1e-9) {
        double diff=std::abs(got-want),rel=diff/std::max(std::abs(want),1e-30);
        if(!std::isfinite(diff) || diff>atol+rtol*std::abs(want))
            throw std::runtime_error("KD discrepancy at "+std::to_string(n));
        if(diff>a) {a=diff;i=n;} if(rel>r) {r=rel;j=n;} ++n;
    }
    void report(const char* kind) const {std::cout<<kind<<" n="<<n<<" max_abs="<<a<<" at="<<i<<" max_rel="<<r<<" at="<<j<<"\n";}
};
}
int main() try {
    using argo::pt::kd_row; Error f,g;
    const Teacher teacher{-.375f,.25f,1.f,1.5f,-.125f};
    const Row z{.25,-1.125,.5,-.25,.75};
    for(double t:{.01,.5,1.,2.75,8.,100.}) for(double w:{0.,.14,.625,1.}) {
        Row grad{}; auto y=ref(z,teacher,t,w);
        f.check(kd_row(z.data(),teacher.data(),5,label,t,w,grad.data()),y);
        f.check(kd_row(z.data(),teacher.data(),5,label,t,w,nullptr),y);
        Row offset=z; for(auto& v:offset) v+=8192;
        f.check(kd_row(offset.data(),teacher.data(),5,label,t,w,nullptr),y);
        for(int k=0;k<5;++k) {
            Row plus=z,minus=z; plus[k]+=1e-5; minus[k]-=1e-5;
            const double fd=(ref(plus,teacher,t,w)-ref(minus,teacher,t,w))/2e-5;
            g.check(grad[k],fd,2e-6,2e-4);
        }
    }
    for(double t:{0.,-1.,101.,std::numeric_limits<double>::quiet_NaN()}) {
        try {kd_row(z.data(),teacher.data(),5,label,t,.25,nullptr);} catch(const std::invalid_argument&) {continue;}
        throw std::runtime_error("unsafe temperature");
    }
    std::cout<<std::setprecision(16); f.report("kd_value"); g.report("kd_fd"); return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
