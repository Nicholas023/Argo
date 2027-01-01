#include "pt_policy.hpp"
#include "pt_preference.hpp"
#include <iostream>
#include <iomanip>
#include <stdexcept>
#include <limits>
using namespace argo::pt;
namespace {
size_t count=0,ai=0,ri=0; double ma=0,mr=0;
void near(double x,double y) {
    double err=std::abs(x-y),rel=err/std::max(std::abs(y),1e-30);
    require(std::isfinite(err) && err<=1e-10+1e-9*std::abs(y),"fixed mismatch: "+std::to_string(count));
    if(err>ma){ma=err;ai=count;} if(rel>mr){mr=rel;ri=count;} ++count;
}
template<class F> void rejects(F fn) {try {fn();} catch(const std::invalid_argument&){return;} throw std::runtime_error("missing rejection");}
Rollout example(int group=1,int k=0) {
    Row row{uint32_t(group),11,uint32_t(group),0,{1},{0}};
    Rollout r(row,0,k,27,"policy"); r.stop="length"; r.actions.resize(2); r.reward=3;
    r.values={1,2,4}; return r;
}
void advantages() {
    PolicyOptions opt; opt.discount=.5; opt.lambda=.75; opt.group=2;
    auto a=example(); gae(a,opt); // last: 3 + .5*4 - 2 = 3; first: 0 + .375*3
    near(a.adv[1],3);near(a.adv[0],1.125);near(a.returns[1],5);near(a.returns[0],2.125);
    a.stop="eos"; gae(a,opt); near(a.adv[1],1); near(a.returns[0],1.375);near(a.values[2],0);
    std::vector<Rollout> b{example(),example(1,1),example(2),example(2,1)};
    b[0].reward=1;b[1].actions.resize(1); auto stats=relative(b,opt);
    near(stats.variance,.5); near(stats.flat,.5); near(b[0].adv[0],-1/1.000001); near(b[1].adv[0],1/1.000001);
    near(b[2].adv[0],0);near(b[3].adv[1],0);near(surrogate(-2,-2,-1,b[3].adv[1],opt).derivative,0);
    b[2].reward=17;std::swap(b[0],b[1]);relative(b,opt);near(b[1].adv[1],-1/1.000001);
    b[3].row.group=1; rejects([&]{relative(b,opt);}); b.pop_back(); rejects([&]{relative(b,opt);});
    opt.clip=.2;
    for(double r:{.5,1.,1.6}) for(double signal:{2.,-2.}) {
        auto v=surrogate(std::log(.25*r),std::log(.25),std::log(.25),signal,opt);
        near(v.ratio,r);near(v.policy,-std::min(r*signal,std::clamp(r,.8,1.2)*signal));
        const bool cut=(signal>0 && r>1.2)||(signal<0 && r<.8);near(v.derivative,cut?0:-signal*r);
        require(cut==v.clipped,"wrong sign clip");
    }
    opt.kl=.3; auto same=surrogate(-3,-2,-3,0,opt); near(same.divergence,0); near(same.derivative,0);
    auto other=surrogate(-2,-2,-1,0,opt);near(other.divergence,std::exp(1.)-2);near(other.derivative,-.3);
    rejects([&]{surrogate(-1,-2,-1,std::numeric_limits<double>::quiet_NaN(),opt);});
    auto a1=bradley_terry(2,3),a2=bradley_terry(1002,1003),a3=bradley_terry(3,2);
    near(a1.loss,a2.loss);near(a1.plus,a2.plus);near(a1.loss-a3.loss,1);near(bradley_terry(-500,500).loss,1000);
}
void sampling() {
    Sampling s; const double z[]={0,std::log(2.),std::log(4.),std::log(4.)};
    s.greedy=true;auto a=draw(s,z,4,0,0);require(a.id==2,"greedy tie");near(a.behavior,0);near(a.logp,std::log(4./11));
    s.greedy=false; s.k=3; s.temperature=.5; s.top_p=.7; bool seen[4]{};
    for(int i=0;i<100;++i) {auto x=draw(s,z,4,0,i);require(x.id>=2 && x.support==2,"nucleus support");seen[x.id]=true;near(x.behavior,-std::log(2.));}
    require(seen[2] && seen[3],"tie support missing");
    s.top_p=.1;require(draw(s,z,4,1,0).id==2,"stable top-p tie");
    RoundLease lease(2,"v2",2);
    rejects([&]{lease.claim(1,"v2",0);});rejects([&]{lease.claim(2,"v1",0);});rejects([&]{lease.claim(2,"v2",1);});
    lease.claim(2,"v2",0);rejects([&]{lease.claim(2,"v2",0);});lease.claim(2,"v2",1);
    rejects([&]{lease.claim(2,"v2",2);});require(lease.complete(),"lease completion");
    Row row{1,11,1,0,{1},{0}}; s=Sampling{}; s.limit=1; Rollout r(row,0,0,1,"v1");
    auto t=draw(s,z,4,r.stream,0);r.actions.push_back(t);r.row.tokens.push_back(t.id);r.row.weights.push_back(1);r.stop=t.id==s.eos?"eos":"length";
    auto test=[&]{r.validate(s,row,0,0,1,"v1",5);}; test();
    r.row.weights[0]=1;rejects(test);r.row.weights[0]=0;r.actions[0].rng++;rejects(test);
    r.actions[0].rng--;r.actions[0].behavior+=.01;rejects(test);
}
}
int main() try {
    advantages();sampling(); std::cout<<std::setprecision(12)<<"fixed n="<<count<<" max_abs="<<ma<<" at="<<ai<<" max_rel="<<mr<<" at="<<ri<<"\n";return 0;
} catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
