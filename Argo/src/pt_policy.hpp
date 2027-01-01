#pragma once
#include "pt_sampling.hpp"
#include <array>

namespace argo::pt {
// All probabilities refer to a sampled action at one fixed prefix. The
// behavior distribution and reference are frozen throughout the replay.
struct PolicyOptions {
    bool ppo=false; int group=1,epochs=2;
    double clip=.15,kl=0,entropy=0,discount=.99,lambda=.95,value=.5,epsilon=1e-6;
    void validate() const {
        require(group>=(ppo?1:2) && group<=256 && epochs>=1 && epochs<=32 &&
            clip>0 && clip<1 && kl>=0 && kl<=100 && entropy>=0 && entropy<=100 &&
            discount>=0 && discount<=1 && lambda>=0 && lambda<=1 && value>0 && value<=100 &&
            epsilon>=1e-12 && epsilon<=1,"invalid online objective");
    }
};
struct Surrogate {
    double ratio,policy,divergence,entropy,derivative; bool clipped;
    double total(const PolicyOptions& opt) const {return policy+opt.kl*divergence-opt.entropy*entropy;}
};
inline Surrogate surrogate(double current,double old,double reference,double advantage,const PolicyOptions& opt) {
    require(std::isfinite(current) && current<=0 && std::isfinite(old) && old<=0 &&
        std::isfinite(reference) && reference<=0 && std::isfinite(advantage),"nonfinite online action");
    const double ratio=std::exp(current-old);
    require(ratio>0 && std::isfinite(ratio),"invalid policy ratio");
    const bool clipped=(advantage>0 && ratio>1+opt.clip) || (advantage<0 && ratio<1-opt.clip);
    const double policy=-advantage*(clipped?std::clamp(ratio,1-opt.clip,1+opt.clip):ratio);
    // Importance-weighted sampled entropy and forward KL at old-policy states.
    // K3 = rho * (exp(ref-logp)-1+logp-ref), d/dlogp = rho*(logp-ref).
    const double delta=opt.kl?current-reference:0;
    const double divergence=ratio*(std::expm1(-delta)+delta);
    const double entropy=-ratio*current;
    const double grad=ratio*((clipped?0.:-advantage)+opt.kl*delta+opt.entropy*(1+current));
    require(std::isfinite(policy) && std::isfinite(divergence) && std::isfinite(entropy) &&
        std::isfinite(grad),"nonfinite surrogate");
    return {ratio,policy,divergence,entropy,grad,clipped};
}
inline void gae(Rollout& r,const PolicyOptions& opt) {
    const auto n=r.actions.size(); require(n && r.values.size()==n+1,"old value length");
    r.adv.resize(n); r.returns.resize(n); double next=0;
    if(r.stop=="eos") r.values[n]=0; // time limits bootstrap, EOS never does
    for(size_t i=n;i--;) {
        const double reward=i+1==n?r.reward:0.;
        const double delta=reward+opt.discount*r.values[i+1]-r.values[i];
        next=delta+opt.discount*opt.lambda*next;
        r.adv[i]=next; r.returns[i]=r.values[i]+next;
        require(std::isfinite(r.returns[i]) && std::isfinite(next),"nonfinite GAE");
    }
}
struct GroupStats {double variance=0,flat=0;};
inline GroupStats relative(std::vector<Rollout>& batch,const PolicyOptions& opt) {
    const size_t g=opt.group;
    require(g>=2 && !batch.empty() && batch.size()%g==0,"missing group members");
    GroupStats stats; std::set<uint32_t> groups;
    for(size_t base=0;base<batch.size();base+=g) {
        const auto& r=batch[base]; require(groups.insert(r.row.group).second,"duplicate group");
        double sum=0,var=0; std::vector<const Rollout*> by_id(g);
        for(size_t j=base;j<base+g;++j) {
            const auto& row=batch[j];
            require(row.row.group==r.row.group && row.row.id==r.row.id && row.prompt==r.prompt &&
                row.row.tokens.size()>=row.prompt && r.row.tokens.size()>=r.prompt &&
                std::equal(r.row.tokens.begin(),r.row.tokens.begin()+r.prompt,row.row.tokens.begin()) &&
                row.replica<g && !by_id[row.replica] && !row.actions.empty() && std::isfinite(row.reward),
                "invalid group identity, member or reward");
            by_id[row.replica]=&row;
        }
        for(const auto* m:by_id) sum+=m->reward;
        double mean=sum/g;
        if(std::all_of(by_id.begin(),by_id.end(),[&](auto m){return m->reward==r.reward;})) mean=r.reward;
        for(const auto* m:by_id) {const auto d=m->reward-mean; var+=d*d;}
        var/=g; require(std::isfinite(var),"nonfinite group variance");
        stats.variance+=var; stats.flat+=var==0;
        for(size_t j=base;j<base+g;++j) {
            auto& m=batch[j]; m.adv.assign(m.actions.size(),(m.reward-mean)/(std::sqrt(var)+opt.epsilon));
        }
    }
    const auto count=batch.size()/g; return {stats.variance/count,stats.flat/count};
}
// Track exactly which version may consume a batch. No import/reuse path.
class RoundLease {
    uint64_t version; int next=0,epochs; std::string policy;
public:
    RoundLease(uint64_t round,const std::string& hash,int count):version(round),epochs(count),policy(hash) {}
    void claim(uint64_t round,const std::string& hash,int epoch) {
        require(round==version && policy==hash && epoch==next && next<epochs,"stale or reused trajectory");
        ++next;
    }
    bool complete() const {return next==epochs;}
};
} // namespace argo::pt
