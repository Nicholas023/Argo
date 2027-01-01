#pragma once
#include "pt_data.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <numeric>
#include <ostream>
#include <set>

namespace argo::pt {
// Explicit counter RNG. A stream belongs to a logical rollout, never a batch
// lane. The next round counter suffices for a round-boundary restart.
inline uint64_t random_word(uint64_t x) {
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL; return x^(x>>31);
}
inline uint64_t random_stream(uint64_t seed,uint64_t round,uint32_t group,uint32_t replica) {
    return random_word(random_word(seed+round)^((uint64_t(group)<<32)|replica));
}
struct Sampling {
    bool greedy=false; int limit=4,eos=2,k=0; double temperature=1,top_p=1;
    void validate(int vocab) const {
        require(limit>=1 && limit<=8192 && eos>=0 && eos<vocab && k>=0 && k<=vocab &&
            temperature>=.01 && temperature<=100 && top_p>0 && top_p<=1,"bad sampling parameters");
        require(!greedy || (temperature==1 && !k && top_p==1),"greedy cannot use temperature or filters");
    }
    bool on_policy() const {return !greedy && !k && temperature==1 && top_p==1;}
};
struct Action {
    uint16_t id; double logp,behavior; uint64_t rng; int support;
};
inline double token_logp(const double* z,int n,int id) {
    require(z && id>=0 && id<n,"bad action id");
    double peak=*std::max_element(z,z+n),sum=0;
    for(int i=0;i<n;++i) sum+=std::exp(z[i]-peak);
    const double value=z[id]-peak-std::log(sum);
    require(std::isfinite(value) && value<=0,"invalid raw logp"); return value;
}
inline Action draw(const Sampling& s,const double* z,int n,uint64_t stream,size_t t) {
    s.validate(n); require(z && n<=65536,"invalid logits");
    for(int j=0;j<n;++j) require(std::isfinite(z[j]),"nonfinite logits");
    const uint64_t rng=stream+0x9e3779b97f4a7c15ULL*(t+1);
    const int best=int(std::max_element(z,z+n)-z);
    if(s.greedy) return {uint16_t(best),token_logp(z,n,best),0.,rng,1};
    std::vector<int> order(n); std::iota(order.begin(),order.end(),0);
    if(s.k || s.top_p!=1) std::sort(order.begin(),order.end(),[&](int a,int b){
        return z[a]==z[b]?a<b:z[a]>z[b];
    });
    int m=s.k?s.k:n; std::vector<double> cdf(m); double sum=0;
    for(int i=0;i<m;++i) cdf[i]=sum+=std::exp((z[order[i]]-z[best])/s.temperature);
    if(s.top_p<1) {
        m=int(std::lower_bound(cdf.begin(),cdf.end(),s.top_p*sum)-cdf.begin())+1;
        sum=cdf[m-1];
    }
    const double u=double(random_word(rng)>>11)*0x1p-53;
    const double point=std::min(std::nextafter(sum,0.),u*sum);
    int idx=int(std::upper_bound(cdf.begin(),cdf.begin()+m,point)-cdf.begin());
    require(idx<m,"empty sampling support");
    int id=order[idx]; double raw=token_logp(z,n,id);
    const double behavior=(z[id]-z[best])/s.temperature-std::log(sum);
    require(std::isfinite(behavior),"invalid behavior logp");
    return {uint16_t(id),raw,behavior,rng,m};
}

struct Rollout {
    uint64_t round,stream; uint32_t replica; size_t prompt; Row row;
    std::string policy,stop; std::vector<Action> actions;
    std::vector<double> values,returns,adv,ref; double reward=0;
    Rollout(const Row& r,uint64_t version,uint32_t member,uint64_t seed,const std::string& hash):
        round(version),stream(random_stream(seed,version,r.group,member)),replica(member),prompt(r.tokens.size()),row(r),policy(hash) {}
    void validate(const Sampling& s,const Row& r,uint64_t version,uint32_t member,uint64_t seed,
                  const std::string& hash,int seq) const {
        require(version==round && hash==policy && !policy.empty() && member==replica &&
            stream==random_stream(seed,version,r.group,member),"stale rollout");
        require(row.group==r.group && row.id==r.id && prompt==r.tokens.size() && !actions.empty() &&
            row.tokens.size()==prompt+actions.size() && row.tokens.size()<=size_t(seq) &&
            row.tokens.size()==row.weights.size() && std::equal(r.tokens.begin(),r.tokens.end(),row.tokens.begin()),
            "rollout identity, group or length mismatch");
        for(size_t i=0;i<prompt;++i) require(!row.weights[i],"supervised prompt");
        for(size_t i=0;i<actions.size();++i) {
            const auto& a=actions[i];
            require(row.tokens[prompt+i]==a.id && row.weights[prompt+i]==1 &&
                a.rng==stream+0x9e3779b97f4a7c15ULL*(i+1) && std::isfinite(a.behavior) &&
                std::isfinite(a.logp) && (!s.on_policy() || a.logp==a.behavior) &&
                (a.id!=s.eos || i+1==actions.size()),"rollout action mismatch");
        }
        const std::string expected=actions.back().id==s.eos?"eos":row.tokens.size()==size_t(seq)?"context":
            actions.size()==size_t(s.limit)?"length":"unfinished";
        require(actions.size()<=size_t(s.limit) && expected!="unfinished" && expected==stop,"invalid termination");
    }
};
// Read one required next-position row per live lane from the chunk callback.
struct NextToken final : LogitSink {
    const Config& c; const Sampling& options; std::vector<Rollout*> lanes;
    std::vector<Action> drawn; std::vector<bool> seen;
    NextToken(const Config& cfg,const Sampling& s,const std::vector<Rollout*>& x):
        c(cfg),options(s),lanes(x),drawn(x.size()),seen(x.size()) {}
    void accept(int first,int count,int vocab,const double* logits) override {
        for(int i=0;i<count;++i) {
            const size_t lane=(first+i)/c.seq; int pos=(first+i)%c.seq;
            if(lane>=lanes.size()) continue;
            auto& r=*lanes[lane];
            if(size_t(pos)+1!=r.row.tokens.size()) continue;
            require(!seen[lane] && vocab==c.vocab,"bad generation callback"); seen[lane]=true;
            drawn[lane]=draw(options,logits+size_t(i)*vocab,vocab,r.stream,r.actions.size());
        }
    }
};
template<class Model> size_t generate(Model& actor,const Config& c,const Sampling& s,std::vector<Rollout>& samples) {
    s.validate(c.vocab); require(!samples.empty(),"empty generation batch");
    size_t count=0;
    for(auto& r:samples) require(r.actions.empty() && r.stop.empty() && r.prompt && r.prompt<size_t(c.seq),"invalid initial rollout");
    for(int t=0;t<s.limit;++t) {
        bool live=false;
        for(size_t first=0;first<samples.size();first+=c.batch) {
            std::vector<Rollout*> lanes; std::vector<const Row*> rows;
            for(size_t j=first;j<std::min(first+c.batch,samples.size());++j) if(samples[j].stop.empty()) {
                lanes.push_back(&samples[j]); rows.push_back(&samples[j].row);
            }
            if(rows.empty()) continue;
            live=true; NextToken sink(c,s,lanes); Batch b(c,rows); auto view=b.view(); view.sink=&sink; actor.score(view);
            for(size_t j=0;j<lanes.size();++j) {
                auto& r=*lanes[j]; require(sink.seen[j],"missing generation logits");
                const Action action=sink.drawn[j]; r.row.tokens.push_back(action.id); r.row.weights.push_back(1);
                r.actions.push_back(action); ++count;
                if(action.id==s.eos) r.stop="eos";
                else if(r.row.tokens.size()==size_t(c.seq)) r.stop="context";
                else if(t+1==s.limit) r.stop="length";
            }
        }
        if(!live) break;
    }
    return count;
}
inline void trace(std::ostream& out,const Rollout& s) {
    out<<"{\"event\":\"trajectory\",\"round\":"<<s.round<<",\"sample_id\":"<<s.row.id<<",\"group\":"<<s.row.group
       <<",\"member\":"<<s.replica<<",\"policy\":\""<<s.policy<<"\",\"rng_stream\":"<<s.stream
       <<",\"begin\":"<<s.prompt<<",\"end\":"<<s.row.tokens.size()<<",\"stop\":\""<<s.stop<<"\",\"prompt\":[";
    for(size_t i=0;i<s.prompt;++i) out<<(i?",":"")<<s.row.tokens[i];
    out<<"],\"reward\":"; if(s.adv.empty()) out<<"null"; else out<<s.reward;
    if(!s.values.empty()) out<<",\"bootstrap\":"<<s.values.back();
    out<<",\"actions\":[";
    for(size_t i=0;i<s.actions.size();++i) {
        const auto& a=s.actions[i];
        out<<(i?",":"")<<"{\"id\":"<<a.id<<",\"behavior\":"<<a.behavior<<",\"logp\":"<<a.logp
           <<",\"support\":"<<a.support<<",\"counter\":"<<a.rng;
        if(!s.adv.empty()) out<<",\"advantage\":"<<s.adv[i];
        if(!s.values.empty()) out<<",\"old_value\":"<<s.values[i]<<",\"return\":"<<s.returns[i];
        if(!s.ref.empty()) out<<",\"reference\":"<<s.ref[i];
        out<<"}";
    }
    out<<"]}\n";
}
} // namespace argo::pt
