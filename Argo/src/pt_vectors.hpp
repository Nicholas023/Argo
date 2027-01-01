#pragma once
#include "pt_data.hpp"
#include <algorithm>
#include <cmath>
#include <locale>
#include <map>
#include <set>
#include <sstream>

namespace argo::pt {
using Vec=std::vector<double>;
struct Embedding {
    int dim; double temperature; bool l2;
    explicit Embedding(const std::string& spec) {
        char a,b; int norm;
        std::istringstream in(spec); in.imbue(std::locale::classic());
        require(spec.size()<=80 && bool(in>>std::noskipws>>dim>>a>>temperature>>b>>norm) &&
                a==':' && b==':' && in.peek()==EOF && dim>0 && dim<=4096 &&
                std::isfinite(temperature) && temperature>=1e-6 && temperature<=1e6 &&
                (norm==0 || norm==1),"embed expects dim:temperature:l2 (1..4096, 1e-6..1e6, 0 or 1)");
        l2=norm!=0;
    }
};
inline double dot(const Vec& a,const Vec& b) {
    double v=0; require(a.size()==b.size(),"dot shape mismatch");
    for(size_t j=0;j<a.size();++j) v+=a[j]*b[j];
    require(std::isfinite(v),"nonfinite vector product"); return v;
}
inline double normalize(Vec& x,bool l2) {
    const double length=std::sqrt(dot(x,x));
    if(!l2) return 1.;
    require(length>1e-15,"zero projection norm");
    for(auto& v:x) v/=length;
    return length;
}

// group = logical contrastive batch. candidate = equivalence class, 0 for
// explicit hard negatives. Never infer semantic positives from row offsets.
struct Pool {
    uint32_t id;
    std::vector<const Row*> rows;
    std::vector<size_t> queries,docs;
    void validate() {
        std::sort(rows.begin(),rows.end(),[](auto a,auto b){return a->id<b->id;});
        std::map<std::vector<uint16_t>,uint32_t> classes;
        std::set<uint32_t> qs,ds;
        for(size_t i=0;i<rows.size();++i) {
            const Row& r=*rows[i];
            require(r.task>=7 && r.task<=9 && ((r.task==9)==(r.candidate==0)),"bad vector class");
            auto k=classes.emplace(r.tokens,r.candidate);
            require(k.second || k.first->second==r.candidate,"conflicting duplicate vector class");
            if(r.task==7) {queries.push_back(i); qs.insert(r.candidate);}
            else {docs.push_back(i); if(r.task==8) ds.insert(r.candidate);}
        }
        require(!queries.empty() && qs==ds,"missing query or positive class");
        require(ds.size()>1 || std::any_of(docs.begin(),docs.end(),[&](size_t j){
            return rows[j]->task==9;
        }),"contrastive pool has no negative");
    }
};
struct Pools {
    std::vector<Pool> pools;
    Pools(const Config& c,const Corpus& data) {
        std::map<uint32_t,std::vector<const Row*>> grouped;
        for(const auto& r:data.rows) {
            auto& g=grouped[r.group]; g.push_back(&r);
            require(g.size()<=size_t(c.batch)*c.accum,"pool exceeds batch * accum");
        }
        require(!grouped.empty(),"no contrastive pools");
        for(auto& g:grouped) {
            pools.push_back(Pool{g.first,std::move(g.second)}); pools.back().validate();
        }
    }
    const Pool& at(uint64_t step) const {return pools[step%pools.size()];}
    Progress recover(const Config& c,uint64_t step,uint64_t samples) const {
        require(step<=c.steps,"contrastive step out of range");
        Progress p{step,0,step*c.tokens()*c.accum,0};
        for(size_t i=0;i<pools.size();++i) {
            const uint64_t visits=step/pools.size()+(i<step%pools.size());
            p.samples+=pools[i].rows.size()*visits; p.targets+=pools[i].queries.size()*visits;
        }
        require(samples==p.samples,"contrastive cursor mismatch"); return p;
    }
};
struct Contrast {
    double loss=0, gap=0;
    std::vector<Vec> grads;
};

// Mean of per-query CE against a uniform target over all matching documents.
// Only one row of similarity logits is live, even for large negative pools.
inline Contrast info_nce(const Pool& pool,const Embedding& cfg,std::vector<Vec> z) {
    require(z.size()==pool.rows.size() && !pool.queries.empty(),"bad contrastive batch");
    Contrast r; r.grads.assign(z.size(),Vec(cfg.dim)); Vec norms;
    for(auto& v:z) {
        require(v.size()==size_t(cfg.dim),"bad projection shape");
        norms.push_back(normalize(v,cfg.l2));
    }
    const double inv=1./pool.queries.size();
    for(auto q:pool.queries) {
        Vec s; size_t count=0; double pos=0,neg=0;
        auto same=[&](size_t d){return pool.rows[d]->candidate==pool.rows[q]->candidate;};
        for(auto d:pool.docs) {
            double sim=dot(z[q],z[d]); s.push_back(sim/cfg.temperature);
            if(same(d)) {++count; pos+=sim;} else neg+=sim;
        }
        require(count && count<s.size(),"expected positives and negatives");
        r.gap+=inv*(pos/count-neg/(s.size()-count));
        const double peak=*std::max_element(s.begin(),s.end());
        double sum=0;
        for(size_t j=0;j<s.size();++j) {
            if(same(pool.docs[j])) r.loss+=inv*(peak-s[j])/count;
            s[j]=std::exp(s[j]-peak); sum+=s[j];
        }
        r.loss+=inv*std::log(sum);
        for(size_t j=0;j<s.size();++j) {
            const auto d=pool.docs[j];
            const double a=inv*(s[j]/sum-(same(d)?1./count:0.))/cfg.temperature;
            for(int k=0;k<cfg.dim;++k) {
                r.grads[q][k]+=a*z[d][k];
                r.grads[d][k]+=a*z[q][k];
            }
        }
    }
    if(cfg.l2) for(size_t i=0;i<z.size();++i) {
        auto& g=r.grads[i]; const double proj=dot(z[i],g);
        for(int k=0;k<cfg.dim;++k) g[k]=(g[k]-z[i][k]*proj)/norms[i];
    }
    require(std::isfinite(r.loss) && std::isfinite(r.gap),"nonfinite contrastive objective");
    return r;
}
} // namespace argo::pt
