#pragma once
#include "pt_objectives.hpp"
#include "pt_preference.hpp"
#include "snapshot.hpp"
#include "supply.hpp"
#include <array>
#include <charconv>
#include <ostream>

namespace argo::pt {
// Two live output scalars per preference pair. No persistent reference model,
// no external logp cache and no logits across the score/replay boundary.
struct PairSpec {
    std::string method,raw,reference;
    double strength=0,gamma=0;
    bool rm() const {return method=="rm";}
    bool dpo() const {return method=="dpo";}
    explicit PairSpec(const std::string& text,bool has_reference):raw(text) {
        auto a=text.find(':'); method=text.substr(0,a);
        require(has_reference==dpo(),"only dpo requires --reference");
        if(rm()) {require(a==text.npos,"rm takes no hyperparameters"); return;}
        require((dpo() || method=="orpo" || method=="simpo") && a!=text.npos && text.size()<=96,
                "pref expects dpo:beta, orpo:lambda, simpo:beta:gamma or rm");
        auto parse=[](const std::string& s) {
            double v=0; auto p=std::from_chars(s.data(),s.data()+s.size(),v);
            require(p.ec==std::errc{} && p.ptr==s.data()+s.size() && std::isfinite(v),"invalid preference number");
            return v;
        };
        auto b=text.find(':',a+1);
        require((method=="simpo")== (b!=text.npos),"only simpo requires gamma");
        strength=parse(text.substr(a+1,b-a-1));
        if(b!=text.npos) gamma=parse(text.substr(b+1));
        require(method=="orpo"?strength>=0:strength>0,"invalid preference strength");
    }
    std::string id() const {
        return "argo.pt.v3;objective="+raw+";response=explicit-suffix;eos=as-masked;truncate=reject;reduce="+
               (rm()?"last-input":dpo()?"sum":"mean")+";order=group-id;ref="+reference+";";
    }
};
inline std::string reward_id(const Config& c,const Corpus& data) {
    return "argo.reward.v1;pool=last-input;tokens="+data.tokenizer+";template="+data.format+";"+c.signature();
}
using PairValues=std::array<double,2>;
struct PairReplay {
    std::vector<Batch> batches;
    std::array<int,2> lengths{};
    PairValues value{};
    template<class Model> PairReplay(Model& model,const Config& c,const Group& group,bool rm) {
        require(group.rows.size()==2 && group.roles[0]!=6 && group.roles[1]!=6,"preference group needs exactly two answers");
        const size_t best=group.roles[0]==4?0:1;
        const Row* rows[]={group.rows[best],group.rows[1-best]};
        for(size_t first=0;first<2;first+=c.batch) {
            batches.emplace_back(c,std::vector<const Row*>(rows+first,rows+std::min<size_t>(2,first+c.batch)));
            auto& b=batches.back();
            std::vector<double> rewards; Evaluation scores;
            if(rm) rewards=model.project(b.view()); else scores=model.score(b.view());
            for(size_t j=0;j<b.rows.size();++j) {
                const auto k=first+j; const size_t start=j*c.seq;
                for(int i=0;i<c.seq;++i) if(b.coefficient[start+i]!=0) {
                    if(!rm) value[k]-=scores.nll.at(start+i);
                    ++lengths[k];
                }
                if(rm) value[k]=rewards.at(start+b.rows[j]->tokens.size()-1);
                require(lengths[k] && std::isfinite(value[k]),"invalid response score");
            }
        }
    }
    template<class Model> Result apply(Model& model,const Config& c,const PairLoss& loss,bool rm,uint64_t step,float lr) {
        while(batches.size()<size_t(c.accum)) {
            const auto* filler=batches.front().rows.front();
            batches.emplace_back(c,std::vector<const Row*>{filler});
            auto& mask=batches.back().coefficient; std::fill(mask.begin(),mask.end(),0.f);
        }
        std::vector<std::vector<float>> dz(c.accum); std::vector<Micro> views;
        for(size_t i=0;i<batches.size();++i) {
            views.push_back(batches[i].view());
            if(rm) {dz[i].resize(c.tokens()); views.back().projection_grad=dz[i].data();}
        }
        for(int i=0;i<2;++i) {
            const double d=i?loss.minus:loss.plus; float f=float(d);
            require(std::isfinite(f) && (f!=0 || d==0),"preference derivative outside float range");
            const size_t micro=i/c.batch,lane=i%c.batch; auto& batch=batches[micro];
            if(rm) dz[micro][lane*c.seq+batch.rows[lane]->tokens.size()-1]=f;
            else for(int k=0;k<c.seq;++k) batch.coefficient[lane*c.seq+k]*=-f;
        }
        return model.update(views,step,lr);
    }
};
struct PairEngine {
    PairSpec spec;
    std::map<const Group*,PairValues> refs;
    size_t reference_bytes=0;
    explicit PairEngine(const std::string& text,bool reference):spec(text,reference) {}
    template<class Model> void prepare(const Config& c,const std::string& path,const Groups& train,const Groups* dev) {
        for(const Groups* set:{&train,dev}) if(set) for(const auto& g:set->groups)
            require(g.rows.size()==2,"preference group needs exactly two answers");
        if(!spec.dpo()) return;
        Model frozen(c,Enabled{}); uint64_t step=0,cursor=0;
        spec.reference=load_identified(path,"argo.weights.v1",step,cursor,frozen.weights());
        require(!step && !cursor,"reference progress must be zero");
        reference_bytes=frozen.bytes();
        for(const Groups* set:{&train,dev}) if(set) for(const auto& g:set->groups)
            refs.emplace(&g,PairReplay(frozen,c,g,false).value);
        // Destructor frees the full arena before constructing the student.
    }
    template<class Model> PairValues run(Model& model,const Config& c,const Group& g,Progress& p,bool train,std::ostream& out) const {
        PairReplay replay(model,c,g,spec.rm());
        const auto& s=replay.value; const auto& n=replay.lengths;
        PairValues ref=spec.dpo()?refs.at(&g):PairValues{};
        const auto l=spec.rm()?bradley_terry(s[0],s[1]):
            preference(spec.method,s[0],s[1],n[0],n[1],spec.strength,spec.gamma,ref[0],ref[1]);
        Result r{}; float lr=0;
        if(train) {
            lr=learning_rate(p.step+1,c.steps,c.warmup,c.lr);
            r=replay.apply(model,c,l,spec.rm(),p.step+1,lr);
            ++p.step; p.samples+=2; p.physical+=uint64_t(c.tokens())*c.accum; p.targets+=g.targets;
        }
        out<<"{\"event\":\""<<(train?"update":"pair_validation")<<"\",\"method\":\""<<spec.method
           <<"\",\"step\":"<<p.step<<",\"group\":"<<g.id<<",\"samples\":"<<p.samples<<",\"physical\":"<<p.physical
           <<",\"targets\":"<<p.targets<<",\"norm\":"<<r.norm<<",\"scale\":"<<r.scale<<",\"lr\":"<<lr
           <<",\"plus\":"<<s[0]<<",\"minus\":"<<s[1]<<",\"npos\":"<<n[0]<<",\"nneg\":"<<n[1]
           <<",\"dplus\":"<<l.plus<<",\"dminus\":"<<l.minus<<",\"loss\":"<<l.loss
           <<",\"supervised\":"<<l.supervised<<",\"preference\":"<<l.preference;
        if(spec.dpo()) out<<",\"ref_plus\":"<<ref[0]<<",\"ref_minus\":"<<ref[1];
        out<<"}\n";
        return {l.loss,(spec.rm() || spec.dpo()) ? s[0]-s[1] : s[0]/n[0]-s[1]/n[1]};
    }
};
template<class Model> void reward_score(Model& model,const Config& c,const Corpus& data,bool serial,
                                        const std::string& id,std::ostream& out) {
    for(size_t i=0;i<data.rows.size();) {
        std::vector<const Row*> rows;
        while(i<data.rows.size() && rows.size()<size_t(serial?1:c.batch)) {
            require(data.rows[i].weights.back()==1,"expected reward suffix");
            rows.push_back(&data.rows[i++]);
        }
        Batch b(c,rows); auto v=model.project(b.view());
        for(size_t j=0;j<rows.size();++j) {
            const auto at=rows[j]->tokens.size()-1; const double reward=v.at(j*c.seq+at);
            require(std::isfinite(reward),"invalid reward score");
            out<<"{\"event\":\"reward\",\"sample_id\":"<<rows[j]->id<<",\"position\":"<<at
               <<",\"reward\":"<<reward<<",\"model_sha256\":\""<<id<<"\",\"data_sha256\":\""<<data.digest<<"\"}\n";
        }
    }
}
} // namespace argo::pt
