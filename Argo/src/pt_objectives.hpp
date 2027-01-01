#pragma once
#include "pt_data.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <limits>
#include <locale>
#include <map>
#include <sstream>

namespace argo::pt {
// One sample stream per task. The shifted, balanced periodic schedule has
// closed-form prefix counts: resume does not replay steps or depend on std::rand.
struct Mix {
    std::array<uint64_t,2> ratio{};
    std::array<double,2> weight{};
    std::array<std::vector<const Row*>,2> stream;
    uint64_t period=0, phase=0;
    Mix(const Config& c,const Corpus& data,const std::string& spec) {
        std::istringstream in(spec); in.imbue(std::locale::classic());
        require(!spec.empty() && spec.size()<=96 && spec.find_first_not_of("0123456789.:eE+-")==std::string::npos,
                "invalid mix syntax");
        require(spec[0]!='-' && spec.find(":-")==std::string::npos,"negative mix value");
        char a,b,d;
        require(bool(in>>std::noskipws>>ratio[0]>>a>>ratio[1]>>b>>weight[0]>>d>>weight[1]) &&
                a==':' && b==':' && d==':' && in.peek()==EOF,"mix expects sft_ratio:fim_ratio:sft_weight:fim_weight");
        for(int t=0;t<2;++t) {
            require(ratio[t]<=1000000 && std::isfinite(weight[t]) && weight[t]>=0 && weight[t]<=1e6,
                    "invalid mix ratio or weight");
            period+=ratio[t];
        }
        require(period && (ratio[0]*weight[0]+ratio[1]*weight[1])>0,"empty mix objective");
        phase=c.seed%period;
        for(const auto& row:data.rows) {
            require(row.task==1 || row.task==2,"expected SFT/FIM task");
            stream[row.task-1].push_back(&row);
        }
        for(int t=0;t<2;++t) require(!ratio[t] || !stream[t].empty(),"missing sampled task");
    }
    uint64_t before(uint64_t m) const {
        return (m/period)*ratio[0]+((m%period)*ratio[0]+phase)/period;
    }
    int task(uint64_t m) const {return before(m+1)>before(m)?0:1;}
    uint64_t position(uint64_t m,int t) const {return !t?before(m):m-before(m);}
    const Row& at(const Config& c,uint64_t micro,int lane) const {
        const int t=task(micro);
        const auto& rows=stream[t];
        return *rows[(position(micro,t)%rows.size()*c.batch+lane)%rows.size()];
    }
    uint64_t targets(const Config& c,uint64_t step) const {
        uint64_t total=0;
        for(int t=0;t<2;++t) if(weight[t]>0 && ratio[t]) {
            const uint64_t count=position(step*c.accum,t)*c.batch,n=stream[t].size();
            for(size_t i=0;i<n;++i) {
                const auto& w=stream[t][i]->weights;
                total+=(count/n+(i<count%n))*std::count_if(w.begin(),w.end(),[](float v){return v>0;});
            }
        }
        return total;
    }
};

struct Objective {
    double loss=0;
    std::vector<double> ds; // d(loss)/d(mean conditional log probability)
};

// Softmax CE against a uniform distribution on acceptable alternatives.
// With exactly one positive and one negative this is softplus(negative-positive).
inline Objective ranking(const std::vector<double>& score,const std::vector<uint32_t>& roles,bool pair) {
    require(score.size()==roles.size(),"ranking shape mismatch");
    Objective o; o.ds.resize(score.size());
    size_t pos=0,neg=0; double peak=-std::numeric_limits<double>::infinity();
    for(size_t i=0;i<score.size();++i) {
        require(roles[i]>=4 && roles[i]<=6,"bad ranking role");
        if(roles[i]==6) continue;
        require(std::isfinite(score[i]),"nonfinite candidate score");
        peak=std::max(peak,score[i]); pos+=roles[i]==4; neg+=roles[i]==5;
    }
    require(pos && neg && (!pair || (pos==1 && neg==1)),"ranking requires positive and negative candidates");
    double z=0;
    for(size_t i=0;i<score.size();++i) if(roles[i]!=6) {
        o.ds[i]=std::exp(score[i]-peak); z+=o.ds[i];
        if(roles[i]==4) o.loss+=(peak-score[i])/pos;
    }
    o.loss+=std::log(z);
    for(size_t i=0;i<score.size();++i) o.ds[i]=o.ds[i]/z-(roles[i]==4?1./pos:0.);
    return o;
}

struct Group {
    uint32_t id;
    std::vector<const Row*> rows;
    std::vector<uint32_t> roles;
    uint64_t targets=0;
};
struct Groups {
    std::vector<Group> groups;
    Groups(const Config& c,const Corpus& data,bool pair) {
        std::map<uint32_t,size_t> index;
        for(const auto& r:data.rows) {
            auto it=index.emplace(r.group,groups.size());
            if(it.second) groups.push_back(Group{r.group});
            auto& g=groups[it.first->second];
            g.rows.push_back(&r); g.roles.push_back(r.task);
            require(g.rows.size()<=size_t(c.batch)*c.accum,"ranking group exceeds batch * accum");
            auto start=std::find(r.weights.begin(),r.weights.end(),1.f);
            const size_t prefix=start-r.weights.begin();
            require(prefix>0 && prefix<r.tokens.size() && r.weights.back()==1,"expected candidate suffix");
            const auto& first=*g.rows.front();
            require(size_t(std::find(first.weights.begin(),first.weights.end(),1.f)-first.weights.begin())==prefix &&
                    std::equal(r.tokens.begin(),r.tokens.begin()+prefix,first.tokens.begin()),"ranking prompt mismatch");
            if(r.task!=6) g.targets+=r.tokens.size()-prefix;
        }
        require(!groups.empty(),"empty ranking input");
        std::sort(groups.begin(),groups.end(),[](const Group& a,const Group& b){return a.id<b.id;});
        for(auto& g:groups) {
            // Canonical within-group order also fixes reduction order under permutations.
            std::sort(g.rows.begin(),g.rows.end(),[](auto a,auto b){return a->candidate<b->candidate;});
            for(size_t i=0;i<g.rows.size();++i) g.roles[i]=g.rows[i]->task;
            ranking(std::vector<double>(g.rows.size()),g.roles,pair);
        }
    }
    const Group& at(uint64_t step) const {return groups[step%groups.size()];}
    Progress recover(const Config& c,uint64_t step,uint64_t samples) const {
        require(step<=c.steps,"ranking step out of range");
        Progress p{step,0,step*c.tokens()*c.accum,0};
        for(size_t i=0;i<groups.size();++i) {
            uint64_t visits=step/groups.size()+(i<step%groups.size());
            p.samples+=groups[i].rows.size()*visits; p.targets+=groups[i].targets*visits;
        }
        require(samples==p.samples,"ranking cursor mismatch"); return p;
    }
};
} // namespace argo::pt
