#pragma once
#include "pt_data.hpp"
#include <algorithm>
#include <ostream>

namespace argo::pt {
// Resolve rules against the unique ordered storage (not the graph uses).
// The default when a selector is supplied is frozen; require explicit inclusions.
struct Selection {
    std::vector<uint8_t> mask;
    std::string bits;
    size_t active=0,total=0;
    Selection(const std::vector<Span>& params,const std::string& spec) {
        require(!spec.empty() && spec.size()<=4096 && spec.back()!=',',"invalid trainable selection");
        std::vector<int> choices(params.size(),-1);
        for(size_t begin=0;begin<spec.size();) {
            auto end=spec.find(',',begin);
            auto key=spec.substr(begin,end-begin);
            int allow=1;
            if(!key.empty() && key[0]=='!') {allow=0; key.erase(0,1);}
            require(!key.empty(),"empty trainable rule");
            if(key=="lm_head" || key=="token_embedding") key="embedding";
            const bool wildcard=key.size()>2 && key.substr(key.size()-2)==".*";
            if(wildcard) key.pop_back();
            size_t matches=0;
            for(size_t i=0;i<params.size();++i) {
                const auto& name=params[i].name;
                if(wildcard?name.rfind(key,0)!=0:key!=name) continue;
                require(choices[i]==-1 || choices[i]==allow,"conflicting trainable rules for "+name);
                choices[i]=allow; ++matches;
            }
            require(matches>0,"unmatched trainable rule: "+key);
            if(end==std::string::npos) break;
            begin=end+1;
        }
        for(size_t i=0;i<params.size();++i) {
            mask.push_back(choices[i]==1); bits.push_back(mask.back()?'1':'0');
            total+=params[i].bytes/2;
            if(mask.back()) active+=params[i].bytes/2;
        }
        require(active!=0,"no trainable parameters");
    }
    void report(std::ostream& out,const std::vector<Span>& params,size_t gradient_bytes) const {
        out<<",\"trainable_count\":"<<active<<",\"unique_count\":"<<total
           <<",\"weight_bytes\":"<<2*total<<",\"pem_residual_bytes\":"<<3*total
           <<",\"gradient_bytes\":"<<gradient_bytes<<",\"parameters\":[";
        for(size_t i=0;i<params.size();++i) {
            const auto& p=params[i];
            out<<(i?",":"")<<"{\"name\":\""<<p.name<<"\",\"count\":"<<p.bytes/2
               <<",\"trainable\":"<<int(mask[i])<<"}";
        }
        out<<"]";
    }
};
} // namespace argo::pt
