#pragma once
#include "pt_sampling.hpp"
#include "snapshot.hpp"
#include <chrono>
#include <charconv>
#include <map>
#include <iostream>
#include <limits>

namespace argo::pt {
using Clock=std::chrono::steady_clock;
inline double elapsed(Clock::time_point begin) {return std::chrono::duration<double>(Clock::now()-begin).count();}
struct OnlineArgs {
    std::map<std::string,std::string> fields; Sampling sample; uint64_t seed;
    std::string pop(const std::string& key,std::string fallback={}) {
        auto it=fields.find(key); if(it==fields.end()) return fallback;
        auto value=it->second; fields.erase(it); return value;
    }
    template<class T> T number(const std::string& key,T fallback) {
        auto value=pop(key); if(value.empty()) return fallback;
        T x{}; auto end=value.data()+value.size(); auto r=std::from_chars(value.data(),end,x);
        require(r.ec==std::errc{} && r.ptr==end && std::isfinite(double(x)),"invalid number: "+key); return x;
    }
    void finish() const {if(!fields.empty()) throw std::invalid_argument("unexpected online option: "+fields.begin()->first);}
    OnlineArgs(const Config& c,int argc,char** argv) {
        for(int i=4;i<argc;i+=2) {
            std::string name=argv[i];
            require(i+1<argc && name.rfind("--",0)==0 && *argv[i+1] && std::string(argv[i+1]).rfind("--",0)!=0,
                    "missing online option or value: "+name);
            require(fields.emplace(name,argv[i+1]).second,"duplicate option: "+name);
        }
        const auto mode=pop("--sampling","random");
        require(mode=="greedy" || mode=="random","sampling must be greedy or random");
        sample.greedy=mode=="greedy";
        sample.limit=number("--limit",4); sample.eos=number("--eos",2); sample.k=number("--top-k",0);
        sample.temperature=number("--temperature",1.); sample.top_p=number("--top-p",1.);
        seed=number("--seed",c.seed); sample.validate(c.vocab);
        require(size_t(c.vocab)*c.chunk<=(1ull<<26),"logit capture exceeds staging budget");
    }
};
template<class Model> std::string initial(Model& m,const std::string& path,const std::string& kind,bool skip_head=false) {
    auto spans=m.weights();
    if(skip_head) {require(spans.back().name=="pt.projection","missing scalar head"); spans.pop_back();}
    uint64_t step=0,cursor=0; auto id=load_identified(path,kind,step,cursor,spans);
    require(!step && !cursor,"initial role must have zero progress"); return id;
}
inline void check_prompts(const Corpus& data) {
    std::set<uint32_t> seen;
    for(auto& r:data.rows) require(seen.insert(r.group).second,"duplicate prompt group");
}
template<class Model> int generate_command(const Config& c,const Corpus& data,OnlineArgs& args,const char* backend) {
    check_prompts(data); auto source=args.pop("--init"); args.finish(); require(!source.empty(),"generate requires --init");
    Model m(c,Enabled{}); const auto base=initial(m,source,"argo.weights.v1");
    const auto policy=tensor_digest(m.weights()); size_t count=0;
    std::cout<<std::setprecision(17)<<"{\"event\":\"generate\",\"backend\":\""<<backend<<"\",\"seed\":"<<args.seed
        <<",\"base_sha256\":\""<<base<<"\",\"data_sha256\":\""<<data.digest<<"\",\"model_bytes\":"<<m.bytes()<<"}\n";
    auto start=Clock::now();
    for(size_t begin=0;begin<data.rows.size();begin+=c.batch) {
        std::vector<Rollout> buf;
        for(size_t i=begin;i<std::min(begin+c.batch,data.rows.size());++i)
            buf.emplace_back(data.rows[i],0,0,args.seed,policy);
        count+=generate(m,c,args.sample,buf);
        for(size_t j=0;j<buf.size();++j) {
            buf[j].validate(args.sample,data.rows[begin+j],0,0,args.seed,policy,c.seq);
            trace(std::cout,buf[j]);
        }
    }
    const double seconds=elapsed(start);
    require(tensor_digest(m.weights())==policy,"generation changed weights");
    std::cout<<"{\"event\":\"generated\",\"actions\":"<<count<<",\"seconds\":"<<seconds<<"}\n";
    std::cout.flush(); require(std::cout.good(),"generation output failed"); return 0;
}
} // namespace argo::pt
