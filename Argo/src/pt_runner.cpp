#include "pt_objectives.hpp"
#include "pt_pairs.hpp"
#include "pt_online.hpp"
#include "pt_select.hpp"
#include "pt_adapter.hpp"
#include "pt_vectors.hpp"
#include "pt_kd.hpp"
#include "pt_main.hpp"
#include "snapshot.hpp"
#include "supply.hpp"
#ifdef ARGO_PT_CPU
#include "pt_cpu.hpp"
#endif
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <limits>
#include <map>
#include <optional>
#include <set>

namespace argo::pt {
namespace {
namespace fs = std::filesystem;
#ifdef ARGO_PT_CPU
using Model = CpuDecoder;
constexpr const char* backend = "cpu-f64-v1";
#else
using Model = Decoder;
constexpr const char* backend = "cuda-bf16-v1";
#endif
const char* usage =
    "train CFG DATA --pref dpo:BETA|orpo:LAMBDA|simpo:BETA:GAMMA|rm [--reference WEIGHTS] ...\n"
    "reward CFG CANDIDATES --rm MODEL [--serial]\n"
    "ppo|grpo CFG PROMPTS (--init WEIGHTS | --resume STATE --base-sha HEX) (--rm MODEL | --rlvr KEY) --rounds N --out STATE [--limit N --eos ID --group N --export WEIGHTS]\n"
    "logits CFG DATA --init WEIGHTS | train CFG DATA --kd T:LAMBDA --cache PATH --teacher-sha HEX ...\n"
    "train CFG DATA (--init WEIGHTS | --nf4 PACKED | --resume STATE --base-sha HEX) "
    "--updates COUNT --out STATE [--trainable NAMES] [--lora bf16|nf4:R:ALPHA:TARGETS [--frozen BASE]] [--dev DEV] [--export WEIGHTS] [--mix S:F:WS:WF | --rank pair|list | --embed DIM:TEMP:L2]\n"
    "score CFG CANDIDATES (--init WEIGHTS | --nf4 PACKED | --resume STATE --base-sha HEX --train-data DATA) [--lora SPEC [--adapter FILE | --frozen BASE]] [--serial]\n"
    "encode CFG DATA --embed DIM:TEMP:L2 (--encoder ENCODER | --resume STATE --base-sha HEX --train-data DATA) [--serial]";

struct Options {
    bool score=false,serial=false,encoding=false,dump=false;
    bool reward=false;
    std::string kd,cache,teacher,pref,reference;
    std::string cfg,data,init,resume,base,train,dev,out,weights,mix,rank,embed,trainable,lora,adapter,frozen;
    uint64_t updates=0;
    Options(int argc,char** argv) {
        require(argc>=4,usage);
        encoding=std::string(argv[1])=="encode";
        dump=std::string(argv[1])=="logits";
        reward=std::string(argv[1])=="reward";
        score=dump || reward || encoding || std::string(argv[1])=="score";
        require(score || std::string(argv[1])=="train",usage);
        cfg=argv[2]; data=argv[3];
        std::map<std::string,std::string*> keys{{"--init",&init},{"--resume",&resume},{"--base-sha",&base}};
        std::string count,packed;
        if(encoding) { keys.erase("--init"); keys["--encoder"]=&init; }
        else keys["--nf4"]=&packed;
        keys["--trainable"]=&trainable; keys["--lora"]=&lora;
        keys["--adapter"]=&adapter; keys["--frozen"]=&frozen;
        keys["--embed"]=&embed; keys["--mix"]=&mix; keys["--rank"]=&rank;
        keys["--kd"]=&kd; keys["--cache"]=&cache; keys["--teacher-sha"]=&teacher;
        if(!score) {keys["--pref"]=&pref; keys["--reference"]=&reference;}
        if(reward) keys={{"--rm",&init}};
        else if(dump) keys={{"--init",&init}};
        else if(score) keys["--train-data"]=&train;
        else { keys["--updates"]=&count; keys["--out"]=&out; keys["--export"]=&weights; keys["--dev"]=&dev; }
        std::set<std::string> seen;
        for(int i=4;i<argc;++i) {
            std::string name=argv[i];
            require(seen.insert(name).second,"duplicate option: "+name);
            if(score && !dump && name=="--serial") {serial=true; continue;}
            require(keys.count(name)!=0,"unexpected option: "+name);
            require(++i<argc && *argv[i] && std::string(argv[i]).rfind("--",0)!=0,"missing value: "+name);
            *keys.at(name)=argv[i];
        }
        require(int(!init.empty())+int(!packed.empty())+int(!resume.empty())==1,"choose exactly one initial source or --resume");
        if(resume.empty()) require((lora.rfind("nf4:",0)==0)==!packed.empty(),"NF4 base requires --nf4 and --lora nf4:...");
        if(!packed.empty()) init=packed;
        require(!pref.empty() || reference.empty(),"--reference requires dpo");
        require(pref.empty() || (rank.empty() && kd.empty() && embed.empty() && mix.empty() && lora.empty()),
                "incompatible preference options");
        require(kd.empty()==cache.empty() && kd.empty()==teacher.empty(),"kd requires --kd T:LAMBDA --cache PATH --teacher-sha HEX");
        require(kd.empty() || ((!score || !resume.empty()) && rank.empty() && mix.empty() && embed.empty() && lora.empty()),
                "incompatible kd options");
        require(rank.empty() || rank=="pair" || rank=="list","rank expects pair or list");
        require(!score || encoding==!embed.empty(),"encode requires --embed; score uses token heads");
        require(embed.empty() || (mix.empty() && rank.empty()),"incompatible embedding options");
        require(rank.empty() || mix.empty(),"rank and mix cannot be combined");
        require(lora.empty() || embed.empty(),"adapter and projection are exclusive");
        require(adapter.empty() || (score && !init.empty() && !lora.empty()),"--adapter requires --lora score --init or --nf4");
        require((!frozen.empty())==(!lora.empty() && !resume.empty()),"--frozen required only for adapter resume");
        require(!score || init.empty() || (rank.empty() && mix.empty() && trainable.empty()),"training options require a resumed state for scoring");
        if(resume.empty()) require(base.empty() && train.empty(),"unexpected restore argument for --init");
        else {
            require(base.size()==64 && base.find_first_not_of("0123456789abcdef")==std::string::npos,
                    "--resume requires --base-sha (64 lowercase hex digits)");
            require(!score || !train.empty(),"scoring from state requires --train-data");
        }
        if(!score) {
            auto end=count.data()+count.size();
            const auto parsed=std::from_chars(count.data(),end,updates);
            require(parsed.ec==std::errc{} && parsed.ptr==end && updates>0 && !out.empty(),usage);
            for (auto& dest:{out,weights}) if(!dest.empty()) {
                auto path=fs::u8path(dest);
                require(!fs::exists(fs::symlink_status(path)) && fs::is_directory(fs::absolute(path).parent_path()),
                        "output already exists or parent missing: "+dest);
            }
            if(!weights.empty()) {
                auto a=fs::weakly_canonical(fs::absolute(fs::u8path(out)));
                auto b=fs::weakly_canonical(fs::absolute(fs::u8path(weights)));
#ifdef _WIN32
                require(_wcsicmp(a.c_str(),b.c_str())!=0,"state and export paths collide");
#else
                require(a!=b,"state and export paths collide");
#endif
            }
        }
    }
};

std::string signature(const Config& c,const Corpus& data,const std::string& base) {
    return std::string("argo.pt.v1;objective=weighted-nll;order=cyclic;normalizer=update-mass;trainable=all;")
        +"backend="+backend+";base="+base+";tokens="+data.tokenizer+";template="+data.format
        +";dataset="+data.digest+";"+c.signature();
}

template<typename Consume>
void evaluate(Model& model,const Config& c,const Corpus& corpus,bool serial,Consume consume) {
    size_t start=0;
    while(start<corpus.rows.size()) {
        std::vector<const Row*> rows;
        while(start<corpus.rows.size() && rows.size()<size_t(serial?1:c.batch))
            rows.push_back(&corpus.rows[start++]);
        Batch batch(c,rows);
        const auto begin=std::chrono::steady_clock::now();
        auto scores=model.score(batch.view());
        const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count();
        require(scores.nll.size()==batch.labels.size(),"NLL shape mismatch");
        consume(batch,scores,ms);
    }
}

void score(Model& model,const Config& c,const Corpus& data,bool serial,const std::string& model_id) {
    evaluate(model,c,data,serial,[&](const Batch& batch,const Evaluation& e,double ms){
        for(size_t i=0;i<batch.rows.size();++i) {
            const auto& r=*batch.rows[i];
            double sum=0; size_t count=0;
            std::cout<<"{\"sample_id\":"<<r.id<<",\"group_id\":"<<r.group<<",\"candidate_index\":"<<r.candidate
                <<",\"backend\":\""<<backend<<"\",\"model_sha256\":\""<<model_id
                <<"\",\"data_sha256\":\""<<data.digest<<"\",\"logp\":[";
            for(size_t j=1;j<r.tokens.size();++j) if(r.weights[j]!=0) {
                const double lp=-double(e.nll[i*c.seq+j-1]);
                require(std::isfinite(lp),"nonfinite score");
                if(count++) std::cout<<",";
                sum+=lp; std::cout<<lp;
            }
            require(count>0,"empty score interval");
            // Latency of the whole batch seen by each candidate, not throughput per row.
            std::cout<<"],\"sum\":"<<sum<<",\"count\":"<<count<<",\"mean\":"<<sum/count
                <<",\"batch_rows\":"<<batch.rows.size()<<",\"elapsed_ms\":"<<ms<<"}\n";
        }
    });
}

// Shared gradient path: the decoder consumes fixed microbatches and one signed
// derivative per NLL, regardless of which objective generated it.
struct Work {
    std::vector<Batch> batches;
    std::vector<Micro> views() const {
        std::vector<Micro> result; for(auto& b:batches) result.push_back(b.view()); return result;
    }
};
void emit_metric(const char* event,int task,uint64_t step,const Metric& m) {
    std::cout<<"{\"event\":\""<<event<<"\",\"task\":"<<task<<",\"step\":"<<step
        <<",\"count\":"<<m.count<<",\"mass\":"<<m.mass<<",\"loss\":";
    if(m.mass>0) std::cout<<m.mean(); else std::cout<<"null";
    std::cout<<"}\n";
}

void mix_update(Model& model,const Config& c,const Mix& mix,Progress& p) {
    Work work; std::array<Metric,2> metrics; double mass=0; uint64_t targets=0;
    for(int i=0;i<c.accum;++i) {
        const uint64_t m=p.step*c.accum+i; const int t=mix.task(m);
        std::vector<const Row*> rows;
        for(int lane=0;lane<c.batch;++lane) rows.push_back(&mix.at(c,m,lane));
        work.batches.emplace_back(c,rows);
        auto& batch=work.batches.back();
        metrics[t].add(batch,model.score(batch.view()));
        mass+=batch.mass*mix.weight[t];
        if(mix.weight[t]>0) targets+=batch.targets;
        std::cout<<"{\"event\":\"sample\",\"micro\":"<<m<<",\"task\":"<<t+1<<",\"weight\":"<<mix.weight[t]<<",\"ids\":[";
        for(size_t j=0;j<rows.size();++j) std::cout<<(j?",":"")<<rows[j]->id;
        std::cout<<"]}\n";
    }
    require(mass>0 && std::isfinite(mass),"zero or invalid update weight in mix");
    for(auto& batch:work.batches) {
        const double weight=mix.weight[batch.rows[0]->task-1];
        for(float& a:batch.coefficient) {
            float v=float(a*weight/mass);
            require(!a || !weight || v>0,"mix coefficient underflow"); a=v;
        }
    }
    const float lr=learning_rate(p.step+1,c.steps,c.warmup,c.lr);
    auto r=model.update(work.views(),p.step+1,lr);
    p.step++; p.samples+=uint64_t(c.batch)*c.accum; p.physical+=uint64_t(c.tokens())*c.accum; p.targets+=targets;
    for(int t=0;t<2;++t) emit_metric("task_train",t+1,p.step,metrics[t]);
    std::cout<<"{\"event\":\"update\",\"step\":"<<p.step<<",\"samples\":"<<p.samples<<",\"targets\":"<<p.targets
        <<",\"physical\":"<<p.physical<<",\"mass\":"<<mass<<",\"loss\":"<<r.loss<<",\"norm\":"<<r.norm
        <<",\"lr\":"<<lr<<",\"scale\":"<<r.scale<<"}\n";
}

void mix_dev(Model& model,const Config& c,const Corpus& dev,uint64_t step) {
    for(int task=1;task<=2;++task) {
        Metric m; std::vector<const Row*> rows;
        auto run=[&]() {
            Batch b(c,rows); m.add(b,model.score(b.view())); rows.clear();
        };
        for(const auto& r:dev.rows) if(r.task==uint32_t(task)) {
            rows.push_back(&r); if(rows.size()==size_t(c.batch)) run();
        }
        if(!rows.empty()) run();
        emit_metric("task_validation",task,step,m);
    }
}

double rank_group(Model& model,const Config& c,const Group& g,bool pair,Progress& p,bool train) {
    Work work; std::vector<double> scores;
    // Score first, then replay in the same order for backward. No retained logits.
    for(size_t first=0;first<g.rows.size();first+=c.batch) {
        const size_t last=std::min(g.rows.size(),first+c.batch);
        work.batches.emplace_back(c,std::vector<const Row*>(g.rows.begin()+first,g.rows.begin()+last));
        auto& b=work.batches.back();
        const auto e=model.score(b.view());
        for(size_t j=0;j<b.rows.size();++j) {
            double sum=0; unsigned count=0;
            for(int k=0;k<c.seq;++k) if(b.coefficient[j*c.seq+k]!=0) {
                sum-=e.nll[j*c.seq+k]; ++count;
            }
            require(count>0,"missing ranking target"); scores.push_back(sum/count);
        }
    }
    auto objective=ranking(scores,g.roles,pair);
    const double loss=objective.loss; require(std::isfinite(loss),"invalid ranking loss");
    Result r{}; float lr=0;
    if(train) {
        for(size_t i=0;i<g.rows.size();++i) {
            const auto& a=g.rows[i]->weights; size_t len=std::count(a.begin(),a.end(),1.f);
            // score = -mean(NLL): dL/dNLL = -dL/dscore / length.
            float v=float(-objective.ds[i]/len);
            auto* row=work.batches[i/c.batch].coefficient.data()+i%c.batch*c.seq;
            for(int k=0;k<c.seq;++k) row[k]*=v;
        }
        while(work.batches.size()<size_t(c.accum)) {
            work.batches.emplace_back(c,std::vector<const Row*>{g.rows.front()});
            auto& mask=work.batches.back().coefficient; std::fill(mask.begin(),mask.end(),0.f);
        }
        lr=learning_rate(p.step+1,c.steps,c.warmup,c.lr);
        r=model.update(work.views(),p.step+1,lr);
        ++p.step; p.samples+=g.rows.size(); p.physical+=uint64_t(c.tokens())*c.accum; p.targets+=g.targets;
    }
    std::cout<<"{\"event\":\""<<(train?"update":"rank_validation")<<"\",\"step\":"<<p.step<<",\"group\":"<<g.id
        <<",\"loss\":"<<loss<<",\"samples\":"<<p.samples<<",\"targets\":"<<p.targets<<",\"physical\":"<<p.physical
        <<",\"norm\":"<<r.norm<<",\"scale\":"<<r.scale<<",\"lr\":"<<lr<<",\"candidates\":[";
    for(size_t i=0;i<scores.size();++i) std::cout<<(i?",":"")<<"{\"index\":"<<g.rows[i]->candidate
        <<",\"score\":"<<scores[i]<<",\"gradient\":"<<objective.ds[i]<<",\"role\":"<<g.roles[i]<<"}";
    std::cout<<"]}\n";
    return loss;
}

// Causal pooling: projection of the last actual input, not a PAD or a target.
size_t position(const Config& c,size_t lane,const Row& row) {
    return lane*c.seq+row.tokens.size()-1;
}
std::vector<Vec> pooled(Model& model,const Config& c,const Embedding& e,const Batch& batch) {
    auto raw=model.project(batch.view());
    require(raw.size()==size_t(c.tokens())*e.dim,"projection size mismatch");
    std::vector<Vec> z;
    for(size_t j=0;j<batch.rows.size();++j) {
        auto first=raw.begin()+position(c,j,*batch.rows[j])*e.dim;
        z.emplace_back(first,first+e.dim);
    }
    return z;
}

void encode(Model& model,const Config& c,const Embedding& e,const Corpus& data,
            bool serial,const std::string& model_id) {
    std::cout<<"{\"event\":\"encoder\",\"backend\":\""<<backend<<"\",\"model_sha256\":\""<<model_id
        <<"\",\"data_sha256\":\""<<data.digest<<"\",\"tokenizer\":\""<<data.tokenizer
        <<"\",\"template\":\""<<data.format<<"\",\"dtype\":\"float64\",\"pool\":\"last-valid\",\"dim\":"<<e.dim
        <<", \"l2\":"<<int(e.l2)<<", \"temperature\":"<<e.temperature<<"}\n";
    for(size_t i=0;i<data.rows.size();) {
        std::vector<const Row*> rows;
        while(i<data.rows.size() && rows.size()<size_t(serial?1:c.batch)) rows.push_back(&data.rows[i++]);
        const Batch b(c,rows); auto z=pooled(model,c,e,b);
        for(size_t j=0;j<rows.size();++j) {
            normalize(z[j],e.l2);
            std::cout<<"{\"event\":\"vector\",\"sample_id\":"<<rows[j]->id<<", \"length\":"<<rows[j]->tokens.size()<<", \"values\":[";
            for(int k=0;k<e.dim;++k) std::cout<<(k?",":"")<<z[j][k];
            std::cout<<"]}\n";
        }
    }
}

void contrast(Model& model,const Config& c,const Embedding& e,const Pool& pool,Progress& p,bool train) {
    Work work; std::vector<Vec> z;
    for(size_t i=0;i<pool.rows.size();i+=c.batch) {
        auto last=std::min(pool.rows.size(),i+c.batch);
        work.batches.emplace_back(c,std::vector<const Row*>(pool.rows.begin()+i,pool.rows.begin()+last));
        for(auto& v:pooled(model,c,e,work.batches.back())) z.push_back(std::move(v));
    }
    const auto result=info_nce(pool,e,std::move(z));
    Result r{}; float lr=0;
    if(train) {
        while(work.batches.size()<size_t(c.accum))
            work.batches.emplace_back(c,std::vector<const Row*>{pool.rows.front()});
        auto views=work.views();
        std::vector<std::vector<float>> dz(c.accum);
        for(size_t j=0;j<views.size();++j) {
            dz[j].resize(size_t(c.tokens())*e.dim);
            views[j].projection_grad=dz[j].data();
        }
        for(size_t i=0;i<pool.rows.size();++i) {
            const size_t offset=position(c,i%c.batch,*pool.rows[i])*e.dim;
            for(int k=0;k<e.dim;++k) dz[i/c.batch][offset+k]=float(result.grads[i][k]);
        }
        lr=learning_rate(p.step+1,c.steps,c.warmup,c.lr);
        r=model.update(views,p.step+1,lr);
        ++p.step; p.samples+=pool.rows.size(); p.targets+=pool.queries.size();
        p.physical+=uint64_t(c.tokens())*c.accum;
    }
    std::cout<<"{\"event\":\""<<(train?"update":"contrast_validation")<<"\",\"step\":"<<p.step<<", \"group\":"<<pool.id
        <<", \"loss\":"<<result.loss<<", \"gap\":"<<result.gap<<", \"samples\":"<<p.samples<<", \"physical\":"<<p.physical
        <<", \"targets\":"<<p.targets<<", \"lr\":"<<lr<<", \"norm\":"<<r.norm<<", \"scale\":"<<r.scale
        <<", \"queries\":"<<pool.queries.size()<<", \"docs\":"<<pool.docs.size()<<", \"pool_rows\":"<<pool.rows.size()<<"}\n";
}

int run(const Options& o) {
    const Config c=load_config(o.cfg);
    std::optional<PairEngine> paired;
    if(!o.pref.empty()) paired.emplace(o.pref,!o.reference.empty());
    const bool reward=o.reward || (paired && paired->spec.rm());
    const bool rank=paired || !o.rank.empty(), pair=paired || o.rank=="pair";
    std::optional<Embedding> e;
    if(!o.embed.empty()) e.emplace(o.embed);
    const Corpus data=Corpus::load(o.data,c,o.score && !o.dump,!o.score && rank,bool(e));
    std::optional<Corpus> train,dev;
    if(!o.train.empty()) {
        train=Corpus::load(o.train,c,false,rank,bool(e));
        require(train->tokenizer==data.tokenizer && train->format==data.format,"incompatible scoring template or tokenizer");
    }
    if(!o.dev.empty()) {
        dev=Corpus::load(o.dev,c,false,rank,bool(e));
        require(data.tokenizer==dev->tokenizer && data.format==dev->format,"incompatible validation template or tokenizer");
        bool active=false;
        for(const Row& row:dev->rows) for(float w:row.weights) active|=w>0;
        require(e || active,"empty validation mask");
    }
    const auto& training=train?*train:data;
    std::optional<TeacherCache> soft;
    if(!o.kd.empty()) soft.emplace(c,training,o.cache,o.teacher,o.kd);
    std::optional<Pools> pools,dev_pools;
    if(e && (!o.score || train)) pools.emplace(c,training);
    if(e && dev) dev_pools.emplace(c,*dev);
    const std::string encoder_id="argo.encoder.v1;pool=last;spec="+o.embed+";tokens="+data.tokenizer+
        ";template="+data.format+";"+c.signature();
    std::optional<Mix> mix; std::optional<Groups> groups,dev_groups;
    if(!o.mix.empty()) mix.emplace(c,training,o.mix);
    if(rank) {
        groups.emplace(c,training,pair);
        if(dev) dev_groups.emplace(c,*dev,pair);
    }
    std::optional<Selection> selection;
    std::optional<Adapter> adapter;
    if(!o.lora.empty()) adapter.emplace(c,o.lora);
    const auto state_id=[&](const std::string& base) {
        std::string id=signature(c,training,base);
        if(soft) id.replace(0,id.find("trainable="),"argo.pt.v2;objective=kd-full-v1;order=cyclic;normalizer=update-mass;kd="
            +o.kd+";teacher="+soft->teacher+";cache="+soft->digest+";");
        if(e) id.replace(0,id.find("trainable="),"argo.pt.v2;objective=info-nce-v1;pool=last;spec="+o.embed+";order=group-id;");
        if(mix || rank) {
            const std::string kind=mix?"mix-balanced-v1;normalizer=update-mass;mix="+o.mix:
                "rank-mean-v1;normalizer=group;rank="+o.rank;
            id.replace(0,id.find("trainable="),"argo.pt.v2;objective="+kind+";order=cyclic;");
        }
        if(paired) id.replace(0,id.find("trainable="),paired->spec.id());
        if(adapter || selection) {
            // Preserve the original signature when only one feature was requested.
            std::string scope;
            if(adapter) scope="adapter=v1:"+o.lora+";";
            if(selection) scope+="trainable=v1:"+selection->bits+";";
            id.replace(id.find("trainable=all;"),14,scope);
        }
        return id;
    };
#ifdef ARGO_PT_CPU
    require(c.tokens()<=1024 && c.vocab<=4096 && c.layers<=4 && c.width<=256 && c.ffn<=1024 && c.accum<=64,
            "CPU oracle accepts tiny synthetic configs only");
#endif
    if(paired) paired->prepare<Model>(c,o.reference,*groups,dev_groups?&*dev_groups:nullptr);
    Model model(c,Enabled{reward?1:e?e->dim:0,adapter?&*adapter:nullptr,bool(soft)});
    if(!o.trainable.empty()) {
        selection.emplace(model.weights(),o.trainable);
        model.trainable(selection->mask);
    }
    std::cout<<std::setprecision(std::numeric_limits<double>::max_digits10);
    Progress p;
    std::string base=o.base,model_id;
    if(adapter) {
        uint64_t zero=0,unused=0;
        const auto file=o.resume.empty()?o.init:o.frozen;
        const auto digest=load_identified(file,adapter->nf4?nf4_id(c):"argo.weights.v1",zero,unused,model.base());
        require(!zero && !unused,"frozen base progress must be zero");
        require(o.resume.empty() || digest==base,"frozen base digest mismatch");
        model.validate_base();
        base=model_id=digest;
        if(!o.adapter.empty()) {
            model_id=load_identified(o.adapter,adapter->id(c,base),zero,unused,model.weights());
            require(!zero && !unused,"adapter progress must be zero");
        }
    }
    if(!o.init.empty() && !adapter) {
        auto spans=model.weights();
        if((e && !o.encoding) || (reward && !o.reward)) {
            require(!spans.empty() && spans.back().name=="pt.projection","expected projection at end");
            spans.pop_back(); // retain deterministic new head on top of the original backbone
        }
        base=load_identified(o.init,o.reward?reward_id(c,data):o.encoding?encoder_id:"argo.weights.v1",p.step,p.samples,spans);
        require(p.step==0 && p.samples==0,"initial weights must have zero progress");
        model_id=base;
    } else if(!o.resume.empty()) {
        model_id=load_identified(o.resume,state_id(base),p.step,p.samples,model.state());
        p=e?pools->recover(c,p.step,p.samples):rank?groups->recover(c,p.step,p.samples):Progress::recover(c,training,p.step,p.samples);
        if(mix) p.targets=mix->targets(c,p.step);
    }
    if(o.dump) {
        std::cout<<"{\"schema\":\"argo.logits.v1\",\"teacher\":\""<<base<<"\",\"backend\":\""<<backend
            <<"\",\"data\":\""<<data.digest<<"\",\"tokenizer\":\""<<data.tokenizer<<"\",\"template\":\""<<data.format
            <<"\",\"mapping\":\""<<kd_mapping(c,data)<<"\",\"seq\":"<<c.seq<<",\"vocab\":"<<c.vocab<<",\"rows\":"<<data.rows.size()<<"}\n";
        for(size_t i=0;i<data.rows.size();) {
            std::vector<const Row*> rows;
            while(i<data.rows.size() && rows.size()<size_t(c.batch)) rows.push_back(&data.rows[i++]);
            Batch b(c,rows); TeacherDump dump(std::cout,b,c.seq); auto view=b.view(); view.sink=&dump; model.score(view);
            require(std::cout.good(),"teacher output error");
        }
    } else if(o.score) {
        if(o.reward) reward_score(model,c,data,o.serial,model_id,std::cout);
        else if(e) encode(model,c,*e,data,o.serial,model_id);
        else score(model,c,data,o.serial,model_id);
    } else {
        require(o.updates<=c.steps-p.step,"updates exceed remaining schedule");
        std::cout<<"{\"event\":\"start\",\"backend\":\""<<backend<<"\",\"base_sha256\":\""<<base
            <<"\",\"data_sha256\":\""<<data.digest<<"\",\"tokenizer\":\""<<data.tokenizer
            <<"\",\"template\":\""<<data.format<<"\",\"seed\":"<<c.seed<<",\"step\":"<<p.step
            <<",\"samples\":"<<p.samples<<",\"physical\":"<<p.physical<<",\"targets\":"<<p.targets
            <<",\"model_bytes\":"<<model.bytes();
        if(paired) std::cout<<",\"objective\":\""<<paired->spec.raw<<"\",\"ref_sha256\":\""<<paired->spec.reference
                           <<"\",\"reference_arena_bytes\":"<<paired->reference_bytes<<",\"reference_pairs\":"<<paired->refs.size();
        if(soft) std::cout<<",\"kd\":\""<<o.kd<<"\",\"cache_sha256\":\""<<soft->digest<<"\",\"teacher_sha256\":\""<<soft->teacher
            <<"\",\"cache_bytes\":"<<soft->bytes<<",\"teacher_chunk_bytes\":"<<size_t(c.chunk)*c.vocab*4;
        if(adapter) {
            size_t bf=0, codes=0,meta=0,factors=0,grad=0,work=0;
            for(const auto& s:model.base()) {
                if(s.name.find(".nf4")!=s.name.npos) {codes+=s.bytes; work=std::max(work,s.bytes*4);}
                else if(s.name.find(".absmax")!=s.name.npos || s.name=="nf4.codebook") meta+=s.bytes;
                else bf+=s.bytes;
            }
            for(auto& s:model.weights()) factors+=s.bytes;
            for(auto& s:model.gradients()) grad+=s.bytes;
            if(!selection) std::cout<<",\"trainable_count\":"<<factors/2<<",\"pem_residual_bytes\":"<<3*(factors/2);
            std::cout<<",\"adapter\":\""<<adapter->spec<<"\""
                     <<",\"base_bf16_bytes\":"<<bf<<",\"codes_bytes\":"<<codes<<",\"nf4_meta_bytes\":"<<meta
                     <<",\"adapter_bytes\":"<<factors
                     <<",\"active_grad_bytes\":"<<grad<<",\"max_matrix_unpack_bf16_bytes\":"<<work;
        }
        if(selection) {
            size_t bytes=0; for(auto g:model.gradients()) bytes+=g.bytes;
            selection->report(std::cout,model.weights(),bytes);
        }
        std::cout<<"}\n";
        for(uint64_t j=0;j<o.updates;++j) {
            if(e) {contrast(model,c,*e,pools->at(p.step),p,true); continue;}
            if(mix) {mix_update(model,c,*mix,p); continue;}
            if(paired) {paired->run(model,c,groups->at(p.step),p,true,std::cout); continue;}
            if(rank) {rank_group(model,c,groups->at(p.step),pair,p,true); continue;}
            const Update batch(c,data,p.samples);
            const float lr=learning_rate(p.step+1,c.steps,c.warmup,c.lr);
            auto views=batch.views();
            std::vector<TeacherCache::Window> windows;
            if(soft) {
                windows.reserve(views.size());
                for(size_t i=0;i<views.size();++i) {
                    windows.emplace_back(*soft,batch.batches[i]); views[i].teacher=&windows.back();
                }
            }
            auto r=model.update(views,p.step+1,lr);
            require(std::isfinite(r.loss) && std::isfinite(r.norm) && std::isfinite(r.scale),"nonfinite update");
            ++p.step; p.samples+=uint64_t(c.batch)*c.accum;
            p.physical+=uint64_t(c.tokens())*c.accum; p.targets+=batch.targets;
            std::cout<<"{\"event\":\"update\",\"step\":"<<p.step<<",\"samples\":"<<p.samples
                <<",\"physical\":"<<p.physical<<",\"targets\":"<<p.targets<<",\"mass\":"<<batch.mass
                <<",\"lr\":"<<lr<<",\"loss\":"<<r.loss<<",\"norm\":"<<r.norm<<",\"scale\":"<<r.scale
                <<",\"forwards\":"<<r.forwards<<",\"backwards\":"<<r.backwards
                <<",\"next_sample_id\":"<<data.rows[p.samples%data.rows.size()].id<<"}\n";
        }
        if(dev_pools) {
            for(const auto& pool:dev_pools->pools) contrast(model,c,*e,pool,p,false);
        } else if(dev_groups && paired) {
            double total=0,gap=0,maxgap=-std::numeric_limits<double>::infinity(),mingap=-maxgap; size_t correct=0,ties=0;
            for(const auto& g:dev_groups->groups) {
                const auto r=paired->run(model,c,g,p,false,std::cout);
                total+=r[0]; gap+=r[1]; correct+=r[1]>0; ties+=r[1]==0;
                mingap=std::min(mingap,r[1]); maxgap=std::max(maxgap,r[1]);
            }
            const auto n=dev_groups->groups.size();
            std::cout<<"{\"event\":\"validation\",\"groups\":"<<n<<",\"loss\":"<<total/n<<",\"mean_gap\":"<<gap/n
                <<",\"min_gap\":"<<mingap<<",\"max_gap\":"<<maxgap<<",\"accuracy\":"<<double(correct)/n<<",\"ties\":"<<ties<<"}\n";
        } else if(dev_groups) {
            double total=0;
            for(auto& g:dev_groups->groups) total+=rank_group(model,c,g,pair,p,false);
            std::cout<<"{\"event\":\"validation\",\"groups\":"<<dev_groups->groups.size()
                <<",\"loss\":"<<total/dev_groups->groups.size()<<"}\n";
        } else if(dev && mix) {
            mix_dev(model,c,*dev,p.step);
        } else if(dev) {
            Metric metric;
            evaluate(model,c,*dev,false,[&](const Batch& b,const Evaluation& e,double){metric.add(b,e);});
            const auto loss=metric.mean();
            std::cout<<"{\"event\":\"validation\",\"step\":"<<p.step<<",\"count\":"<<metric.count
                <<",\"mass\":"<<metric.mass<<",\"loss\":"<<loss<<",\"data_sha256\":\""<<dev->digest<<"\"}\n";
        }
        save_snapshot(o.out,state_id(base),p.step,p.samples,model.state());
        if(!o.weights.empty()) save_snapshot(o.weights,reward?reward_id(c,data):adapter?adapter->id(c,base):e?encoder_id:"argo.weights.v1",0,0,model.weights());
        std::cout<<"{\"event\":\"saved\",\"step\":"<<p.step<<",\"samples\":"<<p.samples<<"}\n";
    }
    std::cout.flush(); require(std::cout.good(),"output stream failed");
    return 0;
}
} // namespace
} // namespace argo::pt

static int run_utf8(int argc,char** argv) {
    try {
        const std::string command=argc>1?argv[1]:"";
        if(command=="generate" || command=="ppo" || command=="grpo") {
            using namespace argo; using namespace argo::pt;
            require(argc>=4,"generate CFG PROMPTS --init WEIGHTS [--sampling greedy|random --temperature T --top-k K --top-p P --limit N --eos ID --seed S]");
            const Config c=load_config(argv[2]); OnlineArgs args(c,argc,argv);
#ifdef ARGO_PT_CPU
            require(c.tokens()<=1024 && c.vocab<=4096 && c.layers<=4 && c.width<=256 && c.ffn<=1024 && c.accum<=64,
                    "CPU oracle accepts tiny synthetic configs only");
#endif
            auto data=Corpus::load(argv[3],c,false,false,false,true);
            if(command!="generate") return train_online<Model>(c,data,args,backend,command=="ppo");
            return generate_command<Model>(c,data,args,backend);
        }
        return argo::pt::run(argo::pt::Options(argc,argv));
    }
    catch(const std::exception& e) { std::cerr<<"argo_pt: "<<e.what()<<"\n"; return 1; }
}
