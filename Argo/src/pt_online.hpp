#pragma once
#include "pt_generate.hpp"
#include "pt_policy.hpp"
#include "pt_pairs.hpp"
#include <filesystem>
#include <sstream>
#ifndef ARGO_PT_CPU
#include <cuda_runtime_api.h>
#endif

namespace argo::pt {
struct OnlinePlan : PolicyOptions {
    std::string init,resume,out,base,rm,rlvr,reference,weights;
    uint64_t rounds; size_t prompts,replicas; double reward_bound;
    OnlinePlan(OnlineArgs& args,const Config& c,const Corpus& data,bool use_value) {
        check_prompts(data); ppo=use_value;
        require(args.sample.on_policy(),"updates require unfiltered random T=1");
        init=args.pop("--init"); resume=args.pop("--resume"); base=args.pop("--base-sha");
        out=args.pop("--out"); weights=args.pop("--export"); rm=args.pop("--rm"); rlvr=args.pop("--rlvr"); reference=args.pop("--reference");
        rounds=args.number("--rounds",uint64_t{0}); epochs=args.number("--epochs",2);
        group=args.number("--group",ppo?1:2); clip=args.number("--clip",.15);
        entropy=args.number("--entropy",0.); kl=args.number("--kl",0.);
        reward_bound=args.number("--max-reward",1e4);
        if(ppo) {discount=args.number("--discount",.99); lambda=args.number("--gae",.95); value=args.number("--value",.5);}
        else epsilon=args.number("--epsilon",1e-6);
        args.finish(); validate();
        require((kl>0)==!reference.empty(),"--reference required exactly when KL is enabled");
        require(rm.empty()!=rlvr.empty(),"choose exactly one of --rm MODEL or --rlvr KEY");
        require(rounds && !out.empty(),"online requires --rounds COUNT --out STATE");
        require(rlvr.empty() || reward_bound>=1,"RLVR requires --max-reward >= 1");
        require(init.empty()!=resume.empty() && (resume.empty()?base.empty():
            base.size()==64 && base.find_first_not_of("0123456789abcdef")==base.npos),
            "online requires --init or --resume with --base-sha");
        require(reward_bound>0 && reward_bound<=1e10,"invalid reward bound");
        prompts=std::min(data.rows.size(),size_t(c.batch)*c.accum/group); replicas=prompts*group;
        require(prompts && size_t(c.tokens())*c.accum<=(1u<<19),"rollout capacity or staging budget exceeded");
        namespace fs=std::filesystem;
        for(const auto& dest:{out,weights}) if(!dest.empty()) {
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
    std::string signature(const Config& c,const Corpus& data,const OnlineArgs& a,const char* backend,
                          const std::string& reward_hash,const std::string& ref_hash) const {
        std::ostringstream s; s.imbue(std::locale::classic()); s<<std::setprecision(17);
        s<<"argo.online.v1;"<<(ppo?"ppo":"grpo")<<";backend="<<backend<<";base="<<base<<";data="<<data.digest
         <<";tokenizer="<<data.tokenizer<<";template="<<data.format<<";reward="<<reward_hash<<";reference="<<ref_hash
         <<";counter-v1="<<a.seed<<";limit="<<a.sample.limit<<";eos="<<a.sample.eos<<";T=1;k=0;p=1;epochs="<<epochs
         <<";replicas="<<group<<";clip="<<clip<<";sampled_kl="<<kl<<";sampled_entropy="<<entropy
         <<";discount="<<discount<<";gae="<<lambda<<";value="<<value<<";epsilon="<<epsilon<<";"<<c.signature();
        return s.str();
    }
};

// A single ARGOSNP1 commit contains both optimizer states and all dynamic
// counters. Inputs and stateless random stream definitions are signed above.
struct Counters {
    uint64_t round=0,generated=0,updates=0,critics=0,targets=0;
};
class ProgressBlock {
    static_assert(sizeof(Counters)==40,"unexpected padding");
    void* device=nullptr;
public:
    Counters state;
    ProgressBlock() {
#ifdef ARGO_PT_CPU
        device=&state;
#else
        require(cudaMalloc(&device,sizeof(state))==cudaSuccess,"cannot allocate online counters");
#endif
    }
    ~ProgressBlock() {
#ifndef ARGO_PT_CPU
        cudaFree(device);
#endif
    }
    ProgressBlock(const ProgressBlock&)=delete; ProgressBlock& operator=(const ProgressBlock&)=delete;
    template<class Model> std::vector<Span> blocks(Model& actor,Model* critic) {
        auto v=actor.state();
        if(critic) for(auto s:critic->state()) {s.name="critic."+s.name; v.push_back(s);}
        v.push_back({"online.counters.v1",device,sizeof(state)}); return v;
    }
    void sync(bool store) {
#ifndef ARGO_PT_CPU
        const auto error=store?cudaMemcpy(device,&state,sizeof(state),cudaMemcpyHostToDevice):
                               cudaMemcpy(&state,device,sizeof(state),cudaMemcpyDeviceToHost);
        require(error==cudaSuccess,"cannot transfer online state");
#else
        (void)store;
#endif
    }
};

// Recover the exact double log probability used when drawing from BF16
// logits, rather than comparing behavior to an independently rounded FP32 NLL.
struct ReplayLogp final : LogitSink {
    const Config& c; const Batch& b; std::vector<double> logp;
    ReplayLogp(const Config& cfg,const Batch& batch):c(cfg),b(batch),logp(c.tokens(),std::numeric_limits<double>::quiet_NaN()) {}
    void accept(int first,int count,int vocab,const double* z) override {
        require(vocab==c.vocab && first>=0 && first<=c.tokens()-count,"bad action logit shape");
        for(int j=0;j<count;++j) if(b.coefficient[first+j])
            logp[first+j]=token_logp(z+size_t(j)*vocab,vocab,b.labels[first+j]);
    }
    template<class Model> std::vector<double> read(Model& m) {
        auto v=b.view(); v.sink=this; m.score(v); return std::move(logp);
    }
};
inline std::vector<Batch> replay_batches(const Config& c,std::vector<Rollout>& rolls) {
    std::vector<Batch> batches;
    for(int i=0;i<c.accum;++i) {
        std::vector<const Row*> rows;
        for(int j=0;j<c.batch && size_t(i*c.batch+j)<rolls.size();++j) rows.push_back(&rolls[i*c.batch+j].row);
        if(rows.empty()) {
            batches.emplace_back(c,std::vector<const Row*>{&rolls.front().row});
            auto& b=batches.back(); std::fill(b.coefficient.begin(),b.coefficient.end(),0.f); b.rows.clear();
        } else batches.emplace_back(c,rows);
    }
    return batches;
}
template<class Model> GroupStats feedback(const OnlinePlan& o,const Config& c,std::vector<Rollout>& samples,
                                         const std::vector<Batch>& batches,Model* reward,const AnswerKey* key,Model* critic,Model* ref) {
    for(size_t i=0;i<batches.size();++i) {
        const auto& b=batches[i]; if(b.rows.empty()) continue;
        std::vector<double> scores,values,reference;
        if(reward) scores=reward->project(b.view());
        if(critic) values=critic->project(b.view());
        if(ref) reference=ReplayLogp(c,b).read(*ref);
        for(size_t j=0;j<b.rows.size();++j) {
            auto& s=samples[i*c.batch+j]; size_t start=j*c.seq+s.prompt-1, end=start+s.actions.size();
            s.reward=key?double(key->matches(s.row,s.prompt,s.stop=="eos")):scores.at(end);
            require(std::isfinite(s.reward) && std::abs(s.reward)<=o.reward_bound,"unsafe reward, round discarded");
            if(critic) {
                s.values.assign(values.begin()+start,values.begin()+end+1);
                // The verifier judges the whole episode, including a failed timeout.
                if(key) s.values.back()=0;
                gae(s,o);
            }
            if(ref) s.ref.assign(reference.begin()+start,reference.begin()+end);
        }
    }
    return o.ppo?GroupStats{}:relative(samples,o);
}

inline float finite_grad(double g) {
    float f=float(g); require(std::isfinite(f) && (!g || f!=0),"online gradient outside float range"); return f;
}
template<class Model> void optimize(const OnlinePlan& o,const Config& c,const std::vector<Rollout>& samples,
                    const std::vector<Batch>& batches,Model& actor,Model* critic,Counters& counters,int epoch) {
    std::vector<std::vector<float>> policy(c.accum),value(c.accum); std::vector<Micro> pg,vg;
    bool live=false,live_v=false; size_t count=0,clipped=0; double actor_loss=0,value_loss=0,kl=0,entropy=0;
    for(size_t i=0;i<batches.size();++i) {
        const auto& b=batches[i];
        policy[i].resize(c.tokens()); pg.push_back(b.view()); pg.back().coefficient=policy[i].data();
        if(critic) {value[i].resize(c.tokens()); vg.push_back(b.view()); vg.back().projection_grad=value[i].data();}
        if(b.rows.empty()) continue;
        auto logp=ReplayLogp(c,b).read(actor); std::vector<double> est;
        if(critic) est=critic->project(b.view());
        for(size_t j=0;j<b.rows.size();++j) {
            const auto& sample=samples.at(i*c.batch+j); const size_t n=sample.actions.size();
            const double weight=1./(samples.size()*n);
            for(size_t t=0;t<n;++t) {
                const auto idx=j*c.seq+sample.prompt-1+t;
                require(b.coefficient[idx]==1 && sample.actions[t].id==b.labels[idx],"action label mismatch");
                const auto obj=surrogate(logp[idx],sample.actions[t].behavior,o.kl?sample.ref.at(t):0,sample.adv.at(t),o);
                require(epoch || obj.ratio==1.,"stale behavior probability");
                ++count; clipped+=obj.clipped; actor_loss+=weight*obj.policy; kl+=weight*obj.divergence; entropy+=weight*obj.entropy;
                policy[i][idx]=finite_grad(-weight*obj.derivative); live|=policy[i][idx]!=0;
                if(critic) {
                    const double delta=est[idx]-sample.returns.at(t);
                    value_loss+=.5*weight*delta*delta;
                    value[i][idx]=finite_grad(o.value*weight*delta); live_v|=value[i][idx]!=0;
                }
                std::cout<<"{\"event\":\"action\",\"epoch\":"<<epoch<<",\"sequence\":"<<i*c.batch+j<<",\"t\":"<<t
                    <<",\"logp\":"<<logp[idx]<<",\"ratio\":"<<obj.ratio<<",\"clipped\":"<<obj.clipped
                    <<",\"nll_grad\":"<<policy[i][idx]<<",\"position\":"<<idx;
                if(critic) std::cout<<",\"value\":"<<est[idx]<<",\"value_grad\":"<<value[i][idx];
                std::cout<<"}\n";
            }
        }
    }
    const double total=actor_loss+o.kl*kl-o.entropy*entropy;
    require(count && std::isfinite(total) && std::isfinite(value_loss),"invalid round, no commit");
    Result actor_step{},critic_step{};
    // Do not apply PEM momentum, weight decay, or advance either clock on an
    // entirely zero signal. Separate clocks handle flat groups and zero critic loss.
    if(live) {
        ++counters.updates;
        actor_step=actor.update(pg,counters.updates,learning_rate(counters.updates,c.steps,c.warmup,c.lr));
        counters.targets+=count;
    }
    if(live_v) {
        ++counters.critics;
        critic_step=critic->update(vg,counters.critics,learning_rate(counters.critics,c.steps,c.warmup,c.lr));
    }
    std::cout<<"{\"event\":\"epoch\",\"index\":"<<epoch<<",\"loss\":"<<total<<",\"policy_loss\":"<<actor_loss
             <<",\"value_loss\":"<<value_loss<<",\"kl\":"<<kl<<",\"entropy\":"<<entropy
             <<",\"clip_fraction\":"<<double(clipped)/count<<",\"norm\":"<<actor_step.norm<<",\"critic_norm\":"<<critic_step.norm
             <<",\"step\":"<<counters.updates<<",\"critic_step\":"<<counters.critics<<",\"active\":"<<live<<"}\n";
}
inline uint64_t online_budget(const Config& c,const OnlinePlan& o) {
    const uint64_t cap=c.budget?c.budget:(1ull<<30);
    const uint64_t w=c.width,d=c.dim(),q=w+2*c.kv();
    const uint64_t params=w*c.vocab+w+c.layers*(2*w+2*d+q*w+w*w+3*w*c.ffn);
    const uint64_t lower=params*7;
    const uint64_t heads=uint64_t(!o.rm.empty())+o.ppo;
    const uint64_t roles=1+heads+(o.kl>0);
    require(lower<=cap/roles,"online role weights exceed budget before allocation");
#ifdef ARGO_PT_CPU
    const uint64_t planned=roles*(params*13+uint64_t(c.seq)*d*8)+heads*w*13+sizeof(Counters);
    const uint64_t scratch=uint64_t(c.tokens())*8*(c.layers*(24*w+8*c.ffn+2ull*c.seq*c.heads)+c.vocab);
    require(planned+scratch+params*16<=512ull*1024*1024,"online CPU oracle working budget exceeded");
#else
    const uint64_t a=Decoder::planned_bytes(c,Enabled{});
    const uint64_t b=heads?Decoder::planned_bytes(c,Enabled{1}):0;
    const uint64_t planned=(1+(o.kl>0))*a+heads*b+sizeof(Counters);
    size_t free_bytes=0,total=0;
    require(cudaMemGetInfo(&free_bytes,&total)==cudaSuccess && planned+(256ull<<20)<=free_bytes,
            "online role pools exceed available GPU memory with headroom");
#endif
    require(planned<=cap,"online role pools exceed combined budget: "+std::to_string(planned));
    return planned;
}

template<class Model> int train_online(const Config& c,const Corpus& data,OnlineArgs& args,const char* backend,bool ppo) {
    OnlinePlan o(args,c,data,ppo); const auto planned=online_budget(c,o);
    std::unique_ptr<const AnswerKey> key;
    if(!o.rlvr.empty()) key=std::make_unique<AnswerKey>(AnswerKey::load(o.rlvr,data,c,args.sample.limit,args.sample.eos));
    Model actor(c,Enabled{});
    std::unique_ptr<Model> reward,ref,critic;
    if(!key) reward=std::make_unique<Model>(c,Enabled{1});
    if(o.kl>0) ref=std::make_unique<Model>(c,Enabled{});
    if(ppo) critic=std::make_unique<Model>(c,Enabled{1});
    const auto actual=actor.bytes()+(reward?reward->bytes():0)+(ref?ref->bytes():0)+(critic?critic->bytes():0)+sizeof(Counters);
    require(actual==planned,"online planned/actual role byte mismatch: "+std::to_string(actual)+" vs "+std::to_string(planned));
    const auto rm_id=reward?initial(*reward,o.rm,reward_id(c,data)):"";
    const auto ref_id=ref?initial(*ref,o.reference,"argo.weights.v1"):"";
    const auto frozen_roles=[&]() {
        return (reward?tensor_digest(reward->weights()):"")+(ref?tensor_digest(ref->weights()):"");
    };
    const auto frozen=frozen_roles();
    ProgressBlock record; auto& p=record.state; auto spans=record.blocks(actor,critic.get());
    if(!o.init.empty()) {
        o.base=initial(actor,o.init,"argo.weights.v1");
        if(critic) require(initial(*critic,o.init,"argo.weights.v1",true)==o.base,"base changed while initializing critic");
    }
    // Preserve the original reward-model signature byte-for-byte.
    const auto sig=o.signature(c,data,args,backend,key?"rlvr.exact.v1:"+key->digest:rm_id,ref_id);
    if(!o.resume.empty()) {
        uint64_t round=0,cursor=0; load_snapshot(o.resume,sig,round,cursor,spans); record.sync(false);
        require(p.round==round && round<=c.steps/o.epochs && round && cursor==round*o.prompts &&
                p.generated>=round*o.replicas && p.generated<=round*o.replicas*c.seq &&
                p.updates<=round*o.epochs && p.critics<=(ppo?round*o.epochs:0) &&
                p.targets>=p.updates*o.replicas && p.targets<=p.generated*o.epochs,"invalid online round counters");
    }
    require(o.rounds<=c.steps/o.epochs-p.round,"rounds exceed remaining schedule");
    std::cout<<std::setprecision(17)<<"{\"event\":\"online\",\"method\":\""<<(ppo?"ppo":"grpo")<<"\",\"backend\":\""<<backend
             <<"\",\"base_sha256\":\""<<o.base<<"\",\"reward_sha256\":\""<<rm_id<<"\"";
    if(key) std::cout<<",\"rlvr_sha256\":\""<<key->digest<<"\",\"termination\":\""<<(key->fixed?"fixed":"eos")<<"\"";
    std::cout<<",\"reference_sha256\":\""<<ref_id
             <<"\",\"data_sha256\":\""<<data.digest<<"\",\"seed\":"<<args.seed<<",\"model_bytes\":"<<actual
             <<",\"round\":"<<p.round<<",\"step\":"<<p.updates<<",\"critic_step\":"<<p.critics<<",\"targets\":"<<p.targets
             <<",\"samples\":"<<p.round*o.replicas<<",\"generated\":"<<p.generated<<"}\n";
    for(uint64_t pass=0;pass<o.rounds;++pass) {
        const auto hash=tensor_digest(actor.weights());
        const auto critic_old=critic?tensor_digest(critic->weights()):"";
        std::vector<Rollout> samples; samples.reserve(o.replicas);
        auto prompt=[&](size_t k)->const Row& {return data.rows[(p.round*o.prompts+k/o.group)%data.rows.size()];};
        for(size_t k=0;k<o.replicas;++k) samples.emplace_back(prompt(k),p.round,uint32_t(k%o.group),args.seed,hash);
        const auto start=Clock::now(); size_t n=generate(actor,c,args.sample,samples); const auto seconds=elapsed(start);
        for(size_t k=0;k<o.replicas;++k) samples[k].validate(args.sample,prompt(k),p.round,uint32_t(k%o.group),args.seed,hash,c.seq);
        auto batches=replay_batches(c,samples);
        auto stats=feedback(o,c,samples,batches,reward.get(),key.get(),critic.get(),ref.get());
        double mean=0; size_t used=0,correct=0;
        for(const auto& s:samples) {
            trace(std::cout,s); mean+=s.reward/o.replicas; used+=s.row.tokens.size();
            if(key && s.reward==1) ++correct;
        }
        require(tensor_digest(actor.weights())==hash,"stale rollout weights");
        RoundLease lease(p.round,hash,o.epochs); const auto opt_start=Clock::now();
        for(int epoch=0;epoch<o.epochs;++epoch) {
            lease.claim(p.round,samples.front().policy,epoch);
            optimize(o,c,samples,batches,actor,critic.get(),p,epoch);
        }
        const double opt_seconds=elapsed(opt_start);
        require(lease.complete(),"incomplete online round");
        ++p.round; p.generated+=n; const auto now=tensor_digest(actor.weights());
        std::cout<<"{\"event\":\"round\",\"round\":"<<p.round<<",\"before\":\""<<hash<<"\",\"after\":\""<<now
                 <<"\",\"critic_before\":\""<<critic_old<<"\",\"critic_after\":\""<<(critic?tensor_digest(critic->weights()):"")
                 <<"\",\"step\":"<<p.updates<<",\"critic_step\":"<<p.critics<<",\"targets\":"<<p.targets
                 <<",\"samples\":"<<p.round*o.replicas<<",\"cursor\":"<<p.round*o.prompts<<",\"generated\":"<<p.generated
                 <<",\"physical\":"<<uint64_t(c.tokens())*c.accum*p.updates<<",\"mean_reward\":"<<mean;
        if(key) std::cout<<",\"correct\":"<<correct<<",\"attempts\":"<<o.replicas;
        if(!ppo) std::cout<<",\"group_variance\":"<<stats.variance<<",\"flat_fraction\":"<<stats.flat;
        std::cout<<"}\n";
        std::cout<<"{\"event\":\"timing\",\"round\":"<<p.round<<",\"actions\":"<<n<<",\"generated_per_s\":"<<n/seconds
                 <<",\"sampling_s\":"<<seconds<<",\"optimization_s\":"<<opt_seconds
                 <<",\"padding_fraction\":"<<1.-double(used)/(size_t(c.tokens())*c.accum)<<"}\n";
        std::cout.flush(); require(std::cout.good(),"online output failed");
    }
    require(frozen_roles()==frozen,"frozen role changed");
    record.sync(true); save_snapshot(o.out,sig,p.round,p.round*o.prompts,spans);
    if(!o.weights.empty()) save_snapshot(o.weights,"argo.weights.v1",0,0,actor.weights());
    std::cout<<"{\"event\":\"saved\",\"round\":"<<p.round<<"}\n";
    std::cout.flush(); require(std::cout.good(),"online save notification failed"); return 0;
}
} // namespace argo::pt
