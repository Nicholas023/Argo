#include "pt_data.hpp"
#include "snapshot.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <set>

namespace argo::pt {
namespace {
struct Reader {
    const unsigned char *p,*end;
    const unsigned char* take(size_t n) {
        require(n<=size_t(end-p),"truncated post-training field");
        auto start=p; p+=n; return start;
    }
    uint32_t u32() {
        auto v=take(4);
        return uint32_t(v[0]) | uint32_t(v[1])<<8 | uint32_t(v[2])<<16 | uint32_t(v[3])<<24;
    }
    uint16_t u16() { auto v=take(2); return uint16_t(v[0]+256*v[1]); }
    float weight() {
        static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
        uint32_t bits=u32(); float f; std::memcpy(&f,&bits,sizeof(f));
        require(std::isfinite(f) && f>=0,"negative or nonfinite supervision weight");
        return f;
    }
    std::string hex() {
        const char* digits="0123456789abcdef"; std::string s;
        for(int j=0;j<32;++j) { auto b=*take(1); s+=digits[b>>4]; s+=digits[b&15]; }
        return s;
    }
};
}

Corpus Corpus::load(const std::string& path,const Config& c,bool scoring,bool ranking,bool vector_task,bool prompts) {
    std::ifstream in(std::filesystem::u8path(path),std::ios::binary|std::ios::ate);
    require(bool(in),"cannot open corpus: "+path);
    const std::streamoff n=in.tellg();
    require(n>=120 && n<=std::streamoff(1)<<30,"corpus size outside [120 B,1 GiB]");
    std::vector<unsigned char> bytes(static_cast<size_t>(n));
    in.seekg(0); in.read(reinterpret_cast<char*>(bytes.data()),n);
    require(in.good() && in.peek()==EOF,"corpus length changed during read");
    Reader r{bytes.data(),bytes.data()+n-32}, tail{r.end,r.end+32};
    Corpus data; data.digest=tail.hex();
    require(data.digest==sha256_hex(bytes.data(),bytes.size()-32),"corpus SHA-256 mismatch");
    require(std::memcmp(r.take(8),"ARGOPT01",8)==0 && r.u32()==0x01020304,"unknown schema or byte order");
    require(r.u32()==uint32_t(c.vocab) && r.u32()==uint32_t(c.seq),"corpus shape mismatch");
    uint32_t count=r.u32(); data.tokenizer=r.hex(); data.format=r.hex();
    require(data.tokenizer!=std::string(64,'0') && data.format!=std::string(64,'0'),"missing data contract digest");
    require(count && count<=size_t(r.end-r.p)/(prompts?26:32) && count<=4000000,"invalid sample count");
    std::set<uint32_t> seen; std::set<std::pair<uint32_t,uint32_t>> keys;
    for(uint32_t i=0;i<count;++i) {
        Row row{r.u32(),r.u32(),r.u32(),r.u32()};
        require(seen.insert(row.id).second,"duplicate sample id");
        require(prompts?row.task==11:vector_task?(scoring?row.task==10:row.task>=7 && row.task<=9):ranking?(row.task>=4 && row.task<=6):scoring?row.task==3:(row.task==1 || row.task==2),"incompatible task id");
        if(!vector_task && (scoring || ranking)) require(keys.emplace(row.group,row.candidate).second,"duplicate candidate index in group");
        const size_t length=r.u32();
        require(length>=(prompts?1:2) && length<=size_t(c.seq) && length<=size_t(r.end-r.p)/6,"invalid record length");
        for(size_t j=0;j<length;++j) {
            auto id=r.u16(); require(id<c.vocab,"token outside vocabulary"); row.tokens.push_back(id);
        }
        unsigned runs=0; bool active=false;
        for(size_t j=0;j<length;++j) {
            float w=r.weight(); require(j || w==0,"first token has no causal predictor");
            if(scoring || ranking) require(w==0 || w==1,"nonbinary candidate mask");
            if(w>0 && !active) ++runs;
            active=w>0; row.weights.push_back(w);
        }
        if(prompts) require(!runs && !row.candidate && length<size_t(c.seq),"invalid prompt mask, candidate or capacity");
        else if(vector_task) require(runs==0,"vector task does not accept token labels");
        else if(row.task!=1) require(runs==1,"expected one nonempty contiguous target");
        data.rows.push_back(std::move(row));
    }
    require(r.p==r.end,"trailing corpus bytes");
    return data;
}

AnswerKey AnswerKey::load(const std::string& path,const Corpus& data,const Config& c,int limit,int eos) {
    std::ifstream in(std::filesystem::u8path(path),std::ios::binary|std::ios::ate);
    require(bool(in),"cannot open RLVR key: "+path);
    const std::streamoff n=in.tellg();
    require(n>=88 && n<=(std::streamoff(1)<<27),"invalid RLVR key size");
    std::vector<unsigned char> bytes(static_cast<size_t>(n));
    in.seekg(0); in.read(reinterpret_cast<char*>(bytes.data()),n);
    require(in.good() && in.peek()==EOF,"RLVR key changed during read");
    Reader r{bytes.data(),bytes.data()+n-32}, tail{r.end,r.end+32};
    AnswerKey key; key.digest=tail.hex();
    require(key.digest==sha256_hex(bytes.data(),bytes.size()-32),"RLVR SHA-256 mismatch");
    require(std::memcmp(r.take(8),"ARGOVR01",8)==0 && r.u32()==data.rows.size(),"RLVR schema or count mismatch");
    require(r.u32()==uint32_t(eos) && r.u32()==uint32_t(limit),"RLVR --eos or --limit mismatch");
    const auto mode=r.u32(); require(mode<=1,"invalid RLVR termination mode");
    key.fixed=mode==1;
    // The corpus hash covers the tokenizer, template, shape, order, IDs and exact prompts.
    require(r.hex()==data.digest,"RLVR prompt digest mismatch");
    size_t total=0;
    for(const auto& row:data.rows) {
        require(r.u32()==row.id,"RLVR sample id mismatch");
        const auto count=r.u32(); total+=count;
        require(count && count<=256 && total<=2000000,"invalid RLVR answer count");
        auto& choices=key.answers[row.id]; choices.reserve(count);
        const size_t room=size_t(c.seq)-row.tokens.size();
        for(uint32_t i=0;i<count;++i) {
            const size_t len=r.u32();
            require(len && (key.fixed ? len==size_t(limit) && len<=room : len<size_t(limit) && len<room),
                    "unreachable RLVR answer");
            Tokens answer(len);
            for(auto& token:answer) {
                token=r.u16();
                require(token<c.vocab && token!=eos,"invalid RLVR answer token");
            }
            require(choices.empty() || choices.back()<answer,"duplicate or unsorted RLVR answers");
            choices.push_back(std::move(answer));
        }
    }
    require(r.p==r.end,"trailing RLVR bytes");
    return key;
}

bool AnswerKey::matches(const Row& generated,size_t prompt,bool ended_eos) const {
    // Called only after Rollout::validate: fixed-width jobs have enough room for the
    // full limit, so a context stop there is a complete answer, not a prefix.
    if(ended_eos==fixed || generated.tokens.size()<=prompt+size_t(ended_eos)) return false;
    const auto& choices=answers.at(generated.id);
    const Tokens response(generated.tokens.begin()+prompt,generated.tokens.end()-size_t(ended_eos));
    return std::binary_search(choices.begin(),choices.end(),response);
}

Batch::Batch(const Config& c,const std::vector<const Row*>& records):
    input(c.tokens()),labels(c.tokens()),coefficient(c.tokens()),rows(records) {
    require(!rows.empty() && rows.size()<=size_t(c.batch),"invalid batch size");
    for(size_t i=0;i<rows.size();++i) {
        require(rows[i]!=nullptr,"null record");
        const Row& row=*rows[i]; const auto len=row.tokens.size();
        require(len>=(row.task==11?1:2) && len<=size_t(c.seq) && row.weights.size()==len && row.weights[0]==0,"invalid sample");
        size_t first=i*c.seq;
        for(size_t j=0;j<len;++j) {
            require(row.tokens[j]<c.vocab,"invalid token");
            input[first+j]=row.tokens[j];
            if(!j) continue;
            float w=row.weights[j]; require(std::isfinite(w) && w>=0,"invalid target weight");
            labels[first+j-1]=row.tokens[j]; coefficient[first+j-1]=w;
            targets+=w>0; mass+=w;
        }
    }
}

void Metric::add(const Batch& b,const Evaluation& e) {
    require(e.nll.size()==b.coefficient.size(),"invalid NLL vector");
    for(size_t i=0;i<e.nll.size();++i) {
        require(std::isfinite(e.nll[i]),"nonfinite validation loss");
        numerator+=double(b.coefficient[i])*e.nll[i];
    }
    mass+=b.mass; count+=b.targets;
}
double Metric::mean() const {
    require(mass>0 && std::isfinite(numerator),"empty or nonfinite validation"); return numerator/mass;
}

Update::Update(const Config& c,const Corpus& data,uint64_t cursor) {
    require(!data.rows.empty(),"empty training corpus");
    const uint64_t count=uint64_t(c.accum)*c.batch;
    require(cursor<=UINT64_MAX-count,"sample cursor overflow");
    for(int a=0;a<c.accum;++a) {
        std::vector<const Row*> records;
        for(int i=0;i<c.batch;++i) records.push_back(&data.rows[cursor++%data.rows.size()]);
        batches.emplace_back(c,records);
        mass+=batches.back().mass; targets+=batches.back().targets;
    }
    require(mass>0 && std::isfinite(mass),"zero or invalid update weight");
    for(auto& batch:batches) for(float& w:batch.coefficient) {
        float scaled=float(double(w)/mass);
        require(!w || scaled>0,"normalized coefficient underflow"); w=scaled;
    }
}
std::vector<Micro> Update::views() const {
    std::vector<Micro> out; for(const auto& b:batches) out.push_back(b.view()); return out;
}

// Fixed cyclic order is stateless. Derive the exact three counters, including
// uneven masks and wraparound, without replaying any optimization steps.
Progress Progress::recover(const Config& c,const Corpus& data,uint64_t step,uint64_t samples) {
    require(!data.rows.empty() && step<=c.steps && samples==step*c.accum*c.batch,"step/sample cursor mismatch");
    const size_t n=data.rows.size(); uint64_t targets=0;
    for(size_t i=0;i<n;++i) {
        auto& w=data.rows[i].weights;
        uint64_t nt=std::count_if(w.begin(),w.end(),[](float x){return x>0;});
        targets+=nt*(samples/n+uint64_t(i<samples%n));
    }
    return {step,samples,samples*c.seq,targets};
}
} // namespace argo::pt
