#pragma once
#include "pt_data.hpp"
#include "snapshot.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <ostream>
#include <utility>

namespace argo::pt {
// Mapping is identity by construction, not a top-k list. Digest names the entire
// ID dictionary, not just its cardinality. Fixed little-endian FP32 for logits.
inline std::string kd_hash(const std::string& s) {return sha256_hex(s.data(),s.size());}
inline std::string kd_mapping(const Config& c,const Corpus& data) {
    return kd_hash("argo.mapping.identity.v1:"+data.tokenizer+":"+std::to_string(c.vocab));
}
inline bool kd_hex(const std::string& s) {
    return s.size()==64 && s!=std::string(64,'0') && s.find_first_not_of("0123456789abcdef")==s.npos;
}

class TeacherCache {
    static constexpr uint64_t header_size=8+16+5*64;
    std::ifstream in;
    const Config& cfg;
    const Corpus& corpus;
    // Offset and a hash per actual target. No dense [dataset,seq,vocab] allocation.
    struct Entry {uint64_t offset; std::string hash;};
    std::vector<size_t> starts;
    std::vector<Entry> index;
    size_t rowbytes;
    std::string take(size_t n) {
        std::string s(n,0); in.read(s.data(),std::streamsize(n));
        require(in.good(),"truncated teacher cache"); return s;
    }
    static uint32_t word(const std::string& s,size_t pos) {
        uint32_t v; std::memcpy(&v,s.data()+pos,sizeof(v)); return v;
    }
    static float parse(const std::string& v) {
        float a=0; auto z=std::from_chars(v.data(),v.data()+v.size(),a);
        require(z.ec==std::errc{} && z.ptr==v.data()+v.size() && std::isfinite(a),"invalid kd hyperparameter");
        return a;
    }
public:
    std::string digest,teacher;
    float t,weight;
    uint64_t bytes;
    TeacherCache(const Config& c,const Corpus& d,const std::string& path,const std::string& source,const std::string& spec)
        :in(std::filesystem::u8path(path),std::ios::binary|std::ios::ate),cfg(c),corpus(d),rowbytes(12+size_t(c.vocab)*4),teacher(source) {
        static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
        auto p=spec.find(':'); require(p!=spec.npos,"kd expects T:lambda");
        t=parse(spec.substr(0,p)); weight=parse(spec.substr(p+1));
        require(t>=.01f && t<=100.f && weight>=0 && weight<=1,"invalid kd hyperparameter");
        require(size_t(c.chunk)*c.vocab<=(1ull<<26),"teacher chunk exceeds host staging budget (256 MiB)");
        require(in.good() && in.tellg()>=std::streamoff(header_size+64),"bad teacher cache size or path");
        bytes=uint64_t(in.tellg()); in.seekg(0);
        auto head=take(header_size);
        require(head.compare(0,8,"ARGOKD01")==0 && word(head,8)==0x01020304 && word(head,12)==uint32_t(c.vocab) &&
                word(head,16)==uint32_t(c.seq) && word(head,20)==d.rows.size(),"teacher schema or shape");
        require(kd_hex(source) && head.substr(24,64)==source,"teacher source mismatch");
        require(head.substr(88,64)==d.tokenizer && head.substr(152,64)==d.format && head.substr(216,64)==d.digest &&
                head.substr(280,64)==kd_mapping(c,d),"teacher data, mapping or tokenizer mismatch");
        uint64_t count=0; for(const auto& r:d.rows) count+=r.tokens.size()-1;
        require(count<=(1ull<<22) && bytes==header_size+count*rowbytes+64,"teacher record count/size mismatch");
        digest=kd_hash(head);
        uint64_t offset=header_size;
        for(const auto& r:d.rows) {
            starts.push_back(index.size());
            for(uint32_t j=1;j<r.tokens.size();++j) {
                auto rec=take(rowbytes);
                require(word(rec,0)==r.id && word(rec,4)==j && word(rec,8)==r.tokens[j],"teacher position or label mismatch");
                for(int k=0;k<c.vocab;++k) {
                    float v; std::memcpy(&v,rec.data()+12+4*k,sizeof(v));
                    require(std::isfinite(v) && std::abs(v)<=1e6f,"nonfinite or excessive teacher logit");
                }
                auto hash=kd_hash(rec); digest=kd_hash(digest+hash);
                index.push_back({offset,std::move(hash)}); offset+=rowbytes;
            }
        }
        require(take(64)==digest && in.peek()==EOF,"teacher cache digest mismatch");
        in.clear();
    }
    void fetch(const Row& row,int pos,float* dst) {
        if(size_t(pos+1)>=row.tokens.size()) {std::fill_n(dst,cfg.vocab,0.f); return;}
        // Rows in a batch are borrowed directly from corpus.rows.
        const auto i=size_t(&row-corpus.rows.data());
        const auto& loc=index.at(starts.at(i)+pos);
        in.seekg(std::streamoff(loc.offset));
        auto s=take(rowbytes);
        require(kd_hash(s)==loc.hash,"teacher cache changed during run");
        std::memcpy(dst,s.data()+12,size_t(cfg.vocab)*4);
    }
    struct Window final : Teacher {
        TeacherCache& source; const Batch& batch;
        Window(TeacherCache& owner,const Batch& b):source(owner),batch(b) {
            temperature=owner.t; lambda=owner.weight;
        }
        void read(int first,int rows,int vocab,float* dst) const override {
            const auto& c=source.cfg;
            require(vocab==c.vocab && rows>0 && first>=0 && first<=c.tokens()-rows && dst,"invalid teacher window");
            for(int j=0;j<rows;++j) {
                size_t lane=(first+j)/c.seq; int pos=(first+j)%c.seq;
                float* out=dst+size_t(j)*vocab;
                if(lane>=batch.rows.size()) std::fill_n(out,vocab,0.f);
                else source.fetch(*batch.rows[lane],pos,out);
            }
        }
    };
};

// Emit only valid predictions. Each line is an unscaled teacher logit row.
struct TeacherDump final : LogitSink {
    std::ostream& os; const Batch& b; int seq;
    TeacherDump(std::ostream& out,const Batch& batch,int len):os(out),b(batch),seq(len) {}
    void accept(int first,int rows,int vocab,const double* values) override {
        for(int j=0;j<rows;++j) {
            size_t lane=(first+j)/seq, pos=1+(first+j)%seq;
            if(lane>=b.rows.size() || pos>=b.rows[lane]->tokens.size()) continue;
            auto& row=*b.rows[lane];
            os<<"["<<row.id<<","<<pos<<","<<row.tokens[pos];
            for(int k=0;k<vocab;++k) {
                double x=values[size_t(j)*vocab+k];
                require(std::isfinite(x) && std::abs(x)<=1e6,"invalid teacher logit"); os<<","<<x;
            }
            os<<"]\n";
        }
    }
};
} // namespace argo::pt
