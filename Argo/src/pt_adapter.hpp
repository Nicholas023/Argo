#pragma once
#include "decoder.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>

namespace argo::pt {
// Row-major W[out,in] += (alpha/rank) B[out,rank] A[rank,in].
// Targets refer to whole packed projections, never to a hidden subset of rows.
struct Adapter {
    int rank=0; float scale=0; bool nf4=false;
    std::set<std::string> targets;
    std::string spec;
    Adapter()=default;
    explicit Adapter(const Config& c,const std::string& text):spec(text) {
        const auto a=text.find(':'), b=text.find(':',a+1), d=text.find(':',b+1);
        if(a==text.npos || b==text.npos || d==text.npos || text.size()>512)
            throw std::invalid_argument("expected bf16|nf4:rank:alpha:targets");
        nf4=text.substr(0,a)=="nf4";
        if(!nf4 && text.substr(0,a)!="bf16") throw std::invalid_argument("unknown base precision");
        const char* s=text.data(); float alpha=0;
        auto r=std::from_chars(s+a+1,s+b,rank);
        auto t=std::from_chars(s+b+1,s+d,alpha);
        if(r.ec!=std::errc{} || r.ptr!=s+b || rank<1 || rank>c.width || rank>1024 ||
           t.ec!=std::errc{} || t.ptr!=s+d || !std::isfinite(alpha) || alpha<=0 || alpha/rank<=0)
            throw std::invalid_argument("invalid adapter rank or alpha");
        scale=alpha/rank;
        for(size_t i=d+1;;) {
            const auto k=text.find(',',i); const auto name=text.substr(i,k-i);
            if((name!="qkv" && name!="out" && name!="gate_up" && name!="down") ||
               !targets.insert(name).second || ((name=="gate_up" || name=="down") && rank>c.ffn))
                throw std::invalid_argument("invalid or repeated adapter target: "+name);
            if(k==text.npos) break;
            i=k+1;
        }
    }
    bool matches(const std::string& name) const {
        return targets.count(name.substr(name.rfind('.')+1))!=0;
    }
    std::string id(const Config& c,const std::string& base) const {
        return "argo.adapter.v1;layout=all-layers:Q-K-V:gate-up;spec="+spec+";base="+base+";"+c.signature();
    }
};
inline std::string nf4_id(const Config& c) {
    return "argo.nf4.v1;block=64;low-first;absmax-f32;round=bf16;"+c.signature();
}
inline bool matrix_name(const std::string& name) {
    auto tail=name.substr(name.rfind('.')+1);
    return tail=="qkv" || tail=="out" || tail=="gate_up" || tail=="down";
}
inline constexpr std::array<float,16> nf4_book={
    -1.f,-.696192801f,-.525073051f,-.394917488f,-.284441382f,-.18477343f,-.091050036f,0.f,
    .07958030f,.160930201f,.246112302f,.337915242f,.440709829f,.562617004f,.722956836f,1.f};
inline float unpack_bf(uint16_t v) {
    uint32_t word=uint32_t(v)<<16; float f; std::memcpy(&f,&word,4); return f;
}
inline uint16_t round_bf(float v) {
    if(!std::isfinite(v)) throw std::invalid_argument("nonfinite BF16 input");
    uint32_t word; std::memcpy(&word,&v,4);
    auto q=uint16_t((word+0x7fff+((word>>16)&1))>>16);
    if((q&0x7f80)==0x7f80) throw std::overflow_error("BF16 overflow");
    return q;
}
inline void check_base_bf(const void* src,size_t bytes) {
    auto b=static_cast<const unsigned char*>(src);
    if(!b || !bytes || bytes%2) throw std::invalid_argument("invalid BF16 base span");
    for(size_t off=0;off<bytes;off+=2) {
        uint16_t v; std::memcpy(&v,b+off,2);
        if((v&0x7f80u)==0x7f80u) throw std::invalid_argument("nonfinite BF16 base");
    }
}
struct Packed {
    std::vector<uint8_t> codes; std::vector<float> scales;
    explicit Packed(size_t n=0):codes((n+1)/2),scales((n+63)/64) {}
    unsigned code(size_t i) const {return (codes[i/2]>>(4*(i%2)))&15;}
    uint16_t bf(size_t i) const {return round_bf(scales[i/64]*nf4_book[code(i)]);}
    void append(std::vector<Span>& out,const std::string& name) {
        out.push_back({name+".nf4",codes.data(),codes.size()});
        out.push_back({name+".absmax",scales.data(),scales.size()*4});
    }
    void check(size_t n) const {
        if(!n || codes.size()!=(n+1)/2 || scales.size()!=(n+63)/64 || (n%2 && codes.back()>=16))
            throw std::invalid_argument("invalid NF4 length or padding");
        for(size_t j=0;j<scales.size();++j) {
            float s=scales[j];
            if(!std::isfinite(s) || std::signbit(s) || unpack_bf(round_bf(s))!=s)
                throw std::invalid_argument("invalid NF4 scale");
            bool peak=false;
            for(size_t i=j*64;i<std::min(n,j*64+64);++i) {
                if(!s && code(i)!=7) throw std::invalid_argument("noncanonical zero block");
                peak|=code(i)==0 || code(i)==15;
            }
            if(s && !peak) throw std::invalid_argument("missing NF4 block maximum");
        }
    }
    void pack(const uint16_t* src,size_t n) {
        if(!src || !n) throw std::invalid_argument("empty NF4 input");
        *this=Packed(n);
        for(size_t i=0;i<n;++i) {
            const float v=unpack_bf(src[i]);
            if(!std::isfinite(v)) throw std::invalid_argument("nonfinite quantization source");
            scales[i/64]=std::max(scales[i/64],std::abs(v));
        }
        for(size_t i=0;i<n;++i) {
            const float scale=scales[i/64];
            const double v=scale ? double(unpack_bf(src[i]))/scale : 0.;
            int best=0;
            for(int k=1;k<16;++k) if(std::abs(v-nf4_book[k])<std::abs(v-nf4_book[best])) best=k;
            codes[i/2]|=uint8_t(best<<(4*(i%2)));
        }
        check(n);
    }
};
} // namespace argo::pt
