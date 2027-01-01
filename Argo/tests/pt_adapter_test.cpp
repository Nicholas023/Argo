#include "pt_adapter.hpp"
#include "pt_cpu.hpp"
#include <iostream>
#include <iomanip>
#include <map>
#include <stdexcept>

using namespace argo;
using namespace argo::pt;
using Bytes=std::vector<uint8_t>;
using Vec=std::vector<double>;
using Map=std::map<std::string,Span>;
static Map table(const std::vector<Span>& spans) {
    Map m; for(auto s:spans) if(!m.emplace(s.name,s).second) throw std::runtime_error("duplicate span");
    return m;
}
static Bytes raw(std::vector<Span> spans) {
    Bytes b; for(auto s:spans) { auto p=static_cast<uint8_t*>(s.data); b.insert(b.end(),p,p+s.bytes); }
    return b;
}
static void insist(bool good,const std::string& what) { if(!good) throw std::runtime_error(what); }
static void tail() {
    // 64 zeros, then a full block with both extremes, then a single negative.
    std::vector<uint16_t> v(129,0); v[64]=0x3f80; v[65]=0xbf80; v.back()=0xc000;
    Packed q; q.pack(v.data(),v.size());
    insist(q.codes.size()==65 && q.scales==std::vector<float>({0,1,2}),"tail shape");
    insist(q.codes[32]==0x0f && q.codes[64]==0 && q.bf(128)==0xc000,"low nibble or tail");
    for(size_t i=0;i<32;++i) insist(q.codes[i]==0x77,"zero code");
    auto reject=[](Packed b){try { b.check(129); } catch(const std::invalid_argument&){return;}
        throw std::runtime_error("accepted malformed block");};
    auto p=q; p.codes.back()|=0x10; reject(p); p=q; p.codes[0]=0; reject(p);
    p=q; p.scales[0]=1; reject(p); p=q; p.scales.pop_back(); reject(p);
    p=q; p.scales[1]=-1; reject(p); p=q; p.scales[1]=NAN; reject(p);
}
struct Error {
    size_t n=0,at=0,rat=0; double abs=0,rel=0;
    void add(double a,double b,bool fd=false){
        double x=std::abs(a-b),r=x/std::max(1e-300,std::abs(b));
        insist(std::isfinite(a)&&std::isfinite(b)&&x<=(fd?2e-6+2e-4*std::abs(b):1e-10+1e-9*std::abs(b)),
               "numerical mismatch at "+std::to_string(n)+": "+std::to_string(a)+" vs "+std::to_string(b));
        if(x>abs) {abs=x;at=n;} if(r>rel) {rel=r;rat=n;} ++n;
    }
    void report(const char* name) const {std::cout<<name<<" finite="<<n<<" abs="<<abs<<" @"<<at<<" rel="<<rel<<" @"<<rat<<"\n";}
};
// Independent FP32 -> BF16 round-to-nearest-even via remainder comparison.
static double ref_bf(float f) {
    uint32_t u; std::memcpy(&u,&f,4); unsigned top=u>>16,lo=u&65535;
    if(lo>32768 || (lo==32768 && (top&1))) ++top;
    u=top<<16; std::memcpy(&f,&u,4); return f;
}
static void run(bool nf) {
    Config c; c.vocab=64; c.layers=1; c.width=64; c.heads=c.kv_heads=1;
    c.ffn=32; c.seq=6; c.chunk=5; c.steps=5; c.decay=.2f;
    Adapter spec(c,nf?"nf4:4:8:qkv,out,gate_up,down":"bf16:4:8:qkv,out,gate_up,down");
    CpuDecoder base(c), model(c,{0,&spec});
    auto frozen=table(model.base()); auto dense=base.parameters();
    std::map<std::string,size_t> offset; size_t pos=0;
    for(auto s:base.weights()) {
        auto name=s.name; size_t n=s.bytes/2; offset[name]=pos;
        if(frozen.count(name)) std::memcpy(frozen.at(name).data,s.data,s.bytes);
        else {
            Packed p; p.pack(static_cast<uint16_t*>(s.data),n);
            std::memcpy(frozen.at(name+".nf4").data,p.codes.data(),p.codes.size());
            std::memcpy(frozen.at(name+".absmax").data,p.scales.data(),4*p.scales.size());
            for(size_t j=0;j<n;j+=2) {
                auto byte=p.codes[j/2];
                dense[pos+j]=ref_bf(p.scales[j/64]*nf4_book[byte%16]);
                dense[pos+j+1]=ref_bf(p.scales[j/64]*nf4_book[byte/16]);
            }
        }
        pos+=n;
    }
    model.validate_base(); const auto before=raw(model.base());
    const auto initial=raw(model.weights()); auto spans=model.weights();
    std::vector<uint16_t> ids{1,3,7,6,2,4},labels{3,7,6,2,4,1};
    std::vector<float> coeff{0,.25f,.125f,0,.5f,.125f};
    Micro m{ids.data(),labels.data(),coeff.data()};
    Error forward,dx,df,fd,fdx;
    for(int step=1;step<=3;++step) {
        auto p=model.parameters(),ref=dense; size_t off=p.size()-initial.size()/2;
        for(size_t i=0;i<spans.size();i+=2) {
            const auto name=spans[i].name.substr(0,spans[i].name.size()-2);
            size_t in=spans[i].bytes/8,out=spans[i+1].bytes/8;
            for(size_t j=0;j<in;++j) for(size_t r=0;r<out;++r) {
                double sum=0; for(size_t k=0;k<4;++k) sum+=p[off+k*in+j]*p[off+4*in+r*4+k];
                ref[offset.at(name)+r*in+j]+=2*sum;
            }
            off+=4*(in+out);
        }
        auto expected=base.probe(ref,m), got=model.probe(p,m);
        insist(expected.nll.size()==6 && got.nll.size()==6 && got.dx.size()==384 && expected.dx.size()==384,"probe size");
        if(step==1) insist(dense==ref && got.nll==expected.nll,"nonzero initial delta");
        for(size_t i=0;i<6;++i) forward.add(got.nll[i],expected.nll[i]);
        for(size_t i=0;i<384;++i) dx.add(got.dx[i],expected.dx[i]);
        const double h=1e-5;
        if(step==2) {
            Vec input; for(auto id:ids) input.insert(input.end(),ref.begin()+id*64,ref.begin()+(id+1)*64);
            for(size_t i=0;i<input.size();i+=13) {
                double orig=input[i]; input[i]=orig+h; double hi=base.probe(ref,m,input).loss;
                input[i]=orig-h; double lo=base.probe(ref,m,input).loss; input[i]=orig;
                fdx.add(got.dx[i],(hi-lo)/(2*h),true);
            }
        }
        model.update({m},step,.002f);
        auto gradients=model.gradients(); off=p.size()-initial.size()/2;
        for(size_t i=0;i<spans.size();i+=2) {
            std::string name=spans[i].name.substr(0,spans[i].name.size()-2);
            size_t in=spans[i].bytes/8,out=spans[i+1].bytes/8;
            auto dw=expected.grad.data()+offset.at(name);
            auto ga=static_cast<double*>(gradients[i].data), gb=static_cast<double*>(gradients[i+1].data);
            for(size_t k=0;k<4;++k) {
                for(size_t j=0;j<in;++j) {
                    double g=0; for(size_t r=0;r<out;++r) g+=dw[r*in+j]*p[off+4*in+r*4+k];
                    df.add(ga[k*in+j],2*g);
                }
                for(size_t r=0;r<out;++r) {
                    double g=0; for(size_t j=0;j<in;++j) g+=dw[r*in+j]*p[off+k*in+j];
                    df.add(gb[r*4+k],2*g);
                }
            }
            for(size_t t=i;t<=i+1;++t) {
                size_t n=spans[t].bytes/2; auto g=static_cast<double*>(gradients[t].data);
                double peak=0; for(size_t j=0;j<n;++j) peak=std::max(peak,std::abs(g[j]));
                insist((step==1 && t==i)?peak==0:peak>0,"missing A/B signal: "+spans[t].name);
                if(step==2) for(size_t j=0;j<n;j+=std::max<size_t>(1,n/11)) {
                    double old=p[off+j]; p[off+j]=old+h; double hi=model.weightedLoss(p,{m});
                    p[off+j]=old-h; double lo=model.weightedLoss(p,{m}); p[off+j]=old;
                    fd.add(g[j],(hi-lo)/(2*h),true);
                }
                off+=n;
            }
        }
        insist(raw(model.base())==before && raw(model.weights())!=initial,"frozen base mutated or no update");
    }
    std::cout<<(nf?"nf4":"bf16")<<" stable_bytes="<<before.size()<<" factor_bytes="<<initial.size()<<"\n";
    forward.report("nll"); dx.report("dx"); df.report("dAB"); fd.report("fd_AB"); fdx.report("fd_input");
}
int main() try {
    std::cout<<std::setprecision(17); tail(); run(false); run(true); return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n"; return 1;}
