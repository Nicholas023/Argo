#include "pt_cpu.hpp"
#include "pt_select.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <iomanip>
#include <map>

using namespace argo;
using namespace argo::pt;
using Dump=std::map<std::string,std::vector<uint8_t>>;
static Dump copy_state(CpuDecoder& m) {
    Dump out;
    for(auto s:m.state()) {
        auto a=static_cast<uint8_t*>(s.data);
        out[s.name]={a,a+s.bytes};
    }
    return out;
}

static void check() {
    Config c; c.layers=3; c.heads=c.kv_heads=1; c.width=64; c.vocab=64;
    c.ffn=32; c.seq=8; c.steps=5; c.chunk=5; c.clip=.01f; c.decay=.2f;
    CpuDecoder full(c),partial(c);
    std::vector<uint16_t> ids{1,3,4,19,5,8,11,7}, labels{3,4,19,5,8,11,7,2};
    std::vector<float> coeff{0,0,.25f,0,.25f,.125f,.125f,.25f};
    std::vector<Micro> batch{{ids.data(),labels.data(),coeff.data()}};
    // Produce live nonzero state before freezing; zero-initialized fixtures are insufficient.
    for(auto* model:{&partial,&full}) model->update(batch,1,.002f);
    const auto before=copy_state(partial);
    require(copy_state(full)==before,"different baselines");
    for(auto name:{"layer.1.down.pem","layer.1.down.residual"}) {
        const auto& buf=before.at(name);
        require(std::any_of(buf.begin(),buf.end(),[](uint8_t v){return v!=0;}),"inactive state fixture");
    }
    const auto weights=partial.weights();
    Selection sel(weights,"layer.0.qkv,layer.2.down,!layer.1.*");
    partial.trainable(sel.mask);
    auto p=partial.parameters();
    const auto all=full.update(batch,2,.002f),actual=partial.update(batch,2,.002f);
    const auto ga=full.gradients(), gb=partial.gradients();
    double sq=0,peak=0,grad=0; size_t where=0,offset=0;
    for(size_t i=0;i<weights.size();++i) {
        const auto g=static_cast<const double*>(ga[i].data);
        if(sel.mask[i]) {
            require(!std::memcmp(g,gb[i].data,ga[i].bytes),"upstream gradient mismatch");
            for(size_t j=0;j<ga[i].bytes/sizeof(double);++j) {
                sq+=g[j]*g[j];
                if(weights[i].name=="layer.0.qkv" && std::abs(g[j])>peak) {
                    peak=std::abs(g[j]); grad=g[j]; where=offset+j;
                }
            }
        }
        offset+=weights[i].bytes/2;
    }
    require(peak>1.e-6 && all.norm>actual.norm && actual.scale<1 && all.scale<actual.scale,"bad freeze norm fixture");
    require(actual.norm==float(std::sqrt(sq)) && actual.scale==float(c.clip/std::sqrt(sq)),"freeze clip mismatch");
    const double h=1e-6; p[where]+=h; const double plus=partial.weightedLoss(p,batch);
    p[where]-=2*h; const double minus=partial.weightedLoss(p,batch);
    const double fd=(plus-minus)/(2*h),err=std::abs(fd-grad);
    require(err<=2e-6+2e-4*std::abs(fd),"frozen layer blocked upstream derivative");
    for(unsigned i=3;i<=5;++i) partial.update(batch,i,.002f);
    const auto after=copy_state(partial); size_t stable=0;
    for(size_t i=0;i<weights.size();++i) {
        for(auto suffix:{"",".pem",".residual"}) {
            const auto key=weights[i].name+suffix;
            require((after.at(key)!=before.at(key))==bool(sel.mask[i]),"bad state change: "+key);
            if(!sel.mask[i]) stable+=after.at(key).size();
        }
    }
    std::cout<<std::setprecision(17)<<"stable_bytes="<<stable<<" active="<<sel.active<<" norm="<<actual.norm
             <<" all_norm="<<all.norm<<" clip_scale="<<actual.scale<<" upstream_index="<<where
             <<" max_abs="<<err<<" max_rel="<<err/std::abs(fd)<<"\n";
}

int main() {
    try {check(); return 0;}
    catch(const std::exception& ex) {std::cerr<<ex.what()<<"\n"; return 1;}
}
