#pragma once
#include <cmath>
#include <stdexcept>
#include <string>

namespace argo::pt {
// Derivatives are with respect to *sums* of conditional response logp.
// Length reduction, when required, is differentiated here, not in replay.
struct PairLoss {double loss,plus,minus,supervised,preference;};
inline double pair_softplus(double x) {
    return (x>0?x:0.)+std::log1p(std::exp(-std::abs(x)));
}
inline double pair_sigmoid(double x) {
    const double t=std::exp(-std::abs(x));
    return (x>=0?1.:t)/(1.+t);
}
inline double log_odds(double x) {
    if(!(x<0)) throw std::invalid_argument("ORPO requires strictly negative mean logp");
    return x-(x<-.6931471805599453?std::log1p(-std::exp(x)):std::log(-std::expm1(x)));
}
inline PairLoss preference(const std::string& method,double pos,double neg,int npos,int nneg,
                           double strength,double gamma=0,double ref_pos=0,double ref_neg=0) {
    const bool dpo=method=="dpo", sim=method=="simpo", orpo=method=="orpo";
    if(!(dpo||sim||orpo) || npos<=0 || nneg<=0 || !(orpo?strength>=0:strength>0) ||
       !std::isfinite(strength) || !std::isfinite(gamma) || (!sim && gamma!=0) ||
       !std::isfinite(pos) || !std::isfinite(neg) || pos>0 || neg>0 ||
       !std::isfinite(ref_pos) || !std::isfinite(ref_neg) || ref_pos>0 || ref_neg>0 ||
       (!dpo && (ref_pos!=0 || ref_neg!=0))) throw std::invalid_argument("invalid preference inputs");
    const double u=pos/npos,v=neg/nneg;
    PairLoss out{};
    if(orpo) {
        const double x=log_odds(v)-log_odds(u);
        const double slope=strength*pair_sigmoid(x);
        out.supervised=-u; out.preference=pair_softplus(x);
        out.loss=out.supervised+strength*out.preference;
        out.plus=(-1-slope/(-std::expm1(u)))/npos;
        out.minus=slope/(-std::expm1(v))/nneg;
    } else {
        const double x=dpo ? -strength*((pos-neg)-(ref_pos-ref_neg)) : gamma-strength*(u-v);
        const double slope=strength*pair_sigmoid(x);
        out.loss=out.preference=pair_softplus(x);
        out.plus=-slope/(sim?npos:1); out.minus=slope/(sim?nneg:1);
    }
    if(!std::isfinite(out.loss) || !std::isfinite(out.plus) || !std::isfinite(out.minus))
        throw std::overflow_error("nonfinite preference objective");
    return out;
}
inline PairLoss bradley_terry(double chosen,double rejected) {
    const double delta=rejected-chosen;
    if(!std::isfinite(delta)) throw std::invalid_argument("nonfinite reward gap");
    const double slope=pair_sigmoid(delta),loss=pair_softplus(delta);
    return {loss,-slope,slope,0,loss};
}
} // namespace argo::pt
