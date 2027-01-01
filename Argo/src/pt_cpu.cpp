#include "pt_cpu.hpp"
#include "pt_adapter.hpp"
#include "pt_kd_math.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace argo::pt {
namespace {

constexpr size_t kMaxBf16Code = 0x7f7fu;

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) return static_cast<uint16_t>((u >> 16) | 0x0040u);
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7fffu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

float bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0;
    std::memcpy(&f, &u, 4);
    return f;
}

uint32_t float_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

float bits_float(uint32_t u) {
    float f = 0;
    std::memcpy(&f, &u, 4);
    return f;
}

// PEM16 helpers mirrored from PEM16/src/optim.cu: 15-bit fine grid residual and
// counter-based stochastic rounding. The state layout is identical to native.
float pem_restore(uint16_t w, int8_t r) {
    const int raw = static_cast<int>(w);
    const int mag = ((raw & 0x7fff) << 8) + ((raw & 0x8000) ? -static_cast<int>(r) : static_cast<int>(r));
    const uint32_t bits = (static_cast<uint32_t>(raw & 0x8000) << 16) | (static_cast<uint32_t>(mag) << 8);
    return bits_float(bits);
}

void pem_store(float x, uint32_t rand_bits, uint16_t& w, int8_t& r) {
    const uint32_t bits = float_bits(x);
    const int sign = static_cast<int>(bits >> 31);
    const uint32_t mag = std::min(bits & 0x7fffffffu, 0x7f7f0000u);
    const int fine = static_cast<int>((mag + (rand_bits & 255u)) >> 8);
    const int base = (fine + 128 - sign) >> 8;
    const int delta = fine - (base << 8);
    r = static_cast<int8_t>(sign ? -delta : delta);
    w = static_cast<uint16_t>((sign << 15) | base);
}

uint32_t pem_mix(uint32_t x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

uint32_t pem_encode_scale(float s, uint32_t rand_bits) {
    const uint32_t bits = float_bits(s);
    const int rounded = static_cast<int>((bits + (rand_bits & 0xfffffu)) >> 20) - ((127 - 30) << 3);
    return static_cast<uint32_t>(std::max(0, std::min(255, rounded)));
}

struct PemKey { uint32_t x, y; };

PemKey pem_key(uint64_t seed, uint64_t step) {
    uint64_t k = seed + step * 0x9e3779b97f4a7c15ULL;
    k = (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9ULL;
    k = (k ^ (k >> 27)) * 0x94d049bb133111ebULL;
    k ^= k >> 31;
    return {static_cast<uint32_t>(k >> 32) | 1u, static_cast<uint32_t>(k)};
}

double rms_scale(const double* x, int n, double eps) {
    double ss = 0;
    for (int i = 0; i < n; ++i) ss += x[i] * x[i];
    return 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
}

double sigmoid_of(double x) {
    if (x >= 0) return 1.0 / (1.0 + std::exp(-x));
    const double e = std::exp(x);
    return e / (1.0 + e);
}

} // namespace

struct CpuDecoder::Impl {
    struct Param {
        std::string name;
        size_t offset = 0, count = 0;
        int out = 0, in = 0;
        float sigma = 0.f;
        bool matrix = false;
    };
    struct LayerTape {
        std::vector<double> xin, a, qpre, kpre, qrot, krot, v, probs, zatt;
        std::vector<double> skip, tnorm, gate, up, act, y;
    };

    Config c_;
    int tokens_ = 0, width_ = 0, heads_ = 0, kv_heads_ = 0, dim_ = 0, ffn_ = 0, vocab_ = 0;
    int kv_ = 0, group_ = 0, seq_ = 0;
    std::vector<Param> params_;
    std::vector<uint8_t> active;
    size_t total_ = 0;
    std::vector<uint16_t> weights_, pem_;
    std::vector<int8_t> residual_;
    std::vector<double> grad_;
    std::vector<double> cos_table_, sin_table_;
    std::vector<Span> weight_spans_, state_spans_, grad_spans_;
    size_t bytes_ = 0;

    Adapter adapter;
    size_t first_train=0, base_count=0;
    std::vector<Packed> packed;
    std::array<float,16> book=nf4_book;
    std::vector<size_t> factors;
    std::vector<Span> base_spans;
    void build_factors() {
        if(!adapter.rank) return;
        if(projection_) throw std::invalid_argument("adapter and projection are exclusive");
        first_train=params_.size(); base_count=total_;
        packed.resize(first_train); factors.resize(first_train);
        for(size_t i=0;i<first_train;++i) {
            const auto m=params_[i];
            if(adapter.nf4 && matrix_name(m.name)) packed[i]=Packed(m.count);
            if(!adapter.matches(m.name)) continue;
            factors[i]=params_.size();
            add_param(m.name+".A",adapter.rank,m.in,.02f);
            add_param(m.name+".B",m.out,adapter.rank,0.f);
        }
    }
    void validate_base() const {
        for(const auto& s:base_spans) if(!adapter.nf4 || (s.name.find(".nf4")==s.name.npos &&
            s.name.find(".absmax")==s.name.npos && s.name!="nf4.codebook")) check_base_bf(s.data,s.bytes);
        if(adapter.nf4) {
            if(std::memcmp(book.data(),nf4_book.data(),sizeof(book))) throw std::invalid_argument("invalid NF4 codebook");
            for(size_t i=0;i<first_train;++i) if(!packed[i].codes.empty()) packed[i].check(params_[i].count);
        }
    }
    // Tiny host oracle only. Expand at most one layer, in double, for the
    // explicit W + sBA reference. Frozen matrix slots are absent under NF4.
    struct LayerMatrices {
        const Impl& m; const std::vector<double>& p; size_t start;
        std::array<std::vector<double>,8> w,g;
        LayerMatrices(const Impl& model,const std::vector<double>& flat,int layer):
            m(model),p(flat),start(1+8*layer) {}
        const double* weight(int field) {
            const size_t i=start+field; const auto& q=m.params_[i];
            const double* src=p.data()+q.offset;
            if(!m.adapter.rank || (!m.adapter.nf4 && !m.factors[i])) return src;
            auto& v=w[field]; v.resize(q.count);
            for(size_t j=0;j<q.count;++j) v[j]=m.adapter.nf4 ? unpack_bf(m.packed[i].bf(j)) : src[j];
            const size_t index=m.factors[i];
            if(index) {
                auto a=p.data()+m.params_[index].offset,b=p.data()+m.params_[index+1].offset;
                for(int r=0;r<q.out;++r) for(int k=0;k<m.adapter.rank;++k) {
                    const double z=m.adapter.scale*b[r*m.adapter.rank+k];
                    for(int j=0;j<q.in;++j) v[size_t(r)*q.in+j]+=z*a[k*q.in+j];
                }
            }
            return v.data();
        }
        double* gradient(int field,double* grad) {
            const auto& q=m.params_[start+field];
            if(!m.adapter.rank) return grad+q.offset;
            g[field].assign(q.count,0.); return g[field].data();
        }
        void contract(double* grad) const {
            if(!m.adapter.rank) return;
            for(int field:{1,4,6,7}) {
                const auto& q=m.params_[start+field]; const auto index=m.factors[start+field];
                if(!index) continue;
                const size_t a=m.params_[index].offset,b=m.params_[index+1].offset;
                for(int r=0;r<q.out;++r) for(int k=0;k<m.adapter.rank;++k) {
                    const size_t v=b+r*m.adapter.rank+k; double db=0;
                    for(int j=0;j<q.in;++j) {
                        const auto u=a+k*q.in+j;
                        const auto dw=m.adapter.scale*g[field][size_t(r)*q.in+j];
                        grad[u]+=dw*p[v]; db+=dw*p[u];
                    }
                    grad[v]+=db;
                }
            }
        }
    };
    int projection_;
    bool distilled=false;
    explicit Impl(const Config& c,int dim,const Adapter* spec) : c_(c),adapter(spec?*spec:Adapter{}),projection_(dim) {
        if (dim<0 || dim>4096) throw std::invalid_argument("invalid projection width");
        c_.validate();
        tokens_ = c_.tokens(); width_ = c_.width; heads_ = c_.heads; kv_heads_ = c_.kv_heads;
        dim_ = c_.dim(); ffn_ = c_.ffn; vocab_ = c_.vocab; seq_ = c_.seq;
        kv_ = dim_ * kv_heads_; group_ = heads_ / kv_heads_;
        build_params(); build_factors();
        weights_.assign(total_, 0);
        pem_.assign(total_-base_count, 0);
        residual_.assign(total_-base_count, 0);
        grad_.assign(total_, 0.0);
        init_parameters();
        build_rotary();
        build_spans();
        bytes_ = weights_.size() * 2 + pem_.size() * 2 + residual_.size() + grad_.size() * sizeof(double)
               + (cos_table_.size() + sin_table_.size()) * sizeof(double);
        if(adapter.nf4) {
            bytes_+=sizeof(book);
            for(const auto& q:packed) bytes_+=q.codes.size()+4*q.scales.size();
        }
    }

    void add_param(const std::string& name, int out, int in, float sigma) {
        Param p;
        p.name = name; p.offset = total_; p.count = static_cast<size_t>(out) * static_cast<size_t>(in);
        p.out = out; p.in = in; p.sigma = sigma; p.matrix = in > 1 || (adapter.rank && name.size()>2 && name.substr(name.size()-2)==".B");
        if(!adapter.nf4 || !matrix_name(name)) total_ += p.count;
        params_.push_back(std::move(p));
    }

    void build_params() {
        add_param("embedding", vocab_, width_, .02f);
        const float sigma = .02f / std::sqrt(2.f * static_cast<float>(c_.layers));
        for (int i = 0; i < c_.layers; ++i) {
            const std::string s = "layer." + std::to_string(i) + ".";
            add_param(s + "attn_norm", width_, 1, 0.f);
            add_param(s + "qkv", width_ + 2 * kv_, width_, .02f);
            add_param(s + "q_norm", dim_, 1, 0.f);
            add_param(s + "k_norm", dim_, 1, 0.f);
            add_param(s + "out", width_, width_, sigma);
            add_param(s + "ffn_norm", width_, 1, 0.f);
            add_param(s + "gate_up", 2 * ffn_, width_, .02f);
            add_param(s + "down", width_, ffn_, sigma);
        }
        add_param("norm", width_, 1, 0.f);
        if (projection_) add_param("pt.projection",projection_,width_,.02f);
    }

    size_t layer_offset(int layer, int field) const {
        return params_[static_cast<size_t>(1 + 8 * layer + field)].offset;
    }
    size_t final_offset() const { return params_[static_cast<size_t>(1 + 8 * c_.layers)].offset; }

    void init_parameters() {
        std::mt19937_64 rng(c_.seed);
        for (size_t j=first_train;j<params_.size();++j) {
            const auto& p=params_[j];
            if(adapter.rank && !p.sigma) continue; // B=0
            std::normal_distribution<float> gauss;
            for (size_t i = 0; i < p.count; ++i) {
                const float v = p.sigma ? gauss(rng) * p.sigma : 1.f;
                weights_[p.offset + i] = f32_to_bf16(v);
            }
        }
    }

    void build_rotary() {
        const int half = dim_ / 2;
        cos_table_.assign(static_cast<size_t>(seq_) * half, 0.0);
        sin_table_.assign(static_cast<size_t>(seq_) * half, 0.0);
        for (int j = 0; j < half; ++j) {
            const float inv = std::pow(c_.theta, -2.f * static_cast<float>(j) / static_cast<float>(dim_));
            for (int t = 0; t < seq_; ++t) {
                cos_table_[static_cast<size_t>(t) * half + j] = bf16_to_f32(f32_to_bf16(std::cos(t * inv)));
                sin_table_[static_cast<size_t>(t) * half + j] = bf16_to_f32(f32_to_bf16(std::sin(t * inv)));
            }
        }
    }

    void build_spans() {
        weight_spans_.clear(); state_spans_.clear(); grad_spans_.clear();
        weight_spans_.reserve(params_.size());
        state_spans_.reserve(params_.size() * 3);
        grad_spans_.reserve(params_.size());
        for(size_t i=0;i<params_.size();++i) {
            const auto& p=params_[i];
            if(i<first_train && !packed[i].codes.empty()) packed[i].append(base_spans,p.name);
            else (i<first_train ? base_spans : weight_spans_).push_back({p.name,weights_.data()+p.offset,p.count*2});
        }
        if(adapter.nf4) base_spans.push_back({"nf4.codebook",book.data(),sizeof(book)});
        state_spans_=weight_spans_;
        for(size_t i=first_train;i<params_.size();++i) {
            const auto& p=params_[i]; const size_t j=p.offset-base_count;
            state_spans_.push_back({p.name+".pem",pem_.data()+j,p.count*2});
            state_spans_.push_back({p.name+".residual",residual_.data()+j,p.count});
            grad_spans_.push_back({p.name+".grad",grad_.data()+p.offset,p.count*sizeof(double)});
        }
    }

    std::vector<double> parameters() const {
        std::vector<double> out(total_);
        for (size_t i = 0; i < total_; ++i) out[i] = static_cast<double>(bf16_to_f32(weights_[i]));
        return out;
    }

    void validate_micro(const Micro& m, bool need_coefficient) const {
        if ((m.teacher && !distilled) || (m.sink && (m.teacher || need_coefficient || projection_)) ||
            (need_coefficient && distilled!=bool(m.teacher)))
            throw std::invalid_argument("wrong logits extension for plan");
        if (!m.input || !m.labels) throw std::invalid_argument("CpuDecoder: null token or label pointer");
        if (need_coefficient && !m.coefficient) throw std::invalid_argument("CpuDecoder: null coefficient pointer");
        for (int i = 0; i < tokens_; ++i) {
            if (m.input[i] >= vocab_) throw std::invalid_argument("CpuDecoder: token outside vocabulary");
            if (m.labels[i] >= vocab_) throw std::invalid_argument("CpuDecoder: label outside vocabulary");
        }
        if (need_coefficient && bool(projection_)!=bool(m.projection_grad))
            throw std::invalid_argument("incompatible projection gradient");
        if (need_coefficient && projection_) {
            for (size_t j=0;j<size_t(tokens_)*projection_;++j)
                if (!std::isfinite(m.projection_grad[j])) throw std::invalid_argument("nonfinite projection gradient");
        }
        if (need_coefficient) {
            for (int i = 0; i < tokens_; ++i) {
                if (!std::isfinite(m.coefficient[i])) throw std::invalid_argument("CpuDecoder: non-finite coefficient");
            }
        }
    }

    // Forward over one microbatch using exact double parameters; optionally
    // accumulates the analytic gradient (coefficient * token NLL gradient).
    void run(const std::vector<double>& p, const uint16_t* ids, const uint16_t* labels,
             const float* coeff, bool want_grad, std::vector<double>* grad,
             std::vector<double>* nll_out, double* loss_out,
             std::vector<double>* projected=nullptr, const float* output_grad=nullptr,
             const double* input=nullptr,std::vector<double>* input_grad=nullptr,
             const Teacher* teacher=nullptr,LogitSink* sink=nullptr) const {
        const int n = tokens_, W = width_, H = heads_, G = kv_heads_, D = dim_, F = ffn_, V = vocab_;
        const int KV = kv_, group = group_, seq = seq_, L = c_.layers;
        const int out_q = W + 2 * KV, half = D / 2;
        const double eps = static_cast<double>(c_.eps);
        const double attn_scale = 1.0 / std::sqrt(static_cast<double>(D));
        const double* E = p.data();
        double* gptr = want_grad ? grad->data() : nullptr;

        std::vector<LayerTape> tape(static_cast<size_t>(L));
        std::vector<double> x(static_cast<size_t>(n) * W);
        for (int r = 0; r < n; ++r) {
            const double* er = input ? input+size_t(r)*W : E + static_cast<size_t>(ids[r]) * W;
            for (int w = 0; w < W; ++w) x[static_cast<size_t>(r) * W + w] = er[w];
        }
        std::vector<double> z, tmp(static_cast<size_t>(D)), gu;
        for (int l = 0; l < L; ++l) {
            LayerTape& T = tape[static_cast<size_t>(l)];
            T.xin = x;
            LayerMatrices linear(*this,p,l);
            const double* g1 = p.data() + layer_offset(l, 0);
            const double* Wq = linear.weight(1);
            const double* qn = p.data() + layer_offset(l, 2);
            const double* kn = p.data() + layer_offset(l, 3);
            const double* Wo = linear.weight(4);
            const double* g2 = p.data() + layer_offset(l, 5);
            const double* Wgu = linear.weight(6);
            const double* Wd = linear.weight(7);

            T.a.assign(static_cast<size_t>(n) * W, 0.0);
            for (int r = 0; r < n; ++r) {
                const double* xr = &x[static_cast<size_t>(r) * W];
                const double s = rms_scale(xr, W, eps);
                for (int w = 0; w < W; ++w) T.a[static_cast<size_t>(r) * W + w] = xr[w] * s * g1[w];
            }
            z.assign(static_cast<size_t>(n) * out_q, 0.0);
            for (int r = 0; r < n; ++r) {
                const double* ar = &T.a[static_cast<size_t>(r) * W];
                for (int o = 0; o < out_q; ++o) {
                    const double* wr = Wq + static_cast<size_t>(o) * W;
                    double sum = 0;
                    for (int w = 0; w < W; ++w) sum += ar[w] * wr[w];
                    z[static_cast<size_t>(r) * out_q + o] = sum;
                }
            }
            T.qpre.assign(static_cast<size_t>(n) * H * D, 0.0);
            T.kpre.assign(static_cast<size_t>(n) * G * D, 0.0);
            T.qrot.assign(static_cast<size_t>(n) * H * D, 0.0);
            T.krot.assign(static_cast<size_t>(n) * G * D, 0.0);
            T.v.assign(static_cast<size_t>(n) * G * D, 0.0);
            for (int r = 0; r < n; ++r) {
                const int pos = r % seq;
                for (int h = 0; h < H; ++h) {
                    const double* src = &z[static_cast<size_t>(r) * out_q + static_cast<size_t>(h) * D];
                    double* qp = &T.qpre[(static_cast<size_t>(r) * H + h) * D];
                    for (int d = 0; d < D; ++d) qp[d] = src[d];
                    const double s = rms_scale(qp, D, eps);
                    for (int d = 0; d < D; ++d) tmp[d] = qp[d] * s * qn[d];
                    double* qr = &T.qrot[(static_cast<size_t>(r) * H + h) * D];
                    for (int j = 0; j < half; ++j) {
                        const double e = tmp[2 * j], o = tmp[2 * j + 1];
                        const double c = cos_table_[static_cast<size_t>(pos) * half + j];
                        const double sn = sin_table_[static_cast<size_t>(pos) * half + j];
                        qr[2 * j] = e * c - o * sn;
                        qr[2 * j + 1] = o * c + e * sn;
                    }
                }
                for (int g = 0; g < G; ++g) {
                    const double* src = &z[static_cast<size_t>(r) * out_q + static_cast<size_t>(W + g * D)];
                    double* kp = &T.kpre[(static_cast<size_t>(r) * G + g) * D];
                    for (int d = 0; d < D; ++d) kp[d] = src[d];
                    const double s = rms_scale(kp, D, eps);
                    for (int d = 0; d < D; ++d) tmp[d] = kp[d] * s * kn[d];
                    double* kr = &T.krot[(static_cast<size_t>(r) * G + g) * D];
                    for (int j = 0; j < half; ++j) {
                        const double e = tmp[2 * j], o = tmp[2 * j + 1];
                        const double c = cos_table_[static_cast<size_t>(pos) * half + j];
                        const double sn = sin_table_[static_cast<size_t>(pos) * half + j];
                        kr[2 * j] = e * c - o * sn;
                        kr[2 * j + 1] = o * c + e * sn;
                    }
                    const double* vsrc = &z[static_cast<size_t>(r) * out_q + static_cast<size_t>(W + KV + g * D)];
                    double* vr = &T.v[(static_cast<size_t>(r) * G + g) * D];
                    for (int d = 0; d < D; ++d) vr[d] = vsrc[d];
                }
            }
            T.probs.assign(static_cast<size_t>(n) * H * seq, 0.0);
            T.zatt.assign(static_cast<size_t>(n) * W, 0.0);
            for (int r = 0; r < n; ++r) {
                const int t = r % seq;
                const int base = r - t;
                for (int h = 0; h < H; ++h) {
                    const int g = h / group;
                    const double* qv = &T.qrot[(static_cast<size_t>(r) * H + h) * D];
                    double* pr = &T.probs[(static_cast<size_t>(r) * H + h) * seq];
                    double mx = -std::numeric_limits<double>::infinity();
                    for (int j = 0; j <= t; ++j) {
                        const double* kvp = &T.krot[(static_cast<size_t>(base + j) * G + g) * D];
                        double dot = 0;
                        for (int d = 0; d < D; ++d) dot += qv[d] * kvp[d];
                        const double score = dot * attn_scale;
                        pr[j] = score;
                        if (score > mx) mx = score;
                    }
                    double sum = 0;
                    for (int j = 0; j <= t; ++j) { pr[j] = std::exp(pr[j] - mx); sum += pr[j]; }
                    const double inv = 1.0 / sum;
                    for (int j = 0; j <= t; ++j) pr[j] *= inv;
                    for (int d = 0; d < D; ++d) {
                        double acc = 0;
                        for (int j = 0; j <= t; ++j) {
                            acc += pr[j] * T.v[(static_cast<size_t>(base + j) * G + g) * D + d];
                        }
                        T.zatt[static_cast<size_t>(r) * W + h * D + d] = acc;
                    }
                }
            }
            T.skip.assign(static_cast<size_t>(n) * W, 0.0);
            for (int r = 0; r < n; ++r) {
                const double* zr = &T.zatt[static_cast<size_t>(r) * W];
                const double* xr = &T.xin[static_cast<size_t>(r) * W];
                for (int o = 0; o < W; ++o) {
                    const double* wr = Wo + static_cast<size_t>(o) * W;
                    double sum = 0;
                    for (int w = 0; w < W; ++w) sum += zr[w] * wr[w];
                    T.skip[static_cast<size_t>(r) * W + o] = xr[o] + sum;
                }
            }
            T.tnorm.assign(static_cast<size_t>(n) * W, 0.0);
            for (int r = 0; r < n; ++r) {
                const double* sr = &T.skip[static_cast<size_t>(r) * W];
                const double s = rms_scale(sr, W, eps);
                for (int w = 0; w < W; ++w) T.tnorm[static_cast<size_t>(r) * W + w] = sr[w] * s * g2[w];
            }
            gu.assign(static_cast<size_t>(n) * 2 * F, 0.0);
            for (int r = 0; r < n; ++r) {
                const double* tr = &T.tnorm[static_cast<size_t>(r) * W];
                for (int o = 0; o < 2 * F; ++o) {
                    const double* wr = Wgu + static_cast<size_t>(o) * W;
                    double sum = 0;
                    for (int w = 0; w < W; ++w) sum += tr[w] * wr[w];
                    gu[static_cast<size_t>(r) * 2 * F + o] = sum;
                }
            }
            T.gate.assign(static_cast<size_t>(n) * F, 0.0);
            T.up.assign(static_cast<size_t>(n) * F, 0.0);
            T.act.assign(static_cast<size_t>(n) * F, 0.0);
            for (int r = 0; r < n; ++r) {
                for (int f = 0; f < F; ++f) {
                    const double gate = gu[static_cast<size_t>(r) * 2 * F + f];
                    const double up = gu[static_cast<size_t>(r) * 2 * F + F + f];
                    const double sig = sigmoid_of(gate);
                    const double silu = gate * sig;
                    T.gate[static_cast<size_t>(r) * F + f] = gate;
                    T.up[static_cast<size_t>(r) * F + f] = up;
                    T.act[static_cast<size_t>(r) * F + f] = silu * up;
                }
            }
            T.y.assign(static_cast<size_t>(n) * W, 0.0);
            for (int r = 0; r < n; ++r) {
                const double* ar = &T.act[static_cast<size_t>(r) * F];
                const double* sr = &T.skip[static_cast<size_t>(r) * W];
                for (int o = 0; o < W; ++o) {
                    const double* wr = Wd + static_cast<size_t>(o) * F;
                    double sum = 0;
                    for (int f = 0; f < F; ++f) sum += ar[f] * wr[f];
                    T.y[static_cast<size_t>(r) * W + o] = sr[o] + sum;
                }
            }
            x = T.y;
        }

        const double* gf = p.data() + final_offset();
        std::vector<double> h(static_cast<size_t>(n) * W, 0.0);
        for (int r = 0; r < n; ++r) {
            const double* xr = &x[static_cast<size_t>(r) * W];
            const double s = rms_scale(xr, W, eps);
            for (int w = 0; w < W; ++w) h[static_cast<size_t>(r) * W + w] = xr[w] * s * gf[w];
        }
        std::vector<double> dh;
        if (want_grad) dh.assign(static_cast<size_t>(n) * W, 0.0);
        if (projection_) {
            const auto offset = params_.back().offset;
            if (projected) projected->assign(size_t(n) * projection_, 0.);
            for (int r=0; r<n; ++r) for (int j=0; j<projection_; ++j) {
                const size_t out = size_t(r)*projection_ + j;
                const size_t row = offset + size_t(j)*W;
                double z=0;
                for (int k=0; k<W; ++k) {
                    const auto a=size_t(r)*W+k;
                    z += h[a]*p[row+k];
                    if (want_grad) {
                        gptr[row+k] += h[a]*output_grad[out];
                        dh[a] += p[row+k]*output_grad[out];
                    }
                }
                if (projected) (*projected)[out]=z;
                if (loss_out && output_grad) *loss_out += z*output_grad[out];
            }
        } else {
        const bool soft=teacher && teacher->lambda!=0;
        std::vector<float> block(soft?V:0);
        std::vector<double> dlogits(soft && want_grad?V:0);
        std::vector<double> logits(static_cast<size_t>(V));
        for (int r = 0; r < n; ++r) {
            const double* hr = &h[static_cast<size_t>(r) * W];
            double mx = -std::numeric_limits<double>::infinity();
            for (int v = 0; v < V; ++v) {
                const double* ev = E + static_cast<size_t>(v) * W;
                double sum = 0;
                for (int w = 0; w < W; ++w) sum += hr[w] * ev[w];
                logits[v] = sum;
                if (sum > mx) mx = sum;
            }
            if(sink) sink->accept(r,1,V,logits.data());
            const int label = static_cast<int>(labels[r]);
            double nll=0,inv=0;
            if(soft) {
                teacher->read(r,1,V,block.data());
                nll=kd_row(logits.data(),block.data(),V,label,std::max(.01,double(teacher->temperature)),teacher->lambda,
                           want_grad?dlogits.data():nullptr);
            } else {
                const double target = logits[label];
                double sum = 0;
                for (int v = 0; v < V; ++v) { logits[v] = std::exp(logits[v] - mx); sum += logits[v]; }
                inv=1./sum; nll=(mx+std::log(sum))-target;
            }
            if (nll_out) (*nll_out)[r] = nll;
            const double coef = coeff ? static_cast<double>(coeff[r]) : 0.0;
            if (loss_out && coeff) *loss_out += coef * nll;
            if (want_grad) {
                if (coef != 0.0) {
                    double* dhr = &dh[static_cast<size_t>(r) * W];
                    for (int v = 0; v < V; ++v) {
                        const double d = coef * (soft ? dlogits[v] : logits[v]*inv - (v == label ? 1.0 : 0.0));
                        if (d == 0.0) continue;
                        const double* ev = E + static_cast<size_t>(v) * W;
                        double* gev = gptr + static_cast<size_t>(v) * W;
                        for (int w = 0; w < W; ++w) {
                            gev[w] += d * hr[w];
                            dhr[w] += d * ev[w];
                        }
                    }
                }
            }
        }
        }
        if (!want_grad) return;

        std::vector<double> dY(static_cast<size_t>(n) * W, 0.0);
        double* gfinal = gptr + final_offset();
        for (int r = 0; r < n; ++r) {
            const double* xr = &x[static_cast<size_t>(r) * W];
            const double* dhr = &dh[static_cast<size_t>(r) * W];
            const double s = rms_scale(xr, W, eps);
            double dot = 0;
            for (int w = 0; w < W; ++w) dot += dhr[w] * gf[w] * xr[w];
            for (int w = 0; w < W; ++w) {
                gfinal[w] += dhr[w] * xr[w] * s;
                dY[static_cast<size_t>(r) * W + w] =
                    s * (dhr[w] * gf[w] - xr[w] * (s * s / static_cast<double>(W)) * dot);
            }
        }

        std::vector<double> d_act, d_gu, d_tnorm, d_skip, d_zatt;
        std::vector<double> dqrot, dkrot, dv, dprob, dqnorm, dknorm, dqpre, dkpre, dqkv, d_a, dX;
        for (int l = L - 1; l >= 0; --l) {
            const LayerTape& T = tape[static_cast<size_t>(l)];
            LayerMatrices linear(*this,p,l);
            const double* g1 = p.data() + layer_offset(l, 0);
            const double* Wq = linear.weight(1);
            const double* qn = p.data() + layer_offset(l, 2);
            const double* kn = p.data() + layer_offset(l, 3);
            const double* Wo = linear.weight(4);
            const double* g2 = p.data() + layer_offset(l, 5);
            const double* Wgu = linear.weight(6);
            const double* Wd = linear.weight(7);
            double* gWq = linear.gradient(1,gptr);
            double* gqn = gptr + layer_offset(l, 2);
            double* gkn = gptr + layer_offset(l, 3);
            double* gWo = linear.gradient(4,gptr);
            double* g2grad = gptr + layer_offset(l, 5);
            double* gWgu = linear.gradient(6,gptr);
            double* gWd = linear.gradient(7,gptr);
            double* g1grad = gptr + layer_offset(l, 0);

            // FFN branch.
            d_act.assign(static_cast<size_t>(n) * F, 0.0);
            for (int r = 0; r < n; ++r) {
                const double* dyr = &dY[static_cast<size_t>(r) * W];
                for (int o = 0; o < W; ++o) {
                    const double dyo = dyr[o];
                    const double* wd = Wd + static_cast<size_t>(o) * F;
                    double* gwd = gWd + static_cast<size_t>(o) * F;
                    const double* actr = &T.act[static_cast<size_t>(r) * F];
                    double* dar = &d_act[static_cast<size_t>(r) * F];
                    for (int f = 0; f < F; ++f) {
                        gwd[f] += dyo * actr[f];
                        dar[f] += dyo * wd[f];
                    }
                }
            }
            d_gu.assign(static_cast<size_t>(n) * 2 * F, 0.0);
            for (int r = 0; r < n; ++r) {
                for (int f = 0; f < F; ++f) {
                    const double gate = T.gate[static_cast<size_t>(r) * F + f];
                    const double up = T.up[static_cast<size_t>(r) * F + f];
                    const double sig = sigmoid_of(gate);
                    const double silu = gate * sig;
                    const double dsilu = sig * (1.0 + gate * (1.0 - sig));
                    const double da = d_act[static_cast<size_t>(r) * F + f];
                    d_gu[static_cast<size_t>(r) * 2 * F + f] = da * up * dsilu;
                    d_gu[static_cast<size_t>(r) * 2 * F + F + f] = da * silu;
                }
            }
            d_tnorm.assign(static_cast<size_t>(n) * W, 0.0);
            for (int r = 0; r < n; ++r) {
                const double* tn = &T.tnorm[static_cast<size_t>(r) * W];
                const double* dg = &d_gu[static_cast<size_t>(r) * 2 * F];
                double* dtn = &d_tnorm[static_cast<size_t>(r) * W];
                for (int o = 0; o < 2 * F; ++o) {
                    const double d = dg[o];
                    const double* wrow = Wgu + static_cast<size_t>(o) * W;
                    double* grow = gWgu + static_cast<size_t>(o) * W;
                    for (int w = 0; w < W; ++w) {
                        grow[w] += d * tn[w];
                        dtn[w] += d * wrow[w];
                    }
                }
            }
            d_skip.assign(static_cast<size_t>(n) * W, 0.0);
            for (int r = 0; r < n; ++r) {
                const double* sr = &T.skip[static_cast<size_t>(r) * W];
                const double* dtn = &d_tnorm[static_cast<size_t>(r) * W];
                const double* dyr = &dY[static_cast<size_t>(r) * W];
                const double s = rms_scale(sr, W, eps);
                double dot = 0;
                for (int w = 0; w < W; ++w) dot += dtn[w] * g2[w] * sr[w];
                for (int w = 0; w < W; ++w) {
                    g2grad[w] += dtn[w] * sr[w] * s;
                    const double dffn = s * (dtn[w] * g2[w] - sr[w] * (s * s / static_cast<double>(W)) * dot);
                    d_skip[static_cast<size_t>(r) * W + w] = dyr[w] + dffn;
                }
            }

            // Attention output projection and attention.
            d_zatt.assign(static_cast<size_t>(n) * W, 0.0);
            for (int r = 0; r < n; ++r) {
                const double* dsr = &d_skip[static_cast<size_t>(r) * W];
                const double* zr = &T.zatt[static_cast<size_t>(r) * W];
                double* dzr = &d_zatt[static_cast<size_t>(r) * W];
                for (int o = 0; o < W; ++o) {
                    const double d = dsr[o];
                    const double* wrow = Wo + static_cast<size_t>(o) * W;
                    double* grow = gWo + static_cast<size_t>(o) * W;
                    for (int w = 0; w < W; ++w) {
                        grow[w] += d * zr[w];
                        dzr[w] += d * wrow[w];
                    }
                }
            }
            dqrot.assign(static_cast<size_t>(n) * H * D, 0.0);
            dkrot.assign(static_cast<size_t>(n) * G * D, 0.0);
            dv.assign(static_cast<size_t>(n) * G * D, 0.0);
            dprob.assign(static_cast<size_t>(seq), 0.0);
            for (int r = 0; r < n; ++r) {
                const int t = r % seq;
                const int base = r - t;
                for (int h = 0; h < H; ++h) {
                    const int g = h / group;
                    const double* dout = &d_zatt[static_cast<size_t>(r) * W + h * D];
                    const double* pr = &T.probs[(static_cast<size_t>(r) * H + h) * seq];
                    double dotp = 0;
                    for (int j = 0; j <= t; ++j) {
                        const double* vv = &T.v[(static_cast<size_t>(base + j) * G + g) * D];
                        double dp = 0;
                        for (int d = 0; d < D; ++d) dp += dout[d] * vv[d];
                        dprob[j] = dp;
                        dotp += pr[j] * dp;
                    }
                    const double* qv = &T.qrot[(static_cast<size_t>(r) * H + h) * D];
                    double* dqr = &dqrot[(static_cast<size_t>(r) * H + h) * D];
                    for (int j = 0; j <= t; ++j) {
                        const double ds = pr[j] * (dprob[j] - dotp) * attn_scale;
                        const double* kk = &T.krot[(static_cast<size_t>(base + j) * G + g) * D];
                        double* dkk = &dkrot[(static_cast<size_t>(base + j) * G + g) * D];
                        double* dvv = &dv[(static_cast<size_t>(base + j) * G + g) * D];
                        for (int d = 0; d < D; ++d) {
                            dqr[d] += ds * kk[d];
                            dkk[d] += ds * qv[d];
                            dvv[d] += pr[j] * dout[d];
                        }
                    }
                }
            }
            dqnorm.assign(static_cast<size_t>(n) * H * D, 0.0);
            dknorm.assign(static_cast<size_t>(n) * G * D, 0.0);
            for (int r = 0; r < n; ++r) {
                const int pos = r % seq;
                for (int h = 0; h < H; ++h) {
                    const double* dqr = &dqrot[(static_cast<size_t>(r) * H + h) * D];
                    double* dqn_out = &dqnorm[(static_cast<size_t>(r) * H + h) * D];
                    for (int j = 0; j < half; ++j) {
                        const double c = cos_table_[static_cast<size_t>(pos) * half + j];
                        const double sn = sin_table_[static_cast<size_t>(pos) * half + j];
                        const double de = dqr[2 * j], dodd = dqr[2 * j + 1];
                        dqn_out[2 * j] = de * c + dodd * sn;
                        dqn_out[2 * j + 1] = -de * sn + dodd * c;
                    }
                }
                for (int g = 0; g < G; ++g) {
                    const double* dkr = &dkrot[(static_cast<size_t>(r) * G + g) * D];
                    double* dkn_out = &dknorm[(static_cast<size_t>(r) * G + g) * D];
                    for (int j = 0; j < half; ++j) {
                        const double c = cos_table_[static_cast<size_t>(pos) * half + j];
                        const double sn = sin_table_[static_cast<size_t>(pos) * half + j];
                        const double de = dkr[2 * j], dodd = dkr[2 * j + 1];
                        dkn_out[2 * j] = de * c + dodd * sn;
                        dkn_out[2 * j + 1] = -de * sn + dodd * c;
                    }
                }
            }
            dqpre.assign(static_cast<size_t>(n) * H * D, 0.0);
            dkpre.assign(static_cast<size_t>(n) * G * D, 0.0);
            for (int r = 0; r < n; ++r) {
                for (int h = 0; h < H; ++h) {
                    const double* xp = &T.qpre[(static_cast<size_t>(r) * H + h) * D];
                    const double* dy = &dqnorm[(static_cast<size_t>(r) * H + h) * D];
                    const double s = rms_scale(xp, D, eps);
                    double dot = 0;
                    for (int d = 0; d < D; ++d) dot += dy[d] * qn[d] * xp[d];
                    double* dxp = &dqpre[(static_cast<size_t>(r) * H + h) * D];
                    for (int d = 0; d < D; ++d) {
                        gqn[d] += dy[d] * xp[d] * s;
                        dxp[d] = s * (dy[d] * qn[d] - xp[d] * (s * s / static_cast<double>(D)) * dot);
                    }
                }
                for (int g = 0; g < G; ++g) {
                    const double* xp = &T.kpre[(static_cast<size_t>(r) * G + g) * D];
                    const double* dy = &dknorm[(static_cast<size_t>(r) * G + g) * D];
                    const double s = rms_scale(xp, D, eps);
                    double dot = 0;
                    for (int d = 0; d < D; ++d) dot += dy[d] * kn[d] * xp[d];
                    double* dxp = &dkpre[(static_cast<size_t>(r) * G + g) * D];
                    for (int d = 0; d < D; ++d) {
                        gkn[d] += dy[d] * xp[d] * s;
                        dxp[d] = s * (dy[d] * kn[d] - xp[d] * (s * s / static_cast<double>(D)) * dot);
                    }
                }
            }
            dqkv.assign(static_cast<size_t>(n) * out_q, 0.0);
            for (int r = 0; r < n; ++r) {
                double* row = &dqkv[static_cast<size_t>(r) * out_q];
                for (int h = 0; h < H; ++h) {
                    const double* src = &dqpre[(static_cast<size_t>(r) * H + h) * D];
                    for (int d = 0; d < D; ++d) row[h * D + d] = src[d];
                }
                for (int g = 0; g < G; ++g) {
                    const double* dksrc = &dkpre[(static_cast<size_t>(r) * G + g) * D];
                    const double* dvsrc = &dv[(static_cast<size_t>(r) * G + g) * D];
                    for (int d = 0; d < D; ++d) {
                        row[W + g * D + d] = dksrc[d];
                        row[W + KV + g * D + d] = dvsrc[d];
                    }
                }
            }
            d_a.assign(static_cast<size_t>(n) * W, 0.0);
            for (int r = 0; r < n; ++r) {
                const double* ar = &T.a[static_cast<size_t>(r) * W];
                const double* dqr = &dqkv[static_cast<size_t>(r) * out_q];
                double* dar = &d_a[static_cast<size_t>(r) * W];
                for (int o = 0; o < out_q; ++o) {
                    const double d = dqr[o];
                    const double* wrow = Wq + static_cast<size_t>(o) * W;
                    double* grow = gWq + static_cast<size_t>(o) * W;
                    for (int w = 0; w < W; ++w) {
                        grow[w] += d * ar[w];
                        dar[w] += d * wrow[w];
                    }
                }
            }
            dX.assign(static_cast<size_t>(n) * W, 0.0);
            for (int r = 0; r < n; ++r) {
                const double* xin = &T.xin[static_cast<size_t>(r) * W];
                const double* dar = &d_a[static_cast<size_t>(r) * W];
                const double* dsr = &d_skip[static_cast<size_t>(r) * W];
                const double s = rms_scale(xin, W, eps);
                double dot = 0;
                for (int w = 0; w < W; ++w) dot += dar[w] * g1[w] * xin[w];
                for (int w = 0; w < W; ++w) {
                    g1grad[w] += dar[w] * xin[w] * s;
                    const double dattn = s * (dar[w] * g1[w] - xin[w] * (s * s / static_cast<double>(W)) * dot);
                    dX[static_cast<size_t>(r) * W + w] = dsr[w] + dattn;
                }
            }
            linear.contract(gptr);
            dY = std::move(dX);
        }
        if(input_grad) *input_grad=dY;
        if(input) return;
        for (int r = 0; r < n; ++r) {
            double* erow = gptr + static_cast<size_t>(ids[r]) * W;
            const double* dyr = &dY[static_cast<size_t>(r) * W];
            for (int w = 0; w < W; ++w) erow[w] += dyr[w];
        }
    }

    void pem_param(size_t offset, size_t count, float lr, float grad_scale, uint64_t seed, uint64_t step, float decay) {
        const PemKey key = pem_key(seed, step);
        const bool first = (step == 1);
        const float beta = c_.beta, rho = c_.rho, eps = c_.opt_eps;
        for (size_t i = 0; i < count; ++i) {
            const size_t at = offset + i;
            const uint32_t q = pem_[at-base_count];
            const int dir = static_cast<int>((q & 255u) ^ 128u) - 128;
            const float old_s = first ? 0.f : bits_float(static_cast<uint32_t>(((127 - 30) << 3) + (q >> 8)) << 20);
            const float old_m = old_s * (static_cast<float>(dir) * (1.f / 127.f));
            const float g = static_cast<float>(grad_[at]);
            const float clipped = bf16_to_f32(f32_to_bf16(g * grad_scale));
            const float dg = (1.f - beta) * clipped;
            const float m = std::fma(beta, old_m, dg);
            const float s = std::fmax(std::fmax(rho * old_s, eps), std::fma(beta, old_s, std::fabs(dg)));
            const float d = std::fmin(1.f, std::fmax(-1.f, m / s));
            const uint32_t u = pem_mix(key.x * static_cast<uint32_t>(i) + key.y);
            const uint32_t v = pem_mix((key.x + 2u) * static_cast<uint32_t>(i) + (key.y ^ 0x68bc21ebu));
            const float z = 127.f * d;
            const int lo = static_cast<int>(std::floor(z));
            const int code = lo + (static_cast<float>(u >> 8) * 0x1p-24f < z - static_cast<float>(lo) ? 1 : 0);
            pem_[at-base_count] = static_cast<uint16_t>((pem_encode_scale(s, v) << 8) | (static_cast<uint32_t>(code) & 255u));
            const float xw = pem_restore(weights_[at], residual_[at-base_count]);
            const float next = std::fma(-lr, std::fma(decay, xw, d), xw);
            pem_store(next, u, weights_[at], residual_[at-base_count]);
        }
    }
};

CpuDecoder::CpuDecoder(const Config& c,Enabled options) : impl_(std::make_unique<Impl>(c,options.projection,options.adapter)) {
    if(options.distill && (options.projection || options.adapter)) throw std::invalid_argument("invalid soft target plan");
    impl_->distilled=options.distill;
}
void CpuDecoder::trainable(const std::vector<uint8_t>& mask) {
    if(mask.size()!=impl_->weight_spans_.size() || std::find(mask.begin(),mask.end(),1)==mask.end() ||
       std::any_of(mask.begin(),mask.end(),[](uint8_t v){return v>1;}))
        throw std::invalid_argument("invalid trainable mask");
    // Only exported weights have selectors. Packed base matrices have no dense slots.
    impl_->active=mask;
}
CpuDecoder::~CpuDecoder() = default;
std::vector<Span> CpuDecoder::base() {return impl_->base_spans;}
void CpuDecoder::validate_base() {impl_->validate_base();}
std::vector<Span> CpuDecoder::weights() { return impl_->weight_spans_; }
std::vector<Span> CpuDecoder::state() { return impl_->state_spans_; }
std::vector<Span> CpuDecoder::gradients() { return impl_->grad_spans_; }
size_t CpuDecoder::bytes() const { return impl_->bytes_; }
std::vector<double> CpuDecoder::parameters() const { return impl_->parameters(); }

std::vector<double> CpuDecoder::project64(Micro m,const std::vector<double>& p) const {
    impl_->validate_micro(m,false);
    if (!impl_->projection_ || p.size()!=impl_->total_) throw std::invalid_argument("invalid projection plan");
    std::vector<double> out;
    impl_->run(p,m.input,m.labels,nullptr,false,nullptr,nullptr,nullptr,&out);
    for (double v:out) if (!std::isfinite(v)) throw std::runtime_error("nonfinite projection");
    return out;
}

std::vector<double> CpuDecoder::project(Micro m) {return project64(m,parameters());}

std::vector<double> CpuDecoder::score64(Micro m) {
    if (impl_->projection_) throw std::invalid_argument("projection is not a token head");
    impl_->validate_micro(m, false);
    const std::vector<double> p = impl_->parameters();
    std::vector<double> raw(static_cast<size_t>(impl_->tokens_), 0.0);
    impl_->run(p, m.input, m.labels, nullptr, false, nullptr, &raw, nullptr,nullptr,nullptr,nullptr,nullptr,m.teacher,m.sink);
    for (double v : raw) {
        if (!std::isfinite(v)) throw std::runtime_error("CpuDecoder: non-finite score");
    }
    return raw;
}

CpuDecoder::Probe CpuDecoder::probe(const std::vector<double>& p,Micro m,const std::vector<double>& input) const {
    impl_->validate_micro(m,true);
    if(impl_->projection_ || p.size()!=impl_->total_ || (!input.empty() && input.size()!=size_t(impl_->tokens_)*impl_->width_))
        throw std::invalid_argument("invalid diagnostic input or parameter length");
    Probe out; out.grad.resize(p.size()); out.nll.resize(impl_->tokens_);
    impl_->run(p,m.input,m.labels,m.coefficient,true,&out.grad,&out.nll,&out.loss,nullptr,nullptr,
               input.empty()?nullptr:input.data(),&out.dx,m.teacher);
    return out;
}

Evaluation CpuDecoder::score(Micro m) {
    const std::vector<double> raw = score64(m);
    Evaluation e;
    e.nll.resize(raw.size());
    for (size_t i = 0; i < raw.size(); ++i) {
        if (!std::isfinite(static_cast<float>(raw[i]))) throw std::runtime_error("CpuDecoder: non-finite score");
        e.nll[i] = static_cast<float>(raw[i]);
    }
    return e;
}

double CpuDecoder::weightedLoss(const std::vector<double>& parameters, const std::vector<Micro>& micros) const {
    if (parameters.size() != impl_->total_) throw std::invalid_argument("CpuDecoder: parameter vector size mismatch");
    if (micros.empty()) throw std::invalid_argument("CpuDecoder: weightedLoss requires at least one microbatch");
    for (const Micro& m : micros) impl_->validate_micro(m, true);
    for (double v : parameters) {
        if (!std::isfinite(v)) throw std::invalid_argument("CpuDecoder: non-finite parameter");
    }
    double loss = 0;
    for (const Micro& m : micros) {
        impl_->run(parameters, m.input, m.labels, m.coefficient, false, nullptr, nullptr, &loss,nullptr,m.projection_grad,nullptr,nullptr,m.teacher);
    }
    return loss;
}

Result CpuDecoder::update(const std::vector<Micro>& micros, uint64_t step, float lr) {
    Impl& I = *impl_;
    if (!step || step > I.c_.steps) throw std::invalid_argument("CpuDecoder: invalid update step");
    if (!std::isfinite(lr) || lr < 0) throw std::invalid_argument("CpuDecoder: invalid learning rate");
    if (micros.empty()) throw std::invalid_argument("CpuDecoder: update requires at least one microbatch");
    for (const Micro& m : micros) I.validate_micro(m, true);
    if (!(I.c_.rho > I.c_.beta)) throw std::runtime_error("CpuDecoder: PEM requires rho > beta");
    const std::vector<double> p = I.parameters();
    std::vector<double> local(static_cast<size_t>(I.total_), 0.0);
    double loss = 0;
    for (const Micro& m : micros) {
        I.run(p, m.input, m.labels, m.coefficient, true, &local, nullptr, &loss,nullptr,m.projection_grad,nullptr,nullptr,m.teacher);
    }
    std::fill_n(local.begin(),I.base_count,0.);
    // Compute all activation gradients before excluding frozen parameters.
    for (size_t i=0;i<I.active.size();++i) if (!I.active[i]) {
        const auto& param=I.params_[I.first_train+i];
        std::fill_n(local.begin()+param.offset,param.count,0.);
    }
    double squared = 0;
    for (double g : local) {
        if (!std::isfinite(g)) throw std::runtime_error("CpuDecoder: non-finite gradient");
        squared += g * g;
    }
    if (!std::isfinite(loss) || !std::isfinite(static_cast<float>(loss)))
        throw std::runtime_error("CpuDecoder: non-finite loss");
    const double norm = std::sqrt(squared);
    if (!std::isfinite(norm) || !std::isfinite(static_cast<float>(norm)))
        throw std::runtime_error("CpuDecoder: non-finite gradient norm");
    const double scale = norm > static_cast<double>(I.c_.clip) ? static_cast<double>(I.c_.clip) / norm : 1.0;
    const float scale_f = static_cast<float>(scale);
    if (!std::isfinite(scale_f) || scale_f < 0 || scale_f > 1)
        throw std::runtime_error("CpuDecoder: non-finite clip scale");
    const double max_bf16 = static_cast<double>(bf16_to_f32(static_cast<uint16_t>(kMaxBf16Code)));
    for (double g : local) {
        if (!(std::fabs(g) * static_cast<double>(scale_f) <= max_bf16))
            throw std::runtime_error("CpuDecoder: non-finite clipped gradient");
    }
    std::copy(local.begin(), local.end(), I.grad_.begin());
    size_t group = 0;
    for (bool matrix : {true, false}) {
        for (size_t i=I.first_train;i<I.params_.size();++i) {
            const auto& param=I.params_[i];
            if (param.matrix != matrix) continue;
            if (!I.active.empty() && !I.active[i-I.first_train]) {++group; continue;}
            I.pem_param(param.offset, param.count, lr, scale_f, I.c_.seed + group, step, matrix ? I.c_.decay : 0.f);
            ++group;
        }
    }
    const int forwards = static_cast<int>(micros.size()) * (2 * I.c_.layers - I.c_.keep);
    const int backwards = static_cast<int>(micros.size()) * I.c_.layers;
    return {static_cast<float>(loss), static_cast<float>(norm), scale_f, forwards, backwards};
}

void CpuDecoder::resetOptimizer() {
    std::fill(impl_->pem_.begin(), impl_->pem_.end(), uint16_t{0});
    std::fill(impl_->residual_.begin(), impl_->residual_.end(), int8_t{0});
}

} // namespace argo::pt
