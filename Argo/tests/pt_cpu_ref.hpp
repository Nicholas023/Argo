#pragma once
// Test-only helpers for pt_cpu_test.cpp: independent forward reference and
// independent PEM16 step. Not part of the library.
#include "pt_cpu.hpp"
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace ptcpu_test {
using namespace argo;
using namespace argo::pt;

inline uint16_t bf16(float f) {
    uint32_t u = 0; std::memcpy(&u, &f, 4);
    if ((u & 0x7f800000u) == 0x7f800000u) return static_cast<uint16_t>((u >> 16) | ((u & 0x007fffffu) ? 0x0040u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}
inline float f32(uint16_t b) { uint32_t u = static_cast<uint32_t>(b) << 16; float f = 0; std::memcpy(&f, &u, 4); return f; }
inline uint32_t fbits(float f) { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; }
inline float bfloat(uint32_t u) { float f = 0; std::memcpy(&f, &u, 4); return f; }

struct ParamSpec { std::string name; size_t count; bool matrix; float sigma; };

inline std::vector<ParamSpec> specs(const Config& c) {
    std::vector<ParamSpec> out;
    const int W = c.width, D = c.dim(), V = c.vocab, F = c.ffn, KV = c.kv();
    const float sigma = .02f / std::sqrt(2.f * static_cast<float>(c.layers));
    auto add = [&](const std::string& n, int rows, int cols, float s) {
        out.push_back({n, static_cast<size_t>(rows) * static_cast<size_t>(cols), cols > 1, s});
    };
    add("embedding", V, W, .02f);
    for (int i = 0; i < c.layers; ++i) {
        const std::string s = "layer." + std::to_string(i) + ".";
        add(s + "attn_norm", W, 1, 0.f);
        add(s + "qkv", W + 2 * KV, W, .02f);
        add(s + "q_norm", D, 1, 0.f);
        add(s + "k_norm", D, 1, 0.f);
        add(s + "out", W, W, sigma);
        add(s + "ffn_norm", W, 1, 0.f);
        add(s + "gate_up", 2 * F, W, .02f);
        add(s + "down", W, F, sigma);
    }
    add("norm", W, 1, 0.f);
    return out;
}

inline Config base_config() {
    Config c;
    c.vocab = 8; c.layers = 1; c.width = 64; c.heads = 1; c.kv_heads = 1; c.ffn = 8;
    c.batch = 1; c.seq = 3; c.chunk = 2; c.keep = 0; c.accum = 1; c.full = false;
    c.eps = 1e-6f; c.theta = 10000.f; c.lr = 1e-4f; c.decay = .01f; c.beta = .5f; c.rho = .98f;
    c.opt_eps = 1e-9f; c.clip = 1.f; c.seed = 11; c.steps = 16; c.warmup = 0; c.budget = 0;
    return c;
}
inline Config small_cfg() { return base_config(); }
inline Config gqa_cfg(float clip = 0.5f) {
    Config c = base_config();
    c.vocab = 16; c.layers = 2; c.width = 128; c.heads = 2; c.kv_heads = 1; c.ffn = 16;
    c.batch = 2; c.seq = 5; c.chunk = 3; c.keep = 0; c.accum = 1; c.clip = clip; c.seed = 123; c.steps = 10;
    return c;
}
inline Config tiny_cfg() {
    Config c = base_config();
    c.vocab = 256; c.layers = 2; c.width = 128; c.heads = 2; c.kv_heads = 1; c.ffn = 320;
    c.batch = 2; c.seq = 65; c.chunk = 47; c.keep = 1; c.accum = 1; c.seed = 2026; c.steps = 100; c.warmup = 5;
    return c;
}

struct MicroStore {
    std::vector<uint16_t> in, lab;
    std::vector<float> coef;
    Micro get() const { return Micro{in.data(), lab.data(), coef.data()}; }
};

using Saved = std::vector<std::pair<std::string, std::vector<uint8_t>>>;
inline Saved capture(const std::vector<Span>& spans) {
    Saved out;
    for (const Span& s : spans) {
        const uint8_t* p = static_cast<const uint8_t*>(s.data);
        out.push_back({s.name, std::vector<uint8_t>(p, p + s.bytes)});
    }
    return out;
}
inline bool restore(const std::vector<Span>& spans, const Saved& saved) {
    if (spans.size() != saved.size()) return false;
    for (size_t i = 0; i < spans.size(); ++i) {
        if (spans[i].name != saved[i].first || spans[i].bytes != saved[i].second.size()) return false;
        std::memcpy(spans[i].data, saved[i].second.data(), spans[i].bytes);
    }
    return true;
}
inline bool same_as(const std::vector<Span>& spans, const Saved& saved) {
    if (spans.size() != saved.size()) return false;
    for (size_t i = 0; i < spans.size(); ++i) {
        if (spans[i].name != saved[i].first || spans[i].bytes != saved[i].second.size()) return false;
        if (std::memcmp(spans[i].data, saved[i].second.data(), spans[i].bytes) != 0) return false;
    }
    return true;
}
inline std::vector<double> grad_values(CpuDecoder& d) {
    std::vector<double> out;
    for (const Span& s : d.gradients()) {
        const double* p = static_cast<const double*>(s.data);
        out.insert(out.end(), p, p + s.bytes / sizeof(double));
    }
    return out;
}
inline std::vector<uint16_t> read_u16(const Span& s) {
    std::vector<uint16_t> out(s.bytes / 2);
    std::memcpy(out.data(), s.data, s.bytes);
    return out;
}
inline std::vector<int8_t> read_i8(const Span& s) {
    std::vector<int8_t> out(s.bytes);
    std::memcpy(out.data(), s.data, s.bytes);
    return out;
}

// Independent forward reference: one batch row at a time, plain nested loops.
struct RefModel {
    Config c;
    int W, H, G, D, F, V, KV, group, seq, layers, outq;
    std::vector<double> p, cosT, sinT;
    std::vector<size_t> off;
    RefModel(const Config& cfg, std::vector<double> params) : c(cfg), p(std::move(params)) {
        W = c.width; H = c.heads; G = c.kv_heads; D = c.dim(); F = c.ffn; V = c.vocab;
        KV = D * G; group = H / G; seq = c.seq; layers = c.layers; outq = W + 2 * KV;
        size_t cur = 0;
        auto add = [&](int out, int in) { off.push_back(cur); cur += static_cast<size_t>(out) * in; };
        add(V, W);
        for (int l = 0; l < layers; ++l) {
            add(W, 1); add(outq, W); add(D, 1); add(D, 1); add(W, W); add(W, 1); add(2 * F, W); add(W, F);
        }
        add(W, 1);
        const int half = D / 2;
        cosT.assign(static_cast<size_t>(seq) * half, 0.0);
        sinT.assign(static_cast<size_t>(seq) * half, 0.0);
        for (int j = 0; j < half; ++j) {
            const float inv = static_cast<float>(std::pow(c.theta, -2.0f * static_cast<float>(j) / static_cast<float>(D)));
            for (int t = 0; t < seq; ++t) {
                cosT[static_cast<size_t>(t) * half + j] = f32(bf16(std::cos(static_cast<float>(t) * inv)));
                sinT[static_cast<size_t>(t) * half + j] = f32(bf16(std::sin(static_cast<float>(t) * inv)));
            }
        }
    }
    std::vector<double> nlls(const uint16_t* ids, const uint16_t* labels, std::vector<double>* features=nullptr) const {
        if(features) features->clear();
        std::vector<double> out(static_cast<size_t>(c.tokens()), 0.0);
        const int half = D / 2;
        for (int b = 0; b < c.batch; ++b) {
            const int base = b * seq;
            std::vector<std::vector<double>> x(seq, std::vector<double>(W));
            for (int t = 0; t < seq; ++t)
                for (int w = 0; w < W; ++w) x[t][w] = p[static_cast<size_t>(ids[base + t]) * W + w];
            for (int l = 0; l < layers; ++l) {
                const double* g1 = &p[off[1 + 8 * l + 0]];
                const double* Wq = &p[off[1 + 8 * l + 1]];
                const double* qn = &p[off[1 + 8 * l + 2]];
                const double* kn = &p[off[1 + 8 * l + 3]];
                const double* Wo = &p[off[1 + 8 * l + 4]];
                const double* g2 = &p[off[1 + 8 * l + 5]];
                const double* Wgu = &p[off[1 + 8 * l + 6]];
                const double* Wd = &p[off[1 + 8 * l + 7]];
                std::vector<std::vector<double>> a(seq, std::vector<double>(W));
                for (int t = 0; t < seq; ++t) {
                    double ss = 0;
                    for (int w = 0; w < W; ++w) ss += x[t][w] * x[t][w];
                    const double s = 1.0 / std::sqrt(ss / W + c.eps);
                    for (int w = 0; w < W; ++w) a[t][w] = x[t][w] * s * g1[w];
                }
                std::vector<std::vector<double>> z(seq, std::vector<double>(outq));
                for (int t = 0; t < seq; ++t)
                    for (int o = 0; o < outq; ++o) {
                        double sum = 0;
                        for (int w = 0; w < W; ++w) sum += a[t][w] * Wq[static_cast<size_t>(o) * W + w];
                        z[t][o] = sum;
                    }
                std::vector<std::vector<std::vector<double>>> qr(seq, std::vector<std::vector<double>>(H, std::vector<double>(D)));
                std::vector<std::vector<std::vector<double>>> kr(seq, std::vector<std::vector<double>>(G, std::vector<double>(D)));
                std::vector<std::vector<std::vector<double>>> vv(seq, std::vector<std::vector<double>>(G, std::vector<double>(D)));
                for (int t = 0; t < seq; ++t) {
                    for (int h = 0; h < H; ++h) {
                        std::vector<double> vec(D);
                        double ss = 0;
                        for (int d = 0; d < D; ++d) { vec[d] = z[t][h * D + d]; ss += vec[d] * vec[d]; }
                        const double s = 1.0 / std::sqrt(ss / D + c.eps);
                        for (int d = 0; d < D; ++d) vec[d] *= s * qn[d];
                        for (int j = 0; j < half; ++j) {
                            const double e = vec[2 * j], o = vec[2 * j + 1];
                            const double cc = cosT[static_cast<size_t>(t) * half + j];
                            const double sn = sinT[static_cast<size_t>(t) * half + j];
                            qr[t][h][2 * j] = e * cc - o * sn;
                            qr[t][h][2 * j + 1] = o * cc + e * sn;
                        }
                    }
                    for (int g = 0; g < G; ++g) {
                        std::vector<double> vec(D);
                        double ss = 0;
                        for (int d = 0; d < D; ++d) { vec[d] = z[t][W + g * D + d]; ss += vec[d] * vec[d]; }
                        const double s = 1.0 / std::sqrt(ss / D + c.eps);
                        for (int d = 0; d < D; ++d) vec[d] *= s * kn[d];
                        for (int j = 0; j < half; ++j) {
                            const double e = vec[2 * j], o = vec[2 * j + 1];
                            const double cc = cosT[static_cast<size_t>(t) * half + j];
                            const double sn = sinT[static_cast<size_t>(t) * half + j];
                            kr[t][g][2 * j] = e * cc - o * sn;
                            kr[t][g][2 * j + 1] = o * cc + e * sn;
                        }
                        for (int d = 0; d < D; ++d) vv[t][g][d] = z[t][W + KV + g * D + d];
                    }
                }
                const double ascale = 1.0 / std::sqrt(static_cast<double>(D));
                std::vector<std::vector<std::vector<double>>> att(seq, std::vector<std::vector<double>>(H, std::vector<double>(D, 0.0)));
                for (int t = 0; t < seq; ++t) {
                    for (int h = 0; h < H; ++h) {
                        const int g = h / group;
                        std::vector<double> score(t + 1);
                        double mx = -std::numeric_limits<double>::infinity();
                        for (int j = 0; j <= t; ++j) {
                            double dot = 0;
                            for (int d = 0; d < D; ++d) dot += qr[t][h][d] * kr[j][g][d];
                            score[j] = dot * ascale;
                            if (score[j] > mx) mx = score[j];
                        }
                        double sum = 0;
                        for (int j = 0; j <= t; ++j) { score[j] = std::exp(score[j] - mx); sum += score[j]; }
                        for (int j = 0; j <= t; ++j) score[j] /= sum;
                        for (int d = 0; d < D; ++d) {
                            double acc = 0;
                            for (int j = 0; j <= t; ++j) acc += score[j] * vv[j][g][d];
                            att[t][h][d] = acc;
                        }
                    }
                }
                std::vector<std::vector<double>> skip(seq, std::vector<double>(W));
                for (int t = 0; t < seq; ++t) {
                    for (int w = 0; w < W; ++w) {
                        double sum = 0;
                        for (int h = 0; h < H; ++h)
                            for (int d = 0; d < D; ++d)
                                sum += att[t][h][d] * Wo[static_cast<size_t>(w) * W + h * D + d];
                        skip[t][w] = x[t][w] + sum;
                    }
                }
                std::vector<std::vector<double>> tn(seq, std::vector<double>(W));
                for (int t = 0; t < seq; ++t) {
                    double ss = 0;
                    for (int w = 0; w < W; ++w) ss += skip[t][w] * skip[t][w];
                    const double s = 1.0 / std::sqrt(ss / W + c.eps);
                    for (int w = 0; w < W; ++w) tn[t][w] = skip[t][w] * s * g2[w];
                }
                std::vector<std::vector<double>> gu(seq, std::vector<double>(2 * F));
                for (int t = 0; t < seq; ++t)
                    for (int o = 0; o < 2 * F; ++o) {
                        double sum = 0;
                        for (int w = 0; w < W; ++w) sum += tn[t][w] * Wgu[static_cast<size_t>(o) * W + w];
                        gu[t][o] = sum;
                    }
                std::vector<std::vector<double>> act(seq, std::vector<double>(F));
                for (int t = 0; t < seq; ++t)
                    for (int f = 0; f < F; ++f) {
                        const double gate = gu[t][f], up = gu[t][F + f];
                        act[t][f] = gate / (1.0 + std::exp(-gate)) * up;
                    }
                std::vector<std::vector<double>> y(seq, std::vector<double>(W));
                for (int t = 0; t < seq; ++t)
                    for (int w = 0; w < W; ++w) {
                        double sum = 0;
                        for (int f = 0; f < F; ++f) sum += act[t][f] * Wd[static_cast<size_t>(w) * F + f];
                        y[t][w] = skip[t][w] + sum;
                    }
                x = std::move(y);
            }
            const double* gf = &p[off[1 + 8 * layers]];
            for (int t = 0; t < seq; ++t) {
                double ss = 0;
                for (int w = 0; w < W; ++w) ss += x[t][w] * x[t][w];
                const double s = 1.0 / std::sqrt(ss / W + c.eps);
                std::vector<double> hh(W);
                for (int w = 0; w < W; ++w) hh[w] = x[t][w] * s * gf[w];
                double mx = -std::numeric_limits<double>::infinity();
                if(features) features->insert(features->end(),hh.begin(),hh.end());
                std::vector<double> logits(V);
                for (int v = 0; v < V; ++v) {
                    double sum = 0;
                    for (int w = 0; w < W; ++w) sum += hh[w] * p[static_cast<size_t>(v) * W + w];
                    logits[v] = sum;
                    if (sum > mx) mx = sum;
                }
                double sum = 0;
                for (int v = 0; v < V; ++v) { logits[v] = std::exp(logits[v] - mx); sum += logits[v]; }
                const int lab = static_cast<int>(labels[base + t]);
                out[base + t] = mx + std::log(sum) - std::log(logits[lab]) - mx;
            }
        }
        return out;
    }
};

// Independent PEM16 step, derived from PEM16/src/optim.cu.
struct RefPem {
    static float restore(uint16_t w, int8_t r) {
        const int raw = static_cast<int>(w);
        const int mag = ((raw & 0x7fff) << 8) + ((raw & 0x8000) ? -static_cast<int>(r) : static_cast<int>(r));
        return bfloat((static_cast<uint32_t>(raw & 0x8000) << 16) | (static_cast<uint32_t>(mag) << 8));
    }
    static void store(float x, uint32_t rb, uint16_t& w, int8_t& r) {
        const uint32_t bits = fbits(x);
        const int sign = static_cast<int>(bits >> 31);
        const uint32_t mag = std::min(bits & 0x7fffffffu, 0x7f7f0000u);
        const int fine = static_cast<int>((mag + (rb & 255u)) >> 8);
        const int base = (fine + 128 - sign) >> 8;
        const int delta = fine - (base << 8);
        r = static_cast<int8_t>(sign ? -delta : delta);
        w = static_cast<uint16_t>((sign << 15) | base);
    }
    static uint32_t mix(uint32_t x) {
        x = (x ^ (x >> 16)) * 0x7feb352du;
        x = (x ^ (x >> 15)) * 0x846ca68bu;
        return x ^ (x >> 16);
    }
    static uint32_t encode(float s, uint32_t rb) {
        const int rounded = static_cast<int>((fbits(s) + (rb & 0xfffffu)) >> 20) - ((127 - 30) << 3);
        return static_cast<uint32_t>(std::max(0, std::min(255, rounded)));
    }
    static void step(std::vector<uint16_t>& w, std::vector<uint16_t>& st, std::vector<int8_t>& res,
                     const std::vector<double>& g, size_t offset, size_t n, float lr, const Config& c,
                     float scale, uint64_t seed, uint64_t step_no, const std::vector<float>* ratios=nullptr) {
        uint64_t k = seed + step_no * 0x9e3779b97f4a7c15ULL;
        k = (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9ULL;
        k = (k ^ (k >> 27)) * 0x94d049bb133111ebULL;
        k ^= k >> 31;
        const uint32_t kx = static_cast<uint32_t>(k >> 32) | 1u, ky = static_cast<uint32_t>(k);
        const bool first = step_no == 1;
        for (size_t i = 0; i < n; ++i) {
            const size_t at = offset + i;
            const uint32_t q = st[at];
            const int dir = static_cast<int>((q & 255u) ^ 128u) - 128;
            const float old_s = first ? 0.f : bfloat(static_cast<uint32_t>(((127 - 30) << 3) + (q >> 8)) << 20);
            const float old_m = old_s * (static_cast<float>(dir) * (1.f / 127.f));
            const float gv = static_cast<float>(g[at]);
            const float clipped = f32(bf16(gv * scale));
            const float dg = (1.f - c.beta) * clipped;
            const float m = std::fma(c.beta, old_m, dg);
            const float s = std::fmax(std::fmax(c.rho * old_s, c.opt_eps), std::fma(c.beta, old_s, std::fabs(dg)));
            const float d = std::fmin(1.f, std::fmax(-1.f, ratios ? ratios->at(i) : m / s));
            const uint32_t u = mix(kx * static_cast<uint32_t>(i) + ky);
            const uint32_t v = mix((kx + 2u) * static_cast<uint32_t>(i) + (ky ^ 0x68bc21ebu));
            const float z = 127.f * d;
            const int lo = static_cast<int>(std::floor(z));
            const int code = lo + (static_cast<float>(u >> 8) * 0x1p-24f < z - static_cast<float>(lo) ? 1 : 0);
            st[at] = static_cast<uint16_t>((encode(s, v) << 8) | (static_cast<uint32_t>(code) & 255u));
            const float xw = restore(w[at], res[at]);
            const float next = std::fma(-lr, std::fma(c.decay, xw, d), xw);
            store(next, u, w[at], res[at]);
        }
    }
};

} // namespace ptcpu_test
