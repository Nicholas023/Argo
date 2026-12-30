#include <vela/attention.hpp>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using vela::BFloat16;

constexpr int kDim = 64;
constexpr double kScale = 0.125; // 1 / sqrt(64), so the softmax uses Q K^T / 8.

// BF16 tolerances allow rounding P and dS to BF16 for tensor cores and BF16 output.
constexpr double kOutAbs = 0.015;
constexpr double kOutRel = 0.015;
constexpr double kLseAbs = 5e-4;
constexpr double kLseRel = 2e-4;
constexpr double kGradAbs = 0.03;
constexpr double kGradRel = 0.02;

[[noreturn]] void fail(const std::string& message) { throw std::runtime_error(message); }

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) fail(std::string(what) + ": " + cudaGetErrorString(error));
}

template <class Fn>
void expect_invalid(const char* name, Fn&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    } catch (const std::exception& error) {
        fail(std::string(name) + ": wrong exception: " + error.what());
    }
    fail(std::string(name) + ": was not rejected");
}

BFloat16 bf(float x) { return __float2bfloat16_rn(x); }

double as_double(float x) { return static_cast<double>(x); }
double as_double(BFloat16 x) { return static_cast<double>(__bfloat162float(x)); }

struct Rng {
    std::uint32_t state;
    explicit Rng(std::uint32_t seed) : state(seed ? seed : 0x1234567u) {}
    std::uint32_t next() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return state;
    }
    float uniform() {
        return (static_cast<float>(next() >> 8) + 0.5f) * (2.0f / 16777216.0f) - 1.0f;
    }
};

struct HostInputs {
    std::vector<BFloat16> q, k, v, dO;
};

HostInputs make_inputs(const vela::AttentionConfig& cfg, std::uint32_t seed) {
    const std::size_t qn = static_cast<std::size_t>(cfg.batch_size) * cfg.sequence_length * cfg.query_heads * kDim;
    const std::size_t kvn = static_cast<std::size_t>(cfg.batch_size) * cfg.sequence_length * cfg.kv_heads * kDim;
    HostInputs in;
    in.q.resize(qn);
    in.k.resize(kvn);
    in.v.resize(kvn);
    in.dO.resize(qn);
    Rng rng(seed);
    auto fill = [&](std::vector<BFloat16>& x) {
        for (BFloat16& e : x) e = bf(rng.uniform());
    };
    fill(in.q);
    fill(in.k);
    fill(in.v);
    fill(in.dO);
    return in;
}

struct DevBuf {
    void* p = nullptr;
    std::size_t bytes = 0;
    explicit DevBuf(std::size_t b) : bytes(b) {
        check(cudaMalloc(&p, b ? b : 1), "cudaMalloc");
    }
    ~DevBuf() { if (p) cudaFree(p); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    template <class T> T* as() const { return static_cast<T*>(p); }
};

template <class T>
void upload(const DevBuf& d, const std::vector<T>& h, cudaStream_t stream) {
    check(cudaMemcpyAsync(d.p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice, stream), "upload");
}

template <class T>
void download(const DevBuf& d, std::vector<T>& h, cudaStream_t stream) {
    check(cudaMemcpyAsync(h.data(), d.p, h.size() * sizeof(T), cudaMemcpyDeviceToHost, stream), "download");
}

struct DeviceSet {
    std::size_t qn, kvn, rn;
    DevBuf q, k, v, dO, o, lse, dQ, dK, dV, ws;
    DeviceSet(const vela::AttentionPlan& plan, const HostInputs& in)
        : qn(in.q.size()), kvn(in.k.size()), rn(in.q.size() / kDim),
          q(qn * sizeof(BFloat16)), k(kvn * sizeof(BFloat16)), v(kvn * sizeof(BFloat16)),
          dO(qn * sizeof(BFloat16)), o(qn * sizeof(BFloat16)), lse(rn * sizeof(float)),
          dQ(qn * sizeof(BFloat16)), dK(kvn * sizeof(BFloat16)), dV(kvn * sizeof(BFloat16)),
          ws(plan.workspace_bytes()) {}
    void upload_inputs(const HostInputs& in, cudaStream_t stream) {
        upload(q, in.q, stream);
        upload(k, in.k, stream);
        upload(v, in.v, stream);
        upload(dO, in.dO, stream);
    }
};

struct Outputs {
    std::vector<BFloat16> o, dQ, dK, dV;
    std::vector<float> lse;
};

Outputs run_pipeline(const vela::AttentionPlan& plan, DeviceSet& d, cudaStream_t stream) {
    // Poison every output and the scratch buffer so missed writes cannot pass by luck.
    check(cudaMemsetAsync(d.o.p, 0xA5, d.o.bytes, stream), "clear output");
    check(cudaMemsetAsync(d.lse.p, 0xA5, d.lse.bytes, stream), "clear lse");
    check(cudaMemsetAsync(d.dQ.p, 0xA5, d.dQ.bytes, stream), "clear dQ");
    check(cudaMemsetAsync(d.dK.p, 0xA5, d.dK.bytes, stream), "clear dK");
    check(cudaMemsetAsync(d.dV.p, 0xA5, d.dV.bytes, stream), "clear dV");
    check(cudaMemsetAsync(d.ws.p, 0xFF, d.ws.bytes, stream), "poison workspace");

    vela::ForwardArgs f{};
    f.q = d.q.as<BFloat16>();
    f.k = d.k.as<BFloat16>();
    f.v = d.v.as<BFloat16>();
    f.output = d.o.as<BFloat16>();
    f.lse = d.lse.as<float>();
    f.workspace = nullptr;
    f.workspace_bytes = 0;
    f.stream = stream;
    plan.forward(f);

    vela::BackwardArgs b{};
    b.q = d.q.as<BFloat16>();
    b.k = d.k.as<BFloat16>();
    b.v = d.v.as<BFloat16>();
    b.output = d.o.as<BFloat16>();
    b.lse = d.lse.as<float>();
    b.grad_output = d.dO.as<BFloat16>();
    b.grad_q = d.dQ.as<BFloat16>();
    b.grad_k = d.dK.as<BFloat16>();
    b.grad_v = d.dV.as<BFloat16>();
    b.workspace = d.ws.p;
    b.workspace_bytes = d.ws.bytes;
    b.stream = stream;
    plan.backward(b);

    Outputs out;
    out.o.resize(d.qn);
    out.lse.resize(d.rn);
    out.dQ.resize(d.qn);
    out.dK.resize(d.kvn);
    out.dV.resize(d.kvn);
    download(d.o, out.o, stream);
    download(d.lse, out.lse, stream);
    download(d.dQ, out.dQ, stream);
    download(d.dK, out.dK, stream);
    download(d.dV, out.dV, stream);
    check(cudaStreamSynchronize(stream), "stream synchronize");
    return out;
}

// Independent CPU FP64 oracle. Only BF16/float conversions touch CUDA headers;
// all scores, softmax, O, LSE and gradients below use host double arithmetic.
struct Reference {
    int B, T, H, KV;
    std::vector<double> q, k, v, dO;
    std::vector<double> o, lse, dq, dk, dv;

    static std::vector<double> widen(const std::vector<BFloat16>& x) {
        std::vector<double> y(x.size());
        for (std::size_t i = 0; i < x.size(); ++i) y[i] = as_double(x[i]);
        return y;
    }

    Reference(const vela::AttentionConfig& cfg, const HostInputs& in)
        : B(cfg.batch_size), T(cfg.sequence_length), H(cfg.query_heads), KV(cfg.kv_heads),
          q(widen(in.q)), k(widen(in.k)), v(widen(in.v)), dO(widen(in.dO)) {}

    std::size_t qrow(int b, int t, int h) const {
        return ((static_cast<std::size_t>(b) * T + t) * H + h) * kDim;
    }
    std::size_t kvrow(int b, int t, int h) const {
        return ((static_cast<std::size_t>(b) * T + t) * KV + h) * kDim;
    }
    std::size_t lrow(int b, int t, int h) const {
        return (static_cast<std::size_t>(b) * T + t) * H + h;
    }

    void forward() {
        o.assign(q.size(), 0.0);
        lse.assign(static_cast<std::size_t>(B) * T * H, 0.0);
        std::vector<double> s(T);
        const int group = H / KV;
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < H; ++h) {
                const int kh = h / group;
                for (int t = 0; t < T; ++t) {
                    const double* qr = &q[qrow(b, t, h)];
                    double peak = -std::numeric_limits<double>::infinity();
                    for (int j = 0; j <= t; ++j) {
                        const double* kr = &k[kvrow(b, j, kh)];
                        double dot = 0.0;
                        for (int d = 0; d < kDim; ++d) dot += qr[d] * kr[d];
                        s[j] = dot * kScale;
                        peak = std::max(peak, s[j]);
                    }
                    double sum = 0.0;
                    for (int j = 0; j <= t; ++j) {
                        s[j] = std::exp(s[j] - peak);
                        sum += s[j];
                    }
                    lse[lrow(b, t, h)] = peak + std::log(sum);
                    double* orow = &o[qrow(b, t, h)];
                    for (int j = 0; j <= t; ++j) {
                        const double p = s[j] / sum;
                        const double* vr = &v[kvrow(b, j, kh)];
                        for (int d = 0; d < kDim; ++d) orow[d] += p * vr[d];
                    }
                }
            }
        }
    }

    // Use only the FP64 oracle output, independent of the GPU under test.
    void backward() {
        dq.assign(q.size(), 0.0);
        dk.assign(k.size(), 0.0);
        dv.assign(v.size(), 0.0);
        const int group = H / KV;
        for (int b = 0; b < B; ++b) {
            for (int h = 0; h < H; ++h) {
                const int kh = h / group;
                for (int t = 0; t < T; ++t) {
                    const std::size_t qoff = qrow(b, t, h);
                    const double* qr = &q[qoff];
                    const double* dOr = &dO[qoff];
                    double delta = 0.0;
                    for (int d = 0; d < kDim; ++d) delta += o[qoff + d] * dOr[d];
                    const double l = lse[lrow(b, t, h)];
                    double* dqr = &dq[qoff];
                    for (int j = 0; j <= t; ++j) {
                        const std::size_t koff = kvrow(b, j, kh);
                        const double* kr = &k[koff];
                        const double* vr = &v[koff];
                        double score = 0.0, dp = 0.0;
                        for (int d = 0; d < kDim; ++d) {
                            score += qr[d] * kr[d];
                            dp += dOr[d] * vr[d];
                        }
                        const double p = std::exp(score * kScale - l);
                        const double ds = p * (dp - delta) * kScale;
                        double* dkr = &dk[koff];
                        double* dvr = &dv[koff];
                        for (int d = 0; d < kDim; ++d) {
                            dqr[d] += ds * kr[d];
                            dkr[d] += ds * qr[d];
                            dvr[d] += p * dOr[d];
                        }
                    }
                }
            }
        }
    }
};

struct Stats {
    double max_abs;
    double rel_l2;
    bool finite;
};

template <class T>
Stats compare(const std::vector<T>& got, const std::vector<double>& ref) {
    if (got.size() != ref.size()) fail("compare size mismatch");
    double max_abs = 0.0, num = 0.0, den = 0.0;
    bool finite = true;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = as_double(got[i]);
        if (!std::isfinite(g)) finite = false;
        const double diff = g - ref[i];
        max_abs = std::max(max_abs, std::abs(diff));
        num += diff * diff;
        den += ref[i] * ref[i];
    }
    if (den == 0.) return {max_abs, num == 0. ? 0. : std::numeric_limits<double>::infinity(), finite};
    return {max_abs, std::sqrt(num / den), finite};
}

void verify(const char* label, const Stats& s, double abs_tol, double rel_tol) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s finite=%d max_abs=%.6g rel_l2=%.6g (limits abs<=%.4g rel<=%.4g)",
                  label, static_cast<int>(s.finite), s.max_abs, s.rel_l2, abs_tol, rel_tol);
    if (!s.finite || !(s.max_abs <= abs_tol) || !(s.rel_l2 <= rel_tol)) fail(buf);
}

template <class T>
bool bytes_equal(const std::vector<T>& a, const std::vector<T>& b) {
    return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(T)) == 0;
}

void require_same(const Outputs& a, const Outputs& b, const char* what) {
    if (!bytes_equal(a.o, b.o) || !bytes_equal(a.lse, b.lse) || !bytes_equal(a.dQ, b.dQ) ||
        !bytes_equal(a.dK, b.dK) || !bytes_equal(a.dV, b.dV)) {
        fail(std::string(what) + ": outputs are not bitwise identical");
    }
}

template <class T>
bool prefix_equal(const std::vector<T>& a, const std::vector<T>& b,
                  int B, int steps, int width, int cut) {
    if (a.size() != b.size() || a.size() != static_cast<std::size_t>(B) * steps * width) return false;
    const std::size_t n = static_cast<std::size_t>(cut) * width * sizeof(T);
    for (int i = 0; i < B; ++i) {
        const std::size_t off = static_cast<std::size_t>(i) * steps * width;
        if (std::memcmp(a.data() + off, b.data() + off, n) != 0) return false;
    }
    return true;
}

struct StreamGuard {
    cudaStream_t s = nullptr;
    ~StreamGuard() { if (s) cudaStreamDestroy(s); }
};

void test_case(const vela::AttentionConfig& cfg, bool non_default) {
    StreamGuard guard;
    cudaStream_t stream = nullptr;
    if (non_default) {
        check(cudaStreamCreateWithFlags(&guard.s, cudaStreamNonBlocking), "create non-blocking stream");
        stream = guard.s;
    }
    const std::uint32_t seed = 0x9E3779B9u ^
        static_cast<std::uint32_t>(cfg.batch_size * 1000003 + cfg.sequence_length * 10007 +
                                   cfg.query_heads * 1009 + cfg.kv_heads * 97);
    const HostInputs in = make_inputs(cfg, seed);
    const vela::AttentionPlan plan(cfg);
    DeviceSet d(plan, in);
    d.upload_inputs(in, stream);

    const Outputs out = run_pipeline(plan, d, stream);
    for (int b = 0; b < cfg.batch_size; ++b) {
        const int width = cfg.query_heads * kDim;
        for (int i = 0; i < width; ++i) {
            if (as_double(out.dQ[b * cfg.sequence_length * width + i]) != 0.)
                fail("the first query must have exactly zero gradient");
        }
    }
    Reference ref(cfg, in);
    ref.forward();
    ref.backward();
    const Stats so = compare(out.o, ref.o);
    const Stats sl = compare(out.lse, ref.lse);
    const Stats sq = compare(out.dQ, ref.dq);
    const Stats sk = compare(out.dK, ref.dk);
    const Stats sv = compare(out.dV, ref.dv);
    verify("O", so, kOutAbs, kOutRel);
    verify("LSE", sl, kLseAbs, kLseRel);
    verify("dQ", sq, kGradAbs, kGradRel);
    verify("dK", sk, kGradAbs, kGradRel);
    verify("dV", sv, kGradAbs, kGradRel);

    // Same plan twice, then a fresh plan: every output must match bit for bit.
    const Outputs again = run_pipeline(plan, d, stream);
    require_same(out, again, "repeat with same plan");
    const vela::AttentionPlan fresh(cfg);
    const Outputs other = run_pipeline(fresh, d, stream);
    require_same(out, other, "repeat with fresh plan");

    const char* pitch = (cfg.query_stride || cfg.kv_stride) ? "explicit" : "zero";
    std::printf("PASS B=%d T=%d H=%d KV=%d stream=%s pitch=%s finite=%d bitwise=repeat+fresh\n",
                cfg.batch_size, cfg.sequence_length, cfg.query_heads, cfg.kv_heads,
                non_default ? "nonblocking" : "default", pitch, static_cast<int>(so.finite));
    std::printf("     max_abs/rel_l2: O %.6g/%.6g  LSE %.6g/%.6g  dQ %.6g/%.6g  dK %.6g/%.6g  dV %.6g/%.6g\n",
                so.max_abs, so.rel_l2, sl.max_abs, sl.rel_l2, sq.max_abs, sq.rel_l2,
                sk.max_abs, sk.rel_l2, sv.max_abs, sv.rel_l2);
}

void test_causal_prefix() {
    const vela::AttentionConfig cfg{2, 129, 12, 4, kDim, true, true, 0, 0};
    const HostInputs in = make_inputs(cfg, 0xCA51D000u);
    const vela::AttentionPlan plan(cfg);
    DeviceSet d(plan, in);
    d.upload_inputs(in, nullptr);
    const Outputs base = run_pipeline(plan, d, nullptr);
    const int cuts[] = {33, 65};
    for (int cut : cuts) {
        HostInputs changed = in;
        Rng rng(0xBEEF0000u + static_cast<std::uint32_t>(cut));
        for (int b = 0; b < cfg.batch_size; ++b) {
            for (int t = cut; t < cfg.sequence_length; ++t) {
                for (int kh = 0; kh < cfg.kv_heads; ++kh) {
                    const std::size_t off = ((static_cast<std::size_t>(b) * cfg.sequence_length + t) * cfg.kv_heads + kh) * kDim;
                    for (int dd = 0; dd < kDim; ++dd) {
                        changed.k[off + dd] = bf(rng.uniform());
                        changed.v[off + dd] = bf(rng.uniform());
                    }
                }
            }
        }
        if (bytes_equal(changed.k, in.k) || bytes_equal(changed.v, in.v)) fail("prefix test did not alter future K/V");
        upload(d.k, changed.k, nullptr);
        upload(d.v, changed.v, nullptr);
        const Outputs mod = run_pipeline(plan, d, nullptr);
        const int B = cfg.batch_size, T = cfg.sequence_length, H = cfg.query_heads;
        if (!prefix_equal(base.o, mod.o, B, T, H * kDim, cut) ||
            !prefix_equal(base.lse, mod.lse, B, T, H, cut) ||
            !prefix_equal(base.dQ, mod.dQ, B, T, H * kDim, cut)) {
            fail("causal prefix changed after modifying future K/V");
        }
        // Prefix write was bitwise equal, so a whole-tensor difference must be in the suffix.
        // dK/dV at j < cut are not prefix-invariant: later queries attend those positions and
        // their delta = dot(O, dO) changes when future K/V changes.
        if (bytes_equal(base.o, mod.o) || bytes_equal(base.lse, mod.lse) || bytes_equal(base.dQ, mod.dQ)) {
            fail("modifying future K/V did not change the suffix");
        }
        std::printf("PASS causal cut=%d: O/LSE/dQ for t<cut bitwise identical; suffix changed\n", cut);
    }
}

void test_workspace() {
    const vela::AttentionConfig cfg{2, 33, 12, 4, kDim, true, true, 0, 0};
    const HostInputs in = make_inputs(cfg, 0x12345678u);
    const vela::AttentionPlan plan(cfg);
    const std::size_t ws = plan.workspace_bytes();
    const std::size_t min_ws = static_cast<std::size_t>(cfg.batch_size) * cfg.sequence_length * cfg.query_heads * sizeof(float);
    if (ws < min_ws || ws % alignof(float) != 0) fail("workspace_bytes contract violated");
    DeviceSet d(plan, in);
    d.upload_inputs(in, nullptr);
    (void)run_pipeline(plan, d, nullptr); // Exact advertised workspace must work.
    vela::BackwardArgs b{};
    b.q = d.q.as<BFloat16>();
    b.k = d.k.as<BFloat16>();
    b.v = d.v.as<BFloat16>();
    b.output = d.o.as<BFloat16>();
    b.lse = d.lse.as<float>();
    b.grad_output = d.dO.as<BFloat16>();
    b.grad_q = d.dQ.as<BFloat16>();
    b.grad_k = d.dK.as<BFloat16>();
    b.grad_v = d.dV.as<BFloat16>();
    b.workspace = d.ws.p;
    b.workspace_bytes = ws - 1;
    b.stream = nullptr;
    expect_invalid("backward workspace one byte short", [&] { plan.backward(b); });
    std::printf("PASS workspace_bytes=%zu: exact size accepted, %zu bytes rejected\n", ws, ws - 1);
}

void test_invalid_configs() {
    const vela::AttentionConfig base{2, 33, 12, 4, kDim, true, true, 0, 0};
    int rejected = 0;
    auto bad = [&](const char* name, auto mutate) {
        vela::AttentionConfig c = base;
        mutate(c);
        expect_invalid(name, [&] { vela::AttentionPlan plan(c); });
        ++rejected;
    };
    bad("batch_size=0", [](auto& c) { c.batch_size = 0; });
    bad("grid.z overflow", [](auto& c) { c.batch_size = vela::Limits::grid_z + 1; });
    bad("Q offset overflow", [](auto& c) {
        c.sequence_length = vela::Limits::sequence;
        c.batch_size = vela::Limits::max_batch(c.sequence_length, c.query_heads) + 1;
    });
    auto edge = base;
    edge.sequence_length = vela::Limits::sequence;
    edge.batch_size = vela::Limits::max_batch(edge.sequence_length, edge.query_heads);
    const vela::AttentionPlan largest(edge);
    if (largest.workspace_bytes() != sizeof(float) * edge.batch_size * edge.sequence_length * edge.query_heads)
        fail("workspace at batch limit");
    bad("sequence_length=0", [](auto& c) { c.sequence_length = 0; });
    bad("sequence_length=8193", [](auto& c) { c.sequence_length = 8193; });
    bad("query_heads=0", [](auto& c) { c.query_heads = 0; });
    bad("query_heads=13", [](auto& c) { c.query_heads = 13; });
    bad("kv_heads=0", [](auto& c) { c.kv_heads = 0; });
    bad("kv_heads=5 does not divide 12", [](auto& c) { c.kv_heads = 5; });
    bad("head_dim=32", [](auto& c) { c.head_dim = 32; });
    bad("head_dim=128", [](auto& c) { c.head_dim = 128; });
    bad("causal=false", [](auto& c) { c.causal = false; });
    bad("deterministic=false", [](auto& c) { c.deterministic = false; });
    bad("query_stride=-64", [](auto& c) { c.query_stride = -64; });
    bad("query_stride=H*64-1", [](auto& c) { c.query_stride = c.query_heads * kDim - 1; });
    bad("kv_stride=-64", [](auto& c) { c.kv_stride = -64; });
    bad("kv_stride=KV*64-1", [](auto& c) { c.kv_stride = c.kv_heads * kDim - 1; });
    std::printf("PASS invalid shape/mode/stride configs rejected: %d cases\n", rejected);
}

} // namespace

int main() {
    try {
        std::printf("Vela attention_test: CPU FP64 oracle; thresholds O abs<=%.3g rel<=%.3g, "
                    "LSE abs<=%.3g rel<=%.3g, gradients abs<=%.3g rel<=%.3g\n",
                    kOutAbs, kOutRel, kLseAbs, kLseRel, kGradAbs, kGradRel);
        struct Case { int b, t, h, kv; bool non_default; };
        const Case cases[] = {
            {1, 1, 12, 4, false},
            {1, 17, 3, 1, true},
            {1, 67, 4, 4, false},
            {2, 31, 12, 4, false},
            {2, 32, 12, 4, false},
            {3, 33, 12, 4, true},
            {2, 63, 12, 4, false},
            {2, 64, 12, 4, false},
            {3, 65, 12, 4, false},
            {4, 65, 12, 4, true},
            {9, 17, 4, 4, false},
            {2, 129, 12, 4, false},
        };
        for (const Case& item : cases) {
            vela::AttentionConfig cfg{item.b, item.t, item.h, item.kv, kDim, true, true, 0, 0};
            if (item.non_default) {
                // Nonzero token pitches equal to the contiguous span are legal.
                cfg.query_stride = item.h * kDim;
                cfg.kv_stride = item.kv * kDim;
            }
            char name[160];
            std::snprintf(name, sizeof(name), "B=%d T=%d H=%d KV=%d stream=%s",
                          item.b, item.t, item.h, item.kv, item.non_default ? "nonblocking" : "default");
            try {
                test_case(cfg, item.non_default);
            } catch (const std::exception& error) {
                fail(std::string(name) + ": " + error.what());
            }
        }
        try { test_causal_prefix(); } catch (const std::exception& error) { fail(std::string("causal prefix: ") + error.what()); }
        try { test_workspace(); } catch (const std::exception& error) { fail(std::string("workspace: ") + error.what()); }
        try { test_invalid_configs(); } catch (const std::exception& error) { fail(std::string("invalid configs: ") + error.what()); }
        std::printf("ALL PASS\n");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vela_attention_test: FAIL: %s\n", error.what());
        return 1;
    }
}
