#include "pt_cpu_ref.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

using namespace argo;
using namespace argo::pt;
using namespace ptcpu_test;

namespace {

int g_fail = 0, g_checks = 0;
void expect(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_fail; std::cout << "FAIL: " << what << std::endl; }
}
void expect_invalid(const std::function<void()>& f, const std::string& what) {
    bool threw = false;
    try { f(); } catch (const std::invalid_argument&) { threw = true; } catch (...) {}
    expect(threw, what + " (invalid_argument)");
}
void expect_any(const std::function<void()>& f, const std::string& what) {
    bool threw = false;
    try { f(); } catch (const std::exception&) { threw = true; }
    expect(threw, what + " (exception)");
}

bool saved_equal(const Saved& a, const Saved& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i].first != b[i].first || a[i].second != b[i].second) return false;
    }
    return true;
}

MicroStore make_micro(const Config& c, unsigned seed, bool signed_coeffs) {
    MicroStore m;
    const int n = c.tokens();
    m.in.resize(n); m.lab.resize(n); m.coef.resize(n);
    for (int i = 0; i < n; ++i) {
        m.in[i] = static_cast<uint16_t>((i * 7 + seed * 3 + 1) % c.vocab);
        m.lab[i] = static_cast<uint16_t>((i * 5 + seed * 11 + 2) % c.vocab);
        if (signed_coeffs)
            m.coef[i] = static_cast<float>((static_cast<int>((i * 13 + seed * 5) % 17) - 8) * 0.0137);
        else
            m.coef[i] = 1.f / static_cast<float>(n);
    }
    return m;
}

void test_layout_and_init() {
    std::cout << "[layout/init]" << std::endl;
    const Config c = tiny_cfg();
    CpuDecoder d(c);
    const std::vector<ParamSpec> sp = specs(c);
    size_t total = 0;
    for (const ParamSpec& s : sp) total += s.count;
    expect(total == 377728, "tiny parameter count is 377728");
    const std::vector<Span> w = d.weights();
    expect(w.size() == sp.size(), "weights() span count");
    size_t weight_bytes = 0;
    for (size_t i = 0; i < sp.size() && i < w.size(); ++i) {
        expect(w[i].name == sp[i].name, "weight name " + sp[i].name);
        expect(w[i].bytes == sp[i].count * 2, "weight bytes " + sp[i].name);
        weight_bytes += w[i].bytes;
        expect(w[i].data != nullptr, "weight pointer " + sp[i].name);
        const std::vector<uint16_t> codes = read_u16(w[i]);
        for (uint16_t b : codes) {
            if (!std::isfinite(f32(b))) { expect(false, "finite weight " + sp[i].name); break; }
        }
        if (!sp[i].matrix) {
            for (uint16_t b : codes) {
                if (b != 0x3f80u) { expect(false, "unit norm weight " + sp[i].name); break; }
            }
        }
    }
    std::mt19937_64 rng(c.seed);
    for (size_t i = 0; i < sp.size() && i < w.size(); ++i) {
        std::normal_distribution<float> gauss;
        bool same = true;
        for (size_t k = 0; k < sp[i].count; ++k) {
            const float v = sp[i].sigma ? gauss(rng) * sp[i].sigma : 1.f;
            const uint16_t b = bf16(v);
            if (b != static_cast<const uint16_t*>(w[i].data)[k]) { same = false; break; }
        }
        expect(same, "initial RNG/BF16 order " + sp[i].name);
    }
    const std::vector<Span> st = d.state();
    expect(st.size() == sp.size() * 3, "state() span count is 3x parameters");
    for (size_t i = 0; i < sp.size() && i < st.size(); ++i) {
        expect(st[i].name == sp[i].name && st[i].data == w[i].data && st[i].bytes == w[i].bytes,
               "state weight alias " + sp[i].name);
    }
    for (size_t i = 0; i < sp.size(); ++i) {
        const Span& pem = st[sp.size() + 2 * i];
        const Span& res = st[sp.size() + 2 * i + 1];
        expect(pem.name == sp[i].name + ".pem" && pem.bytes == sp[i].count * 2, "pem span " + sp[i].name);
        expect(res.name == sp[i].name + ".residual" && res.bytes == sp[i].count, "residual span " + sp[i].name);
        bool zero = true;
        const uint8_t* pp = static_cast<const uint8_t*>(pem.data);
        for (size_t k = 0; k < pem.bytes; ++k) if (pp[k] != 0) { zero = false; break; }
        const uint8_t* rp = static_cast<const uint8_t*>(res.data);
        for (size_t k = 0; k < res.bytes; ++k) if (rp[k] != 0) { zero = false; break; }
        expect(zero, "zero optimizer state " + sp[i].name);
    }
    const std::vector<Span> gs = d.gradients();
    expect(gs.size() == sp.size(), "gradients() span count");
    for (size_t i = 0; i < sp.size() && i < gs.size(); ++i) {
        expect(gs[i].name == sp[i].name + ".grad" && gs[i].bytes == sp[i].count * sizeof(double),
               "gradient span " + sp[i].name);
        const double* gp = static_cast<const double*>(gs[i].data);
        for (size_t k = 0; k < sp[i].count; ++k) if (gp[k] != 0.0) { expect(false, "zero gradient " + sp[i].name); break; }
    }
    const size_t expected_bytes = weight_bytes * 2 + total + total * sizeof(double)
        + static_cast<size_t>(c.seq) * (c.dim() / 2) * 2 * sizeof(double);
    expect(d.bytes() == expected_bytes, "bytes() reports element buffers");
    expect(d.parameters().size() == total, "parameters() size");
    std::cout << "  params=" << total << " spans=" << sp.size() << " bytes=" << d.bytes() << std::endl;
}

void test_forward_reference() {
    std::cout << "[forward vs independent reference]" << std::endl;
    const Config configs[3] = {small_cfg(), gqa_cfg(0.5f), tiny_cfg()};
    const char* names[3] = {"small", "gqa", "tiny"};
    for (int ci = 0; ci < 3; ++ci) {
        const Config& c = configs[ci];
        CpuDecoder d(c);
        const std::vector<double> p = d.parameters();
        RefModel ref(c, p);
        MicroStore m = make_micro(c, static_cast<unsigned>(ci + 1), true);
        const Evaluation e = d.score(m.get());
        const auto raw = d.score64(m.get());
        const std::vector<double> rn = ref.nlls(m.in.data(), m.lab.data());
        expect(e.nll.size() == rn.size(), "score length");
        double max_abs = 0, max_ref = 0;
        size_t worst = 0;
        for (size_t i = 0; i < rn.size() && i < e.nll.size(); ++i) {
            const double err = std::fabs(raw.at(i) - rn[i]);
            expect(e.nll[i] == static_cast<float>(rn[i]), "bridge float rounds as reference");
            if (err > max_abs) { max_abs = err; worst = i; }
            max_ref = std::max(max_ref, std::fabs(rn[i]));
            expect(err <= 1e-10 + 1e-9 * std::fabs(rn[i]),
                   std::string("score element ") + names[ci] + " #" + std::to_string(i));
        }
        double wl = d.weightedLoss(p, {m.get()});
        double direct = 0;
        for (size_t i = 0; i < e.nll.size(); ++i) direct += static_cast<double>(m.coef[i]) * rn[i];
        expect(std::fabs(wl - direct) <= 1e-10 + 1e-9 * std::fabs(direct), "weightedLoss sums coefficients");
        std::cout << "  " << names[ci] << " tokens=" << rn.size() << " max_abs=" << max_abs
                  << " max_ref=" << max_ref << " worst=" << worst << std::endl;
    }
}

struct CentralStats {
    double max_abs = 0, max_rel = 0, worst_ratio = 0, elapsed = 0;
    size_t violations = 0, checked = 0, worst_index = 0;
};

CentralStats central_diff(const Config& c, const std::vector<MicroStore>& ms, bool full, size_t subset_count) {
    CpuDecoder analytic(c), base(c);
    std::vector<Micro> views;
    for (const MicroStore& m : ms) views.push_back(m.get());
    const Result r = analytic.update(views, 1, 0.0f);
    const std::vector<double> ga = grad_values(analytic);
    const std::vector<double> p = base.parameters();
    expect(ga.size() == p.size(), "gradient length matches parameters");
    const double wl = base.weightedLoss(p, views);
    expect(std::fabs(static_cast<double>(r.loss) - wl) <= 1e-6 + 1e-6 * std::fabs(wl), "Result.loss is weighted objective");
    std::vector<size_t> coords;
    if (full) {
        for (size_t i = 0; i < p.size(); ++i) coords.push_back(i);
    } else {
        std::mt19937_64 rng(20261231ULL);
        std::uniform_int_distribution<size_t> dist(0, p.size() - 1);
        std::vector<bool> seen(p.size(), false);
        seen[0] = true; coords.push_back(0);
        seen[p.size() - 1] = true; coords.push_back(p.size() - 1);
        while (coords.size() < subset_count && coords.size() < p.size()) {
            const size_t idx = dist(rng);
            if (!seen[idx]) { seen[idx] = true; coords.push_back(idx); }
        }
    }
    const double h = 1e-5, atol = 2e-6, rtol = 2e-4;
    CentralStats s;
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<double> q(p.size());
    for (size_t idx : coords) {
        q = p; q[idx] = p[idx] + h; const double fp = base.weightedLoss(q, views);
        q[idx] = p[idx] - h; const double fm = base.weightedLoss(q, views);
        const double fd = (fp - fm) / (2.0 * h);
        const double an = ga[idx];
        const double abs_err = std::fabs(an - fd);
        const double denom = atol + rtol * std::fabs(fd);
        const double ratio = abs_err / denom;
        if (abs_err > s.max_abs) { s.max_abs = abs_err; s.worst_index = idx; }
        s.max_rel = std::max(s.max_rel, abs_err / (std::fabs(fd) + 1e-300));
        s.worst_ratio = std::max(s.worst_ratio, ratio);
        if (ratio > 1.0) ++s.violations;
        ++s.checked;
    }
    s.elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return s;
}

void test_central_differences() {
    std::cout << "[central differences]" << std::endl;
    {
        const Config c = small_cfg();
        MicroStore m = make_micro(c, 3, true);
        m.coef = {0.2f, -0.3f, 0.17f};
        const CentralStats s = central_diff(c, {m}, true, 0);
        std::cout << "  full small checked=" << s.checked << " violations=" << s.violations
                  << " max_abs=" << s.max_abs << " worst_ratio=" << s.worst_ratio
                  << " worst_index=" << s.worst_index << " seconds=" << s.elapsed << std::endl;
        expect(s.checked == 18752, "full small coordinate count 18752");
        expect(s.violations == 0, "full small central differences within 2e-6/2e-4");
    }
    {
        const Config c = gqa_cfg(0.5f);
        MicroStore m1 = make_micro(c, 4, true), m2 = make_micro(c, 5, true);
        const CentralStats s = central_diff(c, {m1, m2}, false, 96);
        std::cout << "  subset gqa checked=" << s.checked << " violations=" << s.violations
                  << " max_abs=" << s.max_abs << " worst_ratio=" << s.worst_ratio << " seconds=" << s.elapsed << std::endl;
        expect(s.violations == 0, "gqa multi-microbatch central differences within 2e-6/2e-4");
    }
    {
        const Config c = tiny_cfg();
        MicroStore m = make_micro(c, 6, true);
        const CentralStats s = central_diff(c, {m}, false, 48);
        std::cout << "  subset tiny checked=" << s.checked << " violations=" << s.violations
                  << " max_abs=" << s.max_abs << " worst_ratio=" << s.worst_ratio << " seconds=" << s.elapsed << std::endl;
        expect(s.violations == 0, "tiny central differences within 2e-6/2e-4");
    }
}

void test_update_semantics() {
    std::cout << "[update semantics]" << std::endl;
    const Config cfg = gqa_cfg(0.5f);
    const int n = cfg.tokens();
    MicroStore m1 = make_micro(cfg, 1, true), m2 = make_micro(cfg, 2, true);
    m1.coef = {0.12f, -0.07f, 0.f, 0.05f, -0.11f, 0.09f, 0.f, -0.04f, 0.06f, 0.1f};
    m2.coef = {-0.03f, 0.08f, 0.02f, 0.f, 0.07f, 0.f, 0.11f, -0.09f, 0.04f, -0.06f};
    CpuDecoder check(cfg);
    const auto e1 = RefModel(cfg, check.parameters()).nlls(m1.in.data(), m1.lab.data());
    const std::vector<double> p0 = check.parameters();
    double direct = 0;
    for (int i = 0; i < n; ++i) direct += static_cast<double>(m1.coef[i]) * e1[i];
    expect(std::fabs(check.weightedLoss(p0, {m1.get()}) - direct) <= 1e-10 + 1e-9 * std::fabs(direct),
           "weightedLoss sign/coefficient linearity");

    CpuDecoder a(cfg), b(cfg), cc(cfg);
    const Result ra = a.update({m1.get()}, 1, 1e-4f);
    const Result rb = b.update({m2.get()}, 1, 1e-4f);
    const Result rc = cc.update({m1.get(), m2.get()}, 1, 1e-4f);
    const std::vector<double> ga = grad_values(a), gb = grad_values(b), gc = grad_values(cc);
    double max_sum = 0, scale_max = 0;
    for (size_t i = 0; i < gc.size(); ++i) {
        max_sum = std::max(max_sum, std::fabs(gc[i] - (ga[i] + gb[i])));
        scale_max = std::max(scale_max, std::fabs(gc[i]));
    }
    expect(max_sum <= 1e-12 * std::max(1.0, scale_max), "multi-microbatch gradients add exactly up to rounding");
    expect(std::fabs(rc.loss - (ra.loss + rb.loss)) <= 1e-5 + 1e-4 * std::fabs(ra.loss + rb.loss),
           "multi-microbatch weighted loss adds");
    expect(ra.forwards == 4 && ra.backwards == 2, "single microbatch attention counts");
    expect(rc.forwards == 8 && rc.backwards == 4, "two microbatch attention counts");
    std::cout << "  multi-microbatch max_sum=" << max_sum << " loss=" << rc.loss << std::endl;

    MicroStore m1n = m1;
    for (float& v : m1n.coef) v = -v;
    CpuDecoder dn(cfg);
    dn.update({m1n.get()}, 1, 1e-4f);
    const std::vector<double> gn = grad_values(dn);
    double max_neg = 0;
    for (size_t i = 0; i < ga.size(); ++i) max_neg = std::max(max_neg, std::fabs(gn[i] + ga[i]));
    expect(max_neg == 0.0, "sign-flipped coefficients negate signed gradients exactly");

    MicroStore mz = m1; mz.coef[3] = 0.f;
    MicroStore malt = mz; malt.lab[3] = static_cast<uint16_t>((malt.lab[3] + 1) % cfg.vocab);
    CpuDecoder z1(cfg), z2(cfg);
    const Result rz1 = z1.update({mz.get()}, 1, 1e-4f);
    const Result rz2 = z2.update({malt.get()}, 1, 1e-4f);
    expect(grad_values(z1) == grad_values(z2), "zero coefficient row contributes no gradient");
    expect(rz1.loss == rz2.loss, "zero coefficient row contributes no loss");
    expect(grad_values(z1) != gc, "zero coefficient changes objective");

    MicroStore allzero = m1;
    for (float& v : allzero.coef) v = 0.f;
    CpuDecoder dz(cfg);
    const Saved wz0 = capture(dz.weights());
    // Force lr*decay above one BF16 ulp; smaller changes can live only in residuals.
    const Result rzero = dz.update({allzero.get()}, 1, 1.f);
    const std::vector<double> gz = grad_values(dz);
    bool allzero_grad = true;
    for (double v : gz) if (v != 0.0) { allzero_grad = false; break; }
    expect(allzero_grad, "all-zero coefficients produce zero gradient");
    expect(rzero.norm == 0.f && rzero.scale == 1.f, "zero gradient norm stays unclipped");
    const std::vector<ParamSpec> sp = specs(cfg);
    const Saved wz1 = capture(dz.weights());
    bool vectors_unchanged = true, matrices_changed = false;
    for (size_t i = 0; i < sp.size(); ++i) {
        const bool eq = wz0[i].second == wz1[i].second;
        if (!sp[i].matrix && !eq) vectors_unchanged = false;
        if (sp[i].matrix && !eq) matrices_changed = true;
    }
    expect(vectors_unchanged, "zero gradient leaves vector weights unchanged");
    expect(matrices_changed, "zero gradient still applies matrix weight decay");

    const Config clip_small = gqa_cfg(1e-4f), clip_large = gqa_cfg(1e9f);
    CpuDecoder ds(clip_small), dl(clip_large);
    const Saved s0 = capture(ds.state());
    const Result rs = ds.update({m1.get(), m2.get()}, 1, 1e-4f);
    const Result rl = dl.update({m1.get(), m2.get()}, 1, 1e-4f);
    const std::vector<double> gs = grad_values(ds);
    double sq = 0;
    for (double v : gs) sq += v * v;
    const double norm = std::sqrt(sq);
    expect(std::fabs(rs.norm - static_cast<float>(norm)) <= 1e-6 * std::max(1.0, std::fabs(norm)), "Result.norm matches L2 norm");
    const double expected_scale = norm > clip_small.clip ? static_cast<double>(clip_small.clip) / norm : 1.0;
    expect(std::fabs(rs.scale - static_cast<float>(expected_scale)) <= 1e-6 * expected_scale, "clip scale = clip/norm");
    expect(rs.scale < 1.f && rs.scale > 0.f, "small clip engages");
    expect(rl.scale == 1.f, "large clip leaves scale at 1");
    expect(std::fabs(rs.loss - rl.loss) <= 1e-6 + 1e-6 * std::fabs(rl.loss), "loss independent of clipping");
    std::cout << "  norm=" << norm << " small_clip_scale=" << rs.scale << " large_clip_scale=" << rl.scale << std::endl;

    // Independent PEM16 derivation on every parameter in matrix-then-vector seed order.
    const Saved s1 = capture(ds.state());
    std::vector<uint16_t> W, Pem;
    std::vector<int8_t> Res;
    for (size_t i = 0; i < sp.size(); ++i) {
        const std::vector<uint16_t> wi = read_u16(Span{s0[i].first, const_cast<uint8_t*>(s0[i].second.data()), s0[i].second.size()});
        const std::vector<uint16_t> pi = read_u16(Span{s0[sp.size() + 2 * i].first, const_cast<uint8_t*>(s0[sp.size() + 2 * i].second.data()), s0[sp.size() + 2 * i].second.size()});
        const std::vector<int8_t> ri = read_i8(Span{s0[sp.size() + 2 * i + 1].first, const_cast<uint8_t*>(s0[sp.size() + 2 * i + 1].second.data()), s0[sp.size() + 2 * i + 1].second.size()});
        W.insert(W.end(), wi.begin(), wi.end());
        Pem.insert(Pem.end(), pi.begin(), pi.end());
        Res.insert(Res.end(), ri.begin(), ri.end());
    }
    std::vector<size_t> offsets(sp.size());
    size_t off = 0;
    for (size_t i = 0; i < sp.size(); ++i) { offsets[i] = off; off += sp[i].count; }
    size_t group = 0;
    for (bool matrix : {true, false}) {
        for (size_t i = 0; i < sp.size(); ++i) {
            if (sp[i].matrix != matrix) continue;
            auto rule = clip_small;
            if (!matrix) rule.decay = 0.f;
            RefPem::step(W, Pem, Res, gs, offsets[i], sp[i].count, 1e-4f, rule, rs.scale, clip_small.seed + group, 1);
            ++group;
        }
    }
    bool pem_exact = true;
    for (size_t i = 0; i < sp.size() && pem_exact; ++i) {
        const std::vector<uint16_t> wi = read_u16(Span{s1[i].first, const_cast<uint8_t*>(s1[i].second.data()), s1[i].second.size()});
        const std::vector<uint16_t> pi = read_u16(Span{s1[sp.size() + 2 * i].first, const_cast<uint8_t*>(s1[sp.size() + 2 * i].second.data()), s1[sp.size() + 2 * i].second.size()});
        const std::vector<int8_t> ri = read_i8(Span{s1[sp.size() + 2 * i + 1].first, const_cast<uint8_t*>(s1[sp.size() + 2 * i + 1].second.data()), s1[sp.size() + 2 * i + 1].second.size()});
        for (size_t k = 0; k < sp[i].count; ++k) {
            if (W[offsets[i] + k] != wi[k]) { pem_exact = false; break; }
            const uint16_t* pp = reinterpret_cast<const uint16_t*>(s1[sp.size() + 2 * i].second.data());
            if (Pem[offsets[i] + k] != pp[k]) { pem_exact = false; break; }
            if (Res[offsets[i] + k] != ri[k]) { pem_exact = false; break; }
        }
    }
    expect(pem_exact, "PEM16 weights/state/residual match independent derivation");
    std::cout << "  pem_exact=" << pem_exact << std::endl;
}

void test_restore_and_determinism() {
    std::cout << "[state restore/determinism]" << std::endl;
    const Config cfg = gqa_cfg(0.5f);
    const int n = cfg.tokens();
    MicroStore ms[4];
    for (int i = 0; i < 4; ++i) {
        ms[i] = make_micro(cfg, static_cast<unsigned>(10 + i), true);
        for (int k = 0; k < n; ++k) ms[i].coef[k] = static_cast<float>((k == i ? 0.0 : ((k + 2 * i) % 5 - 2) * 0.021));
    }
    const float lrs[4] = {1e-4f, 8e-5f, 6e-5f, 5e-5f};
    CpuDecoder a(cfg);
    Result ra[4];
    for (int s = 1; s <= 4; ++s) ra[s - 1] = a.update({ms[s - 1].get()}, static_cast<uint64_t>(s), lrs[s - 1]);
    CpuDecoder b(cfg);
    for (int s = 1; s <= 2; ++s) b.update({ms[s - 1].get()}, static_cast<uint64_t>(s), lrs[s - 1]);
    const Saved mid = capture(b.state());
    CpuDecoder c(cfg);
    expect(restore(c.state(), mid), "restore state spans by name");
    expect(same_as(c.state(), mid), "restored state reads back identically");
    Result rc[2];
    for (int s = 3; s <= 4; ++s) rc[s - 3] = c.update({ms[s - 1].get()}, static_cast<uint64_t>(s), lrs[s - 1]);
    const Saved fa = capture(a.state()), fc = capture(c.state());
    expect(saved_equal(fa, fc), "4 continuous steps equal 2 + restore + 2 state bytes");
    expect(saved_equal(capture(a.gradients()), capture(c.gradients())), "4 continuous steps equal 2 + restore + 2 gradient bytes");
    for (int k = 0; k < 2; ++k) {
        expect(ra[k + 2].loss == rc[k].loss && ra[k + 2].norm == rc[k].norm && ra[k + 2].scale == rc[k].scale,
               "restored step metrics equal continuous metrics #" + std::to_string(k + 2));
        expect(ra[k + 2].forwards == rc[k].forwards && ra[k + 2].backwards == rc[k].backwards, "restored step counts");
    }
    CpuDecoder e(cfg);
    for (int s = 1; s <= 4; ++s) {
        const Result re = e.update({ms[s - 1].get()}, static_cast<uint64_t>(s), lrs[s - 1]);
        expect(re.loss == ra[s - 1].loss && re.norm == ra[s - 1].norm && re.scale == ra[s - 1].scale,
               "repeat run metrics identical #" + std::to_string(s));
    }
    expect(saved_equal(capture(e.state()), fa), "repeat run state bytes identical");

    // Pure weights export and resetOptimizer.
    CpuDecoder f(cfg);
    const Saved wsave = capture(a.weights());
    expect(restore(f.weights(), wsave), "restore pure weights");
    f.resetOptimizer();
    expect(f.parameters() == a.parameters(), "restored pure weights decode identically");
    const Evaluation ea = a.score(ms[0].get()), ef = f.score(ms[0].get());
    expect(ea.nll == ef.nll, "restored pure weights produce identical scores");
    const std::vector<Span> fs = f.state();
    const std::vector<Span> fw = f.weights();
    expect(fs.size() == fw.size() * 3 && fs[0].data == fw[0].data && fs[fs.size() - 1].name == specs(cfg).back().name + ".residual",
           "state() aliases weights and appends optimizer blocks");
    std::cout << "  continuous/restored final state equal=" << saved_equal(fa, fc)
              << " deterministic=" << saved_equal(capture(e.state()), fa) << std::endl;
}

void test_structure() {
    std::cout << "[causal mask, GQA, positions]" << std::endl;
    const Config cfg = gqa_cfg(0.5f);
    const int seq = cfg.seq;
    CpuDecoder d(cfg);
    MicroStore base = make_micro(cfg, 7, true);
    for (int i = 0; i < base.coef.size(); ++i) base.coef[i] = 0.1f;
    const Evaluation e0 = d.score(base.get());
    expect(e0.nll.size() == static_cast<size_t>(2 * seq), "score size batch*seq");

    MicroStore dup = base;
    for (int t = 0; t < seq; ++t) { dup.in[seq + t] = dup.in[t]; dup.lab[seq + t] = dup.lab[t]; }
    const Evaluation ed = d.score(dup.get());
    bool rows_equal = true;
    for (int t = 0; t < seq; ++t) if (ed.nll[t] != ed.nll[seq + t]) rows_equal = false;
    expect(rows_equal, "identical batch rows produce identical per-position NLL");

    MicroStore fut = base;
    fut.in[2] = static_cast<uint16_t>((base.in[2] + 3) % cfg.vocab);
    const Evaluation ef = d.score(fut.get());
    expect(ef.nll[0] == e0.nll[0] && ef.nll[1] == e0.nll[1], "changing future token leaves earlier NLL bitwise equal");
    bool row1_same = true;
    for (int t = 0; t < seq; ++t) if (ef.nll[seq + t] != e0.nll[seq + t]) row1_same = false;
    expect(row1_same, "changing one row leaves the other row unchanged");
    expect(ef.nll[2] != e0.nll[2], "changing current token changes its own NLL");

    MicroStore lb = base;
    lb.lab[2] = static_cast<uint16_t>((base.lab[2] + 1) % cfg.vocab);
    const Evaluation el = d.score(lb.get());
    bool labels_isolated = true;
    for (int i = 0; i < 2 * seq; ++i) if (i != 2 && el.nll[i] != e0.nll[i]) labels_isolated = false;
    expect(labels_isolated && el.nll[2] != e0.nll[2], "label change affects only its own NLL");

    Config c1 = cfg;
    c1.batch = 1; c1.seq = 1; c1.chunk = 1;
    CpuDecoder d1(c1);
    expect(saved_equal(capture(d1.weights()), capture(d.weights())), "weights independent of batch/seq");
    MicroStore first; first.in = {base.in[0]}; first.lab = {base.lab[0]}; first.coef = {0.1f};
    const Evaluation one = d1.score(first.get());
    expect(one.nll.size() == 1 && one.nll[0] == e0.nll[0], "position 0 RoPE identity / seq independence");
    std::cout << "  rows_equal=" << rows_equal << " causal_prefix=" << (ef.nll[0] == e0.nll[0])
              << " seq1_first_token_equal=" << (one.nll[0] == e0.nll[0]) << std::endl;
}

void test_errors() {
    std::cout << "[rejection and exception safety]" << std::endl;
    { Config bad = small_cfg(); bad.vocab = 12; expect_invalid([&] { CpuDecoder x(bad); }, "vocab multiple of 8"); }
    { Config bad = small_cfg(); bad.width = 63; expect_invalid([&] { CpuDecoder x(bad); }, "head dim 64"); }
    { Config bad = small_cfg(); bad.heads = 2; bad.kv_heads = 1; bad.width = 128; bad.ffn = 8;
      Config b2 = bad; b2.kv_heads = 3; expect_invalid([&] { CpuDecoder x(b2); }, "GQA divisibility"); }
    { Config bad = small_cfg(); bad.ffn = 7; expect_invalid([&] { CpuDecoder x(bad); }, "ffn multiple of 8"); }
    { Config bad = small_cfg(); bad.steps = 0; expect_invalid([&] { CpuDecoder x(bad); }, "positive steps"); }
    { Config bad = small_cfg(); bad.keep = 2; expect_invalid([&] { CpuDecoder x(bad); }, "keep within layers"); }
    { Config bad = small_cfg(); bad.beta = 1.f; expect_invalid([&] { CpuDecoder x(bad); }, "beta < 1"); }

    const Config cfg = small_cfg();
    CpuDecoder d(cfg);
    const Saved state0 = capture(d.state()), w0 = capture(d.weights()), g0 = capture(d.gradients());
    MicroStore m = make_micro(cfg, 9, true);
    Micro bad = m.get();
    bad.input = nullptr; expect_invalid([&] { d.score(bad); }, "score null input");
    bad = m.get(); bad.labels = nullptr; expect_invalid([&] { d.score(bad); }, "score null labels");
    bad = m.get(); bad.coefficient = nullptr; expect_invalid([&] { d.update({bad}, 1, 1e-4f); }, "update null coefficient");
    MicroStore oob = m; oob.in[1] = cfg.vocab; expect_invalid([&] { d.score(oob.get()); }, "score token out of range");
    oob = m; oob.lab[1] = cfg.vocab; expect_invalid([&] { d.score(oob.get()); }, "score label out of range");
    oob = m; oob.lab[1] = cfg.vocab; expect_invalid([&] { d.update({oob.get()}, 1, 1e-4f); }, "update label out of range");
    MicroStore nf = m; nf.coef[0] = std::numeric_limits<float>::quiet_NaN();
    expect_invalid([&] { d.update({nf.get()}, 1, 1e-4f); }, "NaN coefficient");
    nf = m; nf.coef[1] = std::numeric_limits<float>::infinity();
    expect_invalid([&] { d.update({nf.get()}, 1, 1e-4f); }, "infinite coefficient");
    expect_invalid([&] { d.update({m.get()}, 0, 1e-4f); }, "step zero");
    expect_invalid([&] { d.update({m.get()}, cfg.steps + 1, 1e-4f); }, "step beyond steps");
    expect_invalid([&] { d.update({m.get()}, 1, -1.f); }, "negative learning rate");
    expect_invalid([&] { d.update({m.get()}, 1, std::numeric_limits<float>::infinity()); }, "infinite learning rate");
    expect_invalid([&] { d.update({}, 1, 1e-4f); }, "empty microbatch list");
    const std::vector<double> p = d.parameters();
    expect_invalid([&] { d.weightedLoss(std::vector<double>(p.size() - 1, 0.0), {m.get()}); }, "short parameter vector");
    std::vector<double> pn = p; pn[0] = std::numeric_limits<double>::quiet_NaN();
    expect_invalid([&] { d.weightedLoss(pn, {m.get()}); }, "NaN parameter");
    MicroStore huge = m;
    for (float& v : huge.coef) v = 3e38f;
    expect_any([&] { d.update({huge.get()}, 1, 1e-4f); }, "overflowing objective rejected");
    expect(same_as(d.state(), state0), "state bytes unchanged after rejected calls");
    expect(same_as(d.weights(), w0), "weight bytes unchanged after rejected calls");
    expect(same_as(d.gradients(), g0), "gradient bytes unchanged after rejected calls");
    d.score(m.get());
    expect(same_as(d.state(), state0) && same_as(d.gradients(), g0), "score does not mutate state or gradients");
    const Result ok = d.update({m.get()}, 1, 1e-4f);
    expect(std::isfinite(ok.loss) && std::isfinite(ok.norm) && std::isfinite(ok.scale) && ok.scale > 0.f && ok.scale <= 1.f,
           "valid update succeeds after rejections");
    expect(!same_as(d.state(), state0), "valid update changes state");

    const Config badrho = gqa_cfg(1.f);
    Config br = badrho; br.batch = 1; br.seq = 2; br.width = 64; br.heads = 1; br.kv_heads = 1; br.ffn = 8;
    br.layers = 1; br.vocab = 8; br.chunk = 1; br.keep = 0; br.steps = 4; br.rho = br.beta;
    CpuDecoder dr(br);
    const Saved dr0 = capture(dr.state());
    MicroStore mr = make_micro(br, 2, true);
    expect_any([&] { dr.update({mr.get()}, 1, 1e-4f); }, "PEM rho > beta enforced");
    expect(same_as(dr.state(), dr0), "state unchanged when rho <= beta");
    std::cout << "  rejection checks done" << std::endl;
}

} // namespace

int main() {
    try {
        test_layout_and_init();
        test_forward_reference();
        test_central_differences();
        test_update_semantics();
        test_restore_and_determinism();
        test_structure();
        test_errors();
    } catch (const std::exception& e) {
        std::cout << "UNCAUGHT: " << e.what() << std::endl;
        return 2;
    }
    std::cout << (g_fail ? "FAILED " : "PASSED ") << (g_checks - g_fail) << "/" << g_checks << " checks" << std::endl;
    return g_fail ? 1 : 0;
}
