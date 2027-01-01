// PT12 host backbone check for logits distillation.
//
// The CPU decoder is constructed with the existing soft-target plan
// CpuDecoder(c, Enabled{0, nullptr, true}) and a custom Teacher::read that
// returns fixed, non-uniform float logits. The objective is the mixed
// hard-CE + soft-KL loss at temperature 1.75f and lambda 0.6f with
// non-uniform per-token coefficients. probe().grad is compared with central
// differences of weightedLoss() using the host tolerance below
// abs(actual-ref) <= 2e-6 + 2e-4*abs(ref) at step h=1e-5.
//
// Only public CpuDecoder / Teacher interfaces from pt_cpu.hpp and
// pt_bridge.hpp are used. The file has a single main().
#include "pt_cpu.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace argo;
using namespace argo::pt;

namespace {

int g_fail = 0;
int g_checks = 0;

void expect(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::cout << "FAIL: " << what << std::endl;
    }
}

// Minimal legal single-layer shape: vocab 8, width 64, one head, ffn 8,
// one batch lane with three positions (1*3 tokens).
constexpr int kTokens = 3;
constexpr int kVocab = 8;
constexpr float kTemperature = 1.75f;
constexpr float kLambda = 0.6f;
constexpr size_t kTinyParameters = 18752;

// Fixed, non-uniform teacher logits, row-major [position, vocab].
constexpr float kTeacherLogits[kTokens * kVocab] = {
    0.75f, -1.25f,  0.40f, -0.15f,  1.80f, -0.60f,  0.05f, -0.95f,
   -0.35f,  0.55f, -1.70f,  0.90f,  0.10f, -0.80f,  1.35f,  0.25f,
    1.10f,  0.15f, -0.45f, -1.60f,  0.65f,  0.05f, -0.25f,  0.95f,
};

struct FixedTeacher final : Teacher {
    void read(int first, int rows, int vocab, float* dst) const override {
        if (vocab != kVocab || rows <= 0 || first < 0 || first + rows > kTokens || dst == nullptr)
            throw std::invalid_argument("FixedTeacher: invalid read window");
        std::memcpy(dst, kTeacherLogits + static_cast<size_t>(first) * kVocab,
                    sizeof(float) * static_cast<size_t>(rows) * kVocab);
    }
};

Config kd_tiny_config() {
    Config c;
    c.vocab = kVocab;
    c.layers = 1;
    c.width = 64;
    c.heads = 1;
    c.kv_heads = 1;
    c.ffn = 8;
    c.batch = 1;
    c.seq = kTokens;
    c.chunk = 2;
    c.keep = 0;
    c.accum = 1;
    c.full = false;
    c.eps = 1e-6f;
    c.theta = 10000.f;
    c.lr = 1e-4f;
    c.decay = .01f;
    c.beta = .5f;
    c.rho = .98f;
    c.opt_eps = 1e-9f;
    c.clip = 1.f;
    c.seed = 11;
    c.steps = 16;
    c.warmup = 0;
    c.budget = 0;
    return c;
}

const char* const kBlockNames[] = {
    "embedding",
    "layer.0.attn_norm",
    "layer.0.qkv",
    "layer.0.q_norm",
    "layer.0.k_norm",
    "layer.0.out",
    "layer.0.ffn_norm",
    "layer.0.gate_up",
    "layer.0.down",
    "norm",
};
constexpr size_t kBlockCount = sizeof(kBlockNames) / sizeof(kBlockNames[0]);

struct SpanSnapshot {
    std::vector<std::string> names;
    std::vector<std::vector<uint8_t>> bytes;
};

SpanSnapshot snapshot(const std::vector<Span>& spans) {
    SpanSnapshot out;
    for (const Span& s : spans) {
        const uint8_t* p = static_cast<const uint8_t*>(s.data);
        out.names.push_back(s.name);
        out.bytes.emplace_back(p, p + s.bytes);
    }
    return out;
}

bool same_snapshot(const SpanSnapshot& a, const SpanSnapshot& b) {
    return a.names == b.names && a.bytes == b.bytes;
}

// Deterministic splitmix64 sampling, always including both block endpoints.
// Small blocks are checked in full; large blocks get a fixed per-block sample.
std::vector<size_t> sample_indices(size_t count, size_t samples, uint64_t seed) {
    std::vector<size_t> out;
    if (count <= samples) {
        out.reserve(count);
        for (size_t i = 0; i < count; ++i) out.push_back(i);
        return out;
    }
    out.reserve(samples);
    const auto push = [&](size_t idx) {
        if (std::find(out.begin(), out.end(), idx) == out.end()) out.push_back(idx);
    };
    push(0);
    push(count - 1);
    uint64_t state = seed;
    while (out.size() < samples) {
        state += 0x9e3779b97f4a7c15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= z >> 31;
        push(static_cast<size_t>(z % count));
    }
    return out;
}

struct BlockStat {
    std::string name;
    size_t offset = 0;
    size_t count = 0;
    size_t checked = 0;
    bool full = false;
    double max_abs = 0;
    size_t max_abs_local = 0;
    double max_rel = 0;
    size_t max_rel_local = 0;
    double max_ratio = 0;
    size_t max_ratio_local = 0;
    size_t violations = 0;
};

void test_kd_backbone() {
    std::cout << "[PT12 kd backbone: probe.grad vs weightedLoss central differences]" << std::endl;
    std::cout << std::setprecision(17);
    const Config c = kd_tiny_config();
    CpuDecoder model(c, Enabled{0, nullptr, true});

    FixedTeacher teacher;
    teacher.temperature = kTemperature;
    teacher.lambda = kLambda;

    // Non-uniform, signed coefficients (no implicit 1/n reduction).
    const std::vector<uint16_t> input{1, 5, 2};
    const std::vector<uint16_t> labels{3, 0, 7};
    const std::vector<float> coefficients{0.31f, -0.47f, 0.22f};
    Micro micro{input.data(), labels.data(), coefficients.data(), nullptr, &teacher, nullptr};
    const std::vector<Micro> views{micro};

    const std::vector<double> p = model.parameters();
    expect(p.size() == kTinyParameters, "tiny single-layer parameter count is 18752");
    expect(c.layers == 1 && c.tokens() == kTokens && c.vocab == kVocab, "minimal legal single-layer shape");
    expect(teacher.temperature == kTemperature && teacher.lambda == kLambda, "teacher uses T=1.75 and lambda=0.6");
    expect(coefficients[0] != coefficients[1] && coefficients[1] != coefficients[2], "coefficients are non-uniform");

    const std::vector<Span> gspans = model.gradients();
    const std::vector<Span> wspans = model.weights();
    expect(gspans.size() == kBlockCount, "ten gradient blocks");
    expect(wspans.size() == kBlockCount, "ten weight blocks");
    for (size_t i = 0; i < kBlockCount; ++i) {
        if (i < gspans.size())
            expect(gspans[i].name == std::string(kBlockNames[i]) + ".grad",
                   "gradient block name " + std::string(kBlockNames[i]));
        if (i < wspans.size())
            expect(wspans[i].name == kBlockNames[i], "weight block name " + std::string(kBlockNames[i]));
    }
    size_t gradient_total = 0;
    for (const Span& s : gspans) {
        expect(s.bytes % sizeof(double) == 0, "gradient block is a whole number of doubles: " + s.name);
        gradient_total += s.bytes / sizeof(double);
    }
    expect(gradient_total == p.size(), "gradient spans cover the full parameter vector in order");

    const SpanSnapshot state0 = snapshot(model.state());
    const SpanSnapshot grads0 = snapshot(model.gradients());

    // First probe and weightedLoss, both pure measurements on the same decoder.
    const CpuDecoder::Probe first = model.probe(p, micro);
    expect(first.grad.size() == p.size(), "probe gradient length matches parameters");
    expect(first.nll.size() == static_cast<size_t>(kTokens), "probe nll length is token count");
    expect(first.dx.size() == static_cast<size_t>(c.tokens() * c.width), "probe dx length is tokens*width");
    expect(std::isfinite(first.loss), "probe loss is finite");
    bool grad_finite = true, nll_finite = true, dx_finite = true, grad_nonzero = false;
    for (double v : first.grad) {
        if (!std::isfinite(v)) grad_finite = false;
        if (v != 0.0) grad_nonzero = true;
    }
    for (double v : first.nll) if (!std::isfinite(v)) nll_finite = false;
    for (double v : first.dx) if (!std::isfinite(v)) dx_finite = false;
    expect(grad_finite, "probe gradient is finite");
    expect(nll_finite, "probe nll is finite");
    expect(dx_finite, "probe dx is finite");
    expect(grad_nonzero, "probe gradient is nonzero");

    const double wl0 = model.weightedLoss(p, views);
    expect(std::isfinite(wl0), "weightedLoss is finite");
    expect(std::fabs(first.loss - wl0) <= 1e-10 + 1e-9 * std::fabs(wl0),
           "probe.loss equals weightedLoss within CPU double 1e-10/1e-9");
    double direct = 0;
    for (int t = 0; t < kTokens; ++t)
        direct += static_cast<double>(coefficients[static_cast<size_t>(t)]) * first.nll[static_cast<size_t>(t)];
    expect(std::fabs(direct - wl0) <= 1e-10 + 1e-9 * std::fabs(direct),
           "weightedLoss equals sum(coefficient * probe.nll) within 1e-10/1e-9");

    // Repeated measurements must be identical and must not mutate model state,
    // internal gradients, or the parameter vector.
    const CpuDecoder::Probe second = model.probe(p, micro);
    const double wl1 = model.weightedLoss(p, views);
    const CpuDecoder::Probe third = model.probe(p, micro);
    expect(first.grad == second.grad && second.grad == third.grad, "repeated probe gradients are identical");
    expect(first.nll == second.nll && second.nll == third.nll, "repeated probe nll are identical");
    expect(first.dx == second.dx && second.dx == third.dx, "repeated probe dx are identical");
    expect(first.loss == second.loss && second.loss == third.loss, "repeated probe loss is identical");
    expect(wl0 == wl1, "repeated weightedLoss is identical");
    expect(same_snapshot(snapshot(model.state()), state0), "probe and weightedLoss leave state bytes unchanged");
    expect(same_snapshot(snapshot(model.gradients()), grads0), "probe and weightedLoss leave internal gradients unchanged");
    std::cout << "  pure_measurement: probe_repeat=identical weightedLoss_repeat=identical state_unchanged=1 gradients_unchanged=1" << std::endl;

    // Central differences: host check, h=1e-5.
    const double h = 1e-5;
    const double atol = 2e-6;
    const double rtol = 2e-4;
    constexpr size_t kFullBlockLimit = 512;
    constexpr size_t kLargeBlockSamples = 32;

    std::vector<BlockStat> stats;
    stats.reserve(gspans.size());
    std::vector<double> q = p;
    size_t offset = 0;
    size_t total_checked = 0, total_violations = 0, nonfinite = 0;
    double max_abs = 0, max_rel = 0, max_ratio = 0;
    size_t max_abs_index = 0, max_rel_index = 0, max_ratio_index = 0;
    std::string max_abs_block = "none", max_rel_block = "none", max_ratio_block = "none";

    for (size_t b = 0; b < gspans.size(); ++b) {
        BlockStat st;
        st.name = gspans[b].name;
        st.offset = offset;
        st.count = gspans[b].bytes / sizeof(double);
        st.full = st.count <= kFullBlockLimit;
        const size_t want = st.full ? st.count : kLargeBlockSamples;
        const uint64_t seed = 0x243f6a8885a308d3ULL + 0x9e3779b97f4a7c15ULL * static_cast<uint64_t>(b + 1);
        const std::vector<size_t> coords = sample_indices(st.count, want, seed);
        for (const size_t local : coords) {
            const size_t idx = offset + local;
            q[idx] = p[idx] + h;
            const double fp = model.weightedLoss(q, views);
            q[idx] = p[idx] - h;
            const double fm = model.weightedLoss(q, views);
            q[idx] = p[idx];
            const double fd = (fp - fm) / (2.0 * h);
            const double an = first.grad[idx];
            const bool finite = std::isfinite(fp) && std::isfinite(fm) &&
                                std::isfinite(fd) && std::isfinite(an);
            ++st.checked;
            ++total_checked;
            if (!finite) {
                ++nonfinite;
                ++st.violations;
                ++total_violations;
                expect(false, "nonfinite central-difference value at " + st.name + " local=" + std::to_string(local));
                continue;
            }
            const double abs_err = std::fabs(an - fd);
            const double denom = atol + rtol * std::fabs(fd);
            const double ratio = abs_err / denom;
            const double rel = abs_err / (std::fabs(fd) + 1e-300);
            if (abs_err > st.max_abs) { st.max_abs = abs_err; st.max_abs_local = local; }
            if (rel > st.max_rel) { st.max_rel = rel; st.max_rel_local = local; }
            if (ratio > st.max_ratio) { st.max_ratio = ratio; st.max_ratio_local = local; }
            if (abs_err > max_abs) { max_abs = abs_err; max_abs_index = idx; max_abs_block = st.name; }
            if (rel > max_rel) { max_rel = rel; max_rel_index = idx; max_rel_block = st.name; }
            if (ratio > max_ratio) { max_ratio = ratio; max_ratio_index = idx; max_ratio_block = st.name; }
            if (!(abs_err <= denom)) {
                ++st.violations;
                ++total_violations;
                expect(false, "central-difference violation at " + st.name + " local=" + std::to_string(local));
            }
        }
        expect(st.checked > 0, "block has checked coordinates: " + st.name);
        stats.push_back(st);
        offset += st.count;
    }
    expect(offset == p.size(), "block offsets cover the parameter vector");
    expect(total_checked == 1440, "checked coordinate count is 1440 (small blocks full, large blocks sampled)");
    expect(nonfinite == 0, "all central-difference values are finite");
    expect(total_violations == 0, "probe.grad matches weightedLoss central differences within 2e-6/2e-4 (h=1e-5)");

    // Measurements after the central-difference sweep must still match the first
    // probe and must not have disturbed any model bytes.
    const CpuDecoder::Probe after = model.probe(p, micro);
    const double wl_after = model.weightedLoss(p, views);
    expect(after.grad == first.grad && after.nll == first.nll && after.dx == first.dx && after.loss == first.loss,
           "probe after central differences is identical to first probe");
    expect(wl_after == wl0, "weightedLoss after central differences is identical to first call");
    expect(same_snapshot(snapshot(model.state()), state0), "central differences leave state bytes unchanged");
    expect(same_snapshot(snapshot(model.gradients()), grads0), "central differences leave internal gradients unchanged");
    expect(model.parameters() == p, "parameter vector unchanged after all measurements");

    std::cout << "  threshold: h=" << h << " atol=" << atol << " rtol=" << rtol
              << " full_block_limit=" << kFullBlockLimit << " large_block_samples=" << kLargeBlockSamples << std::endl;
    for (const BlockStat& st : stats) {
        std::cout << "  block " << st.name << " checked=" << st.checked << "/" << st.count
                  << " full=" << (st.full ? 1 : 0)
                  << " max_abs=" << st.max_abs << " local=" << st.max_abs_local
                  << " global=" << (st.offset + st.max_abs_local)
                  << " max_rel=" << st.max_rel << " max_ratio=" << st.max_ratio
                  << " violations=" << st.violations << std::endl;
    }
    std::cout << "  central_diff: checked=" << total_checked << "/" << p.size()
              << " blocks=" << stats.size() << " violations=" << total_violations
              << " nonfinite=" << nonfinite << " finite=" << (nonfinite == 0 ? 1 : 0) << std::endl;
    std::cout << "  max_abs=" << max_abs << " index=" << max_abs_index << " block=" << max_abs_block
              << " max_rel=" << max_rel << " rel_index=" << max_rel_index << " rel_block=" << max_rel_block
              << " worst_ratio=" << max_ratio << " ratio_index=" << max_ratio_index
              << " ratio_block=" << max_ratio_block << std::endl;
}

} // namespace

int main() {
    try {
        test_kd_backbone();
    } catch (const std::exception& e) {
        std::cout << "UNCAUGHT: " << e.what() << std::endl;
        return 2;
    }
    std::cout << (g_fail ? "FAILED " : "PASSED ") << (g_checks - g_fail) << "/" << g_checks << " checks" << std::endl;
    return g_fail ? 1 : 0;
}
