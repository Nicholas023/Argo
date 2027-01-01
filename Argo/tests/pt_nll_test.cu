// CUDA test for argo::rotary::weighted_nll (code only; do not run without a GPU grant).
//
// Offline build from the repository root (compilation needs no GPU):
//   nvcc -std=c++17 -O2 -arch=sm_86 -I Vela/include Argo/tests/pt_nll_test.cu Argo/src/rotary.cu -o build/pt_nll_test
// Run only under an explicit GPU authorisation: build/pt_nll_test
//
// Reference: independent host double arithmetic over the same BF16 logits.
// Tolerances: loss atol=3e-5 rtol=2e-5; BF16 gradient
// atol=2e-6 rtol=6e-3. Worst errors and positions are printed at the end.
// No build file is edited here; the main session wires this into the build.

#include "../src/rotary.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using B = argo::rotary::B;

constexpr double kLossAtol = 3e-5;
constexpr double kLossRtol = 2e-5;
constexpr double kGradAtol = 2e-6;
constexpr double kGradRtol = 6e-3;

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

std::string fmt(double x) {
    std::ostringstream out;
    out << std::setprecision(10) << x;
    return out.str();
}

void cuda_ok(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        fail(std::string(what) + ": " + cudaGetErrorString(status));
}

float to_f(B x) { return __bfloat162float(x); }
B to_bf(float x) { return __float2bfloat16_rn(x); }

template<class T>
struct DeviceBuffer {
    T* ptr = nullptr;
    std::size_t count = 0;
    DeviceBuffer() = default;
    explicit DeviceBuffer(std::size_t n) : count(n) {
        if (n) cuda_ok(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)), "cudaMalloc");
    }
    ~DeviceBuffer() { if (ptr) cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void upload(const std::vector<T>& src) {
        if (src.size() != count) fail("DeviceBuffer: upload size mismatch");
        if (count)
            cuda_ok(cudaMemcpy(ptr, src.data(), count * sizeof(T), cudaMemcpyHostToDevice),
                    "cudaMemcpy H2D");
    }
    std::vector<T> read() const {
        std::vector<T> dst(count);
        if (count)
            cuda_ok(cudaMemcpy(dst.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost),
                    "cudaMemcpy D2H");
        return dst;
    }
};

bool same_bits(const std::vector<B>& a, const std::vector<B>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(B)) == 0);
}

bool same_floats(const std::vector<float>& a, const std::vector<float>& b) {
    return a.size() == b.size() &&
           (a.empty() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0);
}

bool same_row(const std::vector<B>& a, const std::vector<B>& b, int row, int vocab) {
    const std::size_t off = std::size_t(row) * vocab;
    return std::memcmp(a.data() + off, b.data() + off, std::size_t(vocab) * sizeof(B)) == 0;
}

struct Worst {
    double ratio = -1.0;
    double abs_err = 0.0;
    double rel_err = 0.0;
    double got = 0.0;
    double ref = 0.0;
    int row = -1;
    int col = -1;
    long long finite = 0;
    long long nan_checked = 0;
};

Worst worst_loss;
Worst worst_grad;

void check_value(const char* kind, Worst& worst, int row, int col, double got, double ref,
                 double atol, double rtol) {
    const std::string where = std::string(kind) + "[" + std::to_string(row) +
                              (col >= 0 ? "," + std::to_string(col) : std::string()) + "]";
    if (std::isnan(ref)) {
        if (!std::isnan(got)) fail(where + ": expected NaN, got " + fmt(got));
        ++worst.nan_checked;
        return;
    }
    if (!std::isfinite(got))
        fail(where + ": non-finite " + fmt(got) + ", expected " + fmt(ref));
    ++worst.finite;
    const double abs_err = std::abs(got - ref);
    const double limit = atol + rtol * std::abs(ref);
    const double ratio = abs_err / limit;
    if (ratio > worst.ratio) {
        worst.ratio = ratio;
        worst.abs_err = abs_err;
        worst.rel_err = ref != 0.0 ? abs_err / std::abs(ref)
                                   : (abs_err == 0.0 ? 0.0 : std::numeric_limits<double>::infinity());
        worst.got = got;
        worst.ref = ref;
        worst.row = row;
        worst.col = col;
    }
    if (ratio > 1.0)
        fail(where + ": got " + fmt(got) + ", expected " + fmt(ref) + " (abs " +
             fmt(abs_err) + ", limit " + fmt(limit) + ")");
}

struct Reference {
    std::vector<double> loss;
    std::vector<double> grad;
};

Reference reference(const std::vector<B>& logits, const std::vector<uint16_t>& labels,
                    const std::vector<float>& coefficients, int rows, int vocab) {
    Reference ref;
    ref.loss.resize(rows);
    ref.grad.resize(std::size_t(rows) * vocab);
    std::vector<double> e(vocab);
    for (int t = 0; t < rows; ++t) {
        const B* row = logits.data() + std::size_t(t) * vocab;
        const int label = labels[t];
        double peak = -std::numeric_limits<double>::infinity();
        for (int i = 0; i < vocab; ++i) peak = std::max(peak, double(to_f(row[i])));
        double sum = 0.0;
        for (int i = 0; i < vocab; ++i) {
            e[i] = std::exp(double(to_f(row[i])) - peak);
            sum += e[i];
        }
        const double w = double(coefficients[t]);
        const bool valid = label < vocab;
        ref.loss[t] = valid ? (peak - double(to_f(row[label])) + std::log(sum))
                            : std::numeric_limits<double>::quiet_NaN();
        for (int i = 0; i < vocab; ++i) {
            const double p = e[i] / sum;
            const double target = (valid && i == label) ? 1.0 : 0.0;
            ref.grad[std::size_t(t) * vocab + i] = (p - target) * w;
        }
    }
    return ref;
}

void compare(const std::string& name, const Reference& ref, int rows, int vocab,
             const std::vector<float>& loss, const std::vector<B>& grad) {
    if (loss.size() != std::size_t(rows)) fail(name + ": bad loss size");
    if (grad.size() != std::size_t(rows) * vocab) fail(name + ": bad grad size");
    for (int t = 0; t < rows; ++t)
        check_value((name + " loss").c_str(), worst_loss, t, -1, double(loss[t]),
                    ref.loss[t], kLossAtol, kLossRtol);
    for (int t = 0; t < rows; ++t)
        for (int i = 0; i < vocab; ++i) {
            const std::size_t k = std::size_t(t) * vocab + i;
            check_value((name + " grad").c_str(), worst_grad, t, i, double(to_f(grad[k])),
                        ref.grad[k], kGradAtol, kGradRtol);
        }
}

uint32_t next_u32(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

float next_float(uint32_t& state, float lo, float hi) {
    const uint32_t u = next_u32(state) >> 8;
    return lo + (hi - lo) * (float(u) / 16777216.f);
}

std::vector<B> make_logits(int rows, int vocab, uint32_t seed, bool extremes) {
    std::vector<B> x(std::size_t(rows) * vocab);
    uint32_t s = seed ? seed : 1u;
    for (int r = 0; r < rows; ++r) {
        B* row = x.data() + std::size_t(r) * vocab;
        const int mode = extremes ? (r % 4) : 0;
        if (mode == 1) {
            const int peak = int(next_u32(s) % uint32_t(vocab));
            for (int i = 0; i < vocab; ++i) row[i] = to_bf(next_float(s, -42.f, -38.f));
            row[peak] = to_bf(next_float(s, 38.f, 42.f));
        } else if (mode == 2) {
            const float v = to_f(to_bf(next_float(s, -3.f, 3.f)));
            for (int i = 0; i < vocab; ++i) row[i] = to_bf(v);
        } else if (mode == 3) {
            const float base = to_f(to_bf(next_float(s, -2.f, 2.f)));
            for (int i = 0; i < vocab; ++i)
                row[i] = to_bf(base + ((i % 5) - 2) * 2.5f + next_float(s, -0.25f, 0.25f));
        } else {
            for (int i = 0; i < vocab; ++i) row[i] = to_bf(next_float(s, -6.f, 6.f));
        }
    }
    return x;
}

std::vector<uint16_t> make_labels(int rows, int vocab, uint32_t seed) {
    std::vector<uint16_t> y(rows);
    uint32_t s = seed ? seed : 7u;
    for (int r = 0; r < rows; ++r) {
        if (rows == 1) y[r] = uint16_t(vocab - 1);
        else if (r == 0) y[r] = 0;
        else if (r == 1) y[r] = uint16_t(vocab - 1);
        else y[r] = uint16_t(next_u32(s) % uint32_t(vocab));
    }
    return y;
}

std::vector<float> make_coefficients(int rows) {
    static const float pattern[] = {1.f, -0.75f, 0.f, 3.5f, 0.3f, -2.25f, 1.f / 7.f, 0.125f};
    std::vector<float> w(rows);
    if (rows == 1) { w[0] = 0.3f; return w; }
    for (int r = 0; r < rows; ++r) w[r] = pattern[r % 8];
    return w;
}

struct Result {
    std::vector<float> loss;
    std::vector<B> grad;
};

Result run_weighted(const std::vector<B>& logits, const std::vector<uint16_t>& labels,
                    const std::vector<float>& coefficients, int rows, int vocab,
                    cudaStream_t stream) {
    DeviceBuffer<B> d_logits(logits.size());
    DeviceBuffer<uint16_t> d_labels(labels.size());
    DeviceBuffer<float> d_coef(coefficients.size());
    DeviceBuffer<float> d_loss(rows);
    d_logits.upload(logits);
    d_labels.upload(labels);
    d_coef.upload(coefficients);
    argo::rotary::weighted_nll(d_logits.ptr, d_labels.ptr, d_coef.ptr, d_loss.ptr, rows,
                               vocab, stream);
    cuda_ok(cudaStreamSynchronize(stream), "weighted_nll synchronize");
    Result out;
    out.loss = d_loss.read();
    out.grad = d_logits.read();
    return out;
}

Result run_nll(const std::vector<B>& logits, const std::vector<uint16_t>& labels,
               int rows, int vocab, float scale, cudaStream_t stream) {
    DeviceBuffer<B> d_logits(logits.size());
    DeviceBuffer<uint16_t> d_labels(labels.size());
    DeviceBuffer<float> d_loss(rows);
    d_logits.upload(logits);
    d_labels.upload(labels);
    argo::rotary::nll(d_logits.ptr, d_labels.ptr, d_loss.ptr, rows, vocab, scale, stream);
    cuda_ok(cudaStreamSynchronize(stream), "nll synchronize");
    Result out;
    out.loss = d_loss.read();
    out.grad = d_logits.read();
    return out;
}

// 1. Independent double reference over cached and long paths, including 36864.
void test_reference(cudaStream_t stream) {
    struct Case { int rows, vocab; };
    const Case cases[] = {
        {5, 8}, {4, 512}, {5, 1032}, {3, 4096}, {3, 4104}, {3, 8192},
        {2, 8200}, {2, 16392}, {2, 32776}, {7, 36864}, {4, 36872}, {2, 65536},
    };
    int n = 0;
    for (const Case& c : cases) {
        const auto logits = make_logits(c.rows, c.vocab, 0x1234u + uint32_t(n) * 977u, true);
        const auto labels = make_labels(c.rows, c.vocab, 0x5678u + uint32_t(n) * 131u);
        const auto coef = make_coefficients(c.rows);
        const auto out = run_weighted(logits, labels, coef, c.rows, c.vocab, stream);
        const auto ref = reference(logits, labels, coef, c.rows, c.vocab);
        compare("reference rows=" + std::to_string(c.rows) + " vocab=" + std::to_string(c.vocab),
                ref, c.rows, c.vocab, out.loss, out.grad);
        ++n;
    }
    std::cout << "[OK] weighted_nll: independent double reference over " << n
              << " shapes (vocab 8..65536; 36864 cached, 36872 long tail)\n";
}

// 2. Masked rows: zero coefficient gives zero gradient, label/logit edits on masked
//    rows cannot leak, raw losses ignore coefficients, OOR masked label gives raw NaN.
void test_masking(cudaStream_t stream) {
    const int rows = 6;
    for (int vocab : {1032, 36872}) {
        const auto logits = make_logits(rows, vocab, 0xA11CEu + uint32_t(vocab), true);
        const auto labels = make_labels(rows, vocab, 0xBEEFu + uint32_t(vocab));
        const std::vector<float> coef{1.f, 0.f, -2.5f, 0.f, 0.3f, 0.f};
        const std::string tag = " vocab=" + std::to_string(vocab);
        const auto base = run_weighted(logits, labels, coef, rows, vocab, stream);
        const auto base_ref = reference(logits, labels, coef, rows, vocab);
        compare("mask baseline" + tag, base_ref, rows, vocab, base.loss, base.grad);
        for (int r : {1, 3, 5})
            for (int i = 0; i < vocab; ++i)
                if (to_f(base.grad[std::size_t(r) * vocab + i]) != 0.0)
                    fail("mask: masked row " + std::to_string(r) + " gradient is not zero" + tag);
        auto changed = labels;
        changed[1] = uint16_t((labels[1] + 1) % vocab);
        changed[3] = uint16_t(vocab - 1);
        changed[5] = uint16_t(vocab);  // out-of-range label on a masked row
        const auto alt = run_weighted(logits, changed, coef, rows, vocab, stream);
        for (int r : {0, 2, 4})
            if (!same_row(base.grad, alt.grad, r, vocab))
                fail("mask: changing masked labels changed an active row gradient" + tag);
        for (int r : {1, 3, 5})
            for (int i = 0; i < vocab; ++i)
                if (to_f(alt.grad[std::size_t(r) * vocab + i]) != 0.0)
                    fail("mask: masked row gradient is not zero after label edit" + tag);
        for (int r : {0, 2, 4})
            if (base.loss[r] != alt.loss[r])
                fail("mask: changing masked labels changed an unmasked raw loss" + tag);
        if (!std::isnan(alt.loss[5]))
            fail("mask: out-of-range masked row must report NaN raw loss" + tag);
        const auto alt_ref = reference(logits, changed, coef, rows, vocab);
        compare("mask changed labels" + tag, alt_ref, rows, vocab, alt.loss, alt.grad);
        // Editing a masked row's logits must not affect any other row.
        auto masked_edit = logits;
        for (int i = 0; i < vocab; ++i) {
            const std::size_t k = std::size_t(1) * vocab + i;
            masked_edit[k] = to_bf(to_f(masked_edit[k]) + ((i % 7) - 3) * 0.75f);
        }
        const auto m_out = run_weighted(masked_edit, labels, coef, rows, vocab, stream);
        for (int r : {0, 2, 4}) {
            if (m_out.loss[r] != base.loss[r])
                fail("mask: masked-row logit edit changed another row loss" + tag);
            if (!same_row(m_out.grad, base.grad, r, vocab))
                fail("mask: masked-row logit edit changed another row gradient" + tag);
        }
        for (int i = 0; i < vocab; ++i)
            if (to_f(m_out.grad[std::size_t(1) * vocab + i]) != 0.0)
                fail("mask: masked-row gradient became non-zero after logit edit" + tag);
        // Editing an unmasked row must only change that row.
        auto active_edit = logits;
        for (int i = 0; i < vocab; ++i)
            active_edit[i] = to_bf(to_f(active_edit[i]) + ((i % 5) - 2) * 1.25f);
        const auto a_out = run_weighted(active_edit, labels, coef, rows, vocab, stream);
        for (int r = 1; r < rows; ++r) {
            if (a_out.loss[r] != base.loss[r])
                fail("mask: row 0 logit edit changed another row loss" + tag);
            if (!same_row(a_out.grad, base.grad, r, vocab))
                fail("mask: row 0 logit edit changed another row gradient" + tag);
        }
        if (same_row(a_out.grad, base.grad, 0, vocab))
            fail("mask: row 0 logit edit did not change row 0 gradient" + tag);
        // All-zero coefficients: raw losses unchanged, every gradient exactly zero.
        const std::vector<float> zero(rows, 0.f);
        const auto z = run_weighted(logits, labels, zero, rows, vocab, stream);
        const auto z_ref = reference(logits, labels, zero, rows, vocab);
        compare("mask all-zero" + tag, z_ref, rows, vocab, z.loss, z.grad);
        if (!same_floats(z.loss, base.loss))
            fail("mask: raw loss depends on coefficients" + tag);
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < vocab; ++i)
                if (to_f(z.grad[std::size_t(r) * vocab + i]) != 0.0)
                    fail("mask: all-zero coefficient row " + std::to_string(r) +
                         " gradient is not zero" + tag);
    }
    std::cout << "[OK] weighted_nll: masking (zero rows, label/logit isolation, OOR masked label, all-zero)\n";
}

// 3. Non-integer and signed coefficients; raw losses are coefficient-independent and
//    the gradient uses the signed coefficient exactly (no extra division).
void test_noninteger_signed(cudaStream_t stream) {
    const int rows = 5;
    for (int vocab : {4104, 36864, 36872}) {
        const auto logits = make_logits(rows, vocab, 0xC0FFEEu + uint32_t(vocab), true);
        const auto labels = make_labels(rows, vocab, 0x1357u + uint32_t(vocab));
        const std::vector<float> coef{0.3f, -0.75f, 1.f / 7.f, -2.25f, 0.125f};
        const std::string tag = " vocab=" + std::to_string(vocab);
        const auto out = run_weighted(logits, labels, coef, rows, vocab, stream);
        const auto ref = reference(logits, labels, coef, rows, vocab);
        compare("non-integer" + tag, ref, rows, vocab, out.loss, out.grad);
        const std::vector<float> other{5.f, -1.5f, 0.f, 0.0625f, 12.f};
        const auto out2 = run_weighted(logits, labels, other, rows, vocab, stream);
        if (!same_floats(out.loss, out2.loss))
            fail("non-integer: raw loss changed with coefficients" + tag);
        const auto ref2 = reference(logits, labels, other, rows, vocab);
        compare("non-integer second set" + tag, ref2, rows, vocab, out2.loss, out2.grad);
        if (same_bits(out.grad, out2.grad))
            fail("non-integer: gradient ignored the coefficient change" + tag);
        // A zero coefficient on one row only zeroes that row's gradient.
        const std::vector<float> one_zero{1.f, 1.f, 0.f, 1.f, 1.f};
        const auto z = run_weighted(logits, labels, one_zero, rows, vocab, stream);
        for (int i = 0; i < vocab; ++i) {
            if (to_f(z.grad[std::size_t(2) * vocab + i]) != 0.0)
                fail("non-integer: zero-coefficient row 2 gradient is not zero" + tag);
            if (to_f(z.grad[i]) == 0.0)
                fail("non-integer: zeroing row 2 zeroed row 0 gradient" + tag);
        }
    }
    std::cout << "[OK] weighted_nll: non-integer/signed coefficients, raw loss invariance, no extra division\n";
}

// 4. Old nll path: uniform coefficients must equal nll(grad_scale=c) bit for bit,
//    and out-of-range labels keep the old NaN loss / unmodified-softmax gradient.
void test_old_path(cudaStream_t stream) {
    const float scales[] = {1.f, -2.5f, 0.f, 0.125f, 3.f};
    const int vocabs[] = {8, 512, 4096, 8200, 16392, 32776, 36864, 36872, 65536};
    int runs = 0;
    for (int vocab : vocabs) {
        const int rows = 5;
        const auto logits = make_logits(rows, vocab, 0x01D00Du + uint32_t(vocab), true);
        const auto labels = make_labels(rows, vocab, 0x0FACEu + uint32_t(vocab));
        const std::string tag = " vocab=" + std::to_string(vocab);
        for (float c : scales) {
            const std::vector<float> coef(rows, c);
            const auto w = run_weighted(logits, labels, coef, rows, vocab, stream);
            const auto o = run_nll(logits, labels, rows, vocab, c, stream);
            const std::string sc = tag + " scale=" + fmt(double(c));
            if (!same_bits(w.grad, o.grad))
                fail("old path: weighted gradient differs bitwise from nll" + sc);
            if (!same_floats(w.loss, o.loss))
                fail("old path: weighted raw loss differs bitwise from nll" + sc);
            const auto ref = reference(logits, labels, coef, rows, vocab);
            compare("old path weighted" + sc, ref, rows, vocab, w.loss, w.grad);
            compare("old path nll" + sc, ref, rows, vocab, o.loss, o.grad);
            ++runs;
        }
    }
    struct Oor { int rows, vocab; };
    for (Oor c : {Oor{3, 8}, Oor{3, 36864}, Oor{3, 36872}}) {
        auto logits = make_logits(c.rows, c.vocab, 0x0BADu + uint32_t(c.vocab), true);
        auto labels = make_labels(c.rows, c.vocab, 0x0F00u + uint32_t(c.vocab));
        labels[0] = uint16_t(c.vocab);  // first out-of-range value
        labels[c.rows - 1] = 65535;     // uint16 maximum, out of range for these vocabs
        const std::string tag = " vocab=" + std::to_string(c.vocab);
        for (float s : {1.f, -0.5f, 0.f}) {
            const std::vector<float> coef(c.rows, s);
            const auto w = run_weighted(logits, labels, coef, c.rows, c.vocab, stream);
            const auto o = run_nll(logits, labels, c.rows, c.vocab, s, stream);
            const std::string sc = tag + " scale=" + fmt(double(s));
            if (!same_bits(w.grad, o.grad))
                fail("old path OOR: weighted gradient differs bitwise from nll" + sc);
            const auto ref = reference(logits, labels, coef, c.rows, c.vocab);
            compare("old path OOR weighted" + sc, ref, c.rows, c.vocab, w.loss, w.grad);
            compare("old path OOR nll" + sc, ref, c.rows, c.vocab, o.loss, o.grad);
            if (!std::isnan(w.loss[0]) || !std::isnan(o.loss[0]) ||
                !std::isnan(w.loss[c.rows - 1]) || !std::isnan(o.loss[c.rows - 1]))
                fail("old path OOR: expected NaN raw loss" + sc);
            ++runs;
        }
    }
    std::cout << "[OK] weighted_nll: old nll path bitwise-equivalent for uniform coefficients ("
              << runs << " paired runs) and out-of-range labels\n";
}

template<class F>
void expect_invalid(const std::string& what, F&& fn) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    } catch (const std::exception& e) {
        fail(what + ": threw wrong exception: " + e.what());
    }
    fail(what + ": did not throw std::invalid_argument");
}

// 5. Argument validation throws and leaves buffers untouched; label edge cases.
void test_exceptions(cudaStream_t stream) {
    const int rows = 2, vocab = 8;
    const auto logits = make_logits(rows, vocab, 0xEE11u, false);
    const auto labels = make_labels(rows, vocab, 0xEE22u);
    const std::vector<float> coef{1.f, -0.5f};
    const std::vector<float> zero_loss(rows, 0.f);
    DeviceBuffer<B> d_logits(logits.size());
    DeviceBuffer<uint16_t> d_labels(labels.size());
    DeviceBuffer<float> d_coef(coef.size());
    DeviceBuffer<float> d_loss(rows);
    d_logits.upload(logits);
    d_labels.upload(labels);
    d_coef.upload(coef);
    d_loss.upload(zero_loss);
    using argo::rotary::nll;
    using argo::rotary::weighted_nll;
    expect_invalid("weighted_nll null logits", [&] {
        weighted_nll(nullptr, d_labels.ptr, d_coef.ptr, d_loss.ptr, rows, vocab, stream);
    });
    expect_invalid("weighted_nll null labels", [&] {
        weighted_nll(d_logits.ptr, nullptr, d_coef.ptr, d_loss.ptr, rows, vocab, stream);
    });
    expect_invalid("weighted_nll null coefficients", [&] {
        weighted_nll(d_logits.ptr, d_labels.ptr, nullptr, d_loss.ptr, rows, vocab, stream);
    });
    expect_invalid("weighted_nll null losses", [&] {
        weighted_nll(d_logits.ptr, d_labels.ptr, d_coef.ptr, nullptr, rows, vocab, stream);
    });
    expect_invalid("nll null logits", [&] {
        nll(nullptr, d_labels.ptr, d_loss.ptr, rows, vocab, 1.f, stream);
    });
    expect_invalid("nll null labels", [&] {
        nll(d_logits.ptr, nullptr, d_loss.ptr, rows, vocab, 1.f, stream);
    });
    expect_invalid("nll null losses", [&] {
        nll(d_logits.ptr, d_labels.ptr, nullptr, rows, vocab, 1.f, stream);
    });
    for (int bad : {0, -1, std::numeric_limits<int>::min()}) {
        expect_invalid("weighted_nll rows=" + std::to_string(bad), [&] {
            weighted_nll(d_logits.ptr, d_labels.ptr, d_coef.ptr, d_loss.ptr, bad, vocab, stream);
        });
        expect_invalid("nll rows=" + std::to_string(bad), [&] {
            nll(d_logits.ptr, d_labels.ptr, d_loss.ptr, bad, vocab, 1.f, stream);
        });
    }
    for (int bad : {0, 4, 7, 9, 12, -8, 65544, 1 << 20}) {
        expect_invalid("weighted_nll vocab=" + std::to_string(bad), [&] {
            weighted_nll(d_logits.ptr, d_labels.ptr, d_coef.ptr, d_loss.ptr, rows, bad, stream);
        });
        expect_invalid("nll vocab=" + std::to_string(bad), [&] {
            nll(d_logits.ptr, d_labels.ptr, d_loss.ptr, rows, bad, 1.f, stream);
        });
    }
    // Every rejected call must happen before any launch: buffers are untouched.
    if (!same_bits(d_logits.read(), logits))
        fail("exceptions: a rejected call modified logits");
    if (!same_floats(d_loss.read(), zero_loss))
        fail("exceptions: a rejected call wrote losses");
    // A valid call still works afterwards.
    const auto out = run_weighted(logits, labels, coef, rows, vocab, stream);
    const auto ref = reference(logits, labels, coef, rows, vocab);
    compare("post-exception", ref, rows, vocab, out.loss, out.grad);
    std::cout << "[OK] weighted_nll: invalid pointers/rows/vocab throw std::invalid_argument without side effects\n";
}

// 6. Partial last vocab chunk / last row and out-of-bounds write guards.
void test_tail_guards(cudaStream_t stream) {
    struct Case { int rows, vocab; };
    const Case cases[] = {{1, 8}, {3, 4104}, {2, 8200}, {2, 16392}, {2, 32776},
                          {3, 36864}, {2, 36872}, {2, 65536}};
    constexpr int kGuard = 16;  // BF16 elements before and after all logits
    const uint16_t kCanary = 0x5A5A;
    for (const Case& c : cases) {
        const auto logits = make_logits(c.rows, c.vocab, 0x7A11u + uint32_t(c.vocab), true);
        const auto labels = make_labels(c.rows, c.vocab, 0x7A22u + uint32_t(c.vocab));
        const auto coef = make_coefficients(c.rows);
        std::vector<uint16_t> raw(std::size_t(c.rows) * c.vocab + 2 * kGuard, kCanary);
        std::memcpy(raw.data() + kGuard, logits.data(), logits.size() * sizeof(uint16_t));
        DeviceBuffer<uint16_t> d_raw(raw.size());
        d_raw.upload(raw);
        B* d_logits = reinterpret_cast<B*>(d_raw.ptr + kGuard);
        DeviceBuffer<uint16_t> d_labels(labels.size());
        DeviceBuffer<float> d_coef(coef.size());
        DeviceBuffer<float> d_loss(c.rows);
        d_labels.upload(labels);
        d_coef.upload(coef);
        argo::rotary::weighted_nll(d_logits, d_labels.ptr, d_coef.ptr, d_loss.ptr, c.rows,
                                   c.vocab, stream);
        cuda_ok(cudaStreamSynchronize(stream), "tail guard synchronize");
        const auto got_raw = d_raw.read();
        const std::string tag = " rows=" + std::to_string(c.rows) +
                                " vocab=" + std::to_string(c.vocab);
        for (int i = 0; i < kGuard; ++i) {
            if (got_raw[i] != kCanary)
                fail("tail: write before the first logits row" + tag);
            if (got_raw[got_raw.size() - 1 - i] != kCanary)
                fail("tail: write after the last logits element" + tag);
        }
        std::vector<B> got_grad(logits.size());
        std::memcpy(got_grad.data(), got_raw.data() + kGuard, got_grad.size() * sizeof(uint16_t));
        const auto got_loss = d_loss.read();
        const auto ref = reference(logits, labels, coef, c.rows, c.vocab);
        compare("tail" + tag, ref, c.rows, c.vocab, got_loss, got_grad);
    }
    std::cout << "[OK] weighted_nll: partial final vocab chunks, last row and guard canaries intact\n";
}

}  // namespace

int main() try {
    cudaStream_t stream = nullptr;
    cuda_ok(cudaStreamCreate(&stream), "cudaStreamCreate");
    test_reference(stream);
    test_masking(stream);
    test_noninteger_signed(stream);
    test_old_path(stream);
    test_exceptions(stream);
    test_tail_guards(stream);
    cuda_ok(cudaStreamDestroy(stream), "cudaStreamDestroy");
    std::cout << "[OK] worst finite loss abs=" << fmt(worst_loss.abs_err)
              << " rel=" << fmt(worst_loss.rel_err) << " ratio=" << fmt(worst_loss.ratio)
              << " at row " << worst_loss.row
              << "; worst finite grad abs=" << fmt(worst_grad.abs_err)
              << " rel=" << fmt(worst_grad.rel_err) << " ratio=" << fmt(worst_grad.ratio)
              << " at [" << worst_grad.row << "," << worst_grad.col << "]\n";
    std::cout << "[OK] finite checks: loss=" << worst_loss.finite << " grad=" << worst_grad.finite
              << "; expected-NaN checks: loss=" << worst_loss.nan_checked
              << " grad=" << worst_grad.nan_checked << "\n";
    std::cout << "[OK] weighted_nll: all checks passed\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << "\n";
    return 1;
}
