#include "../src/ops.cuh"

#include <cmath>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace wish {
namespace {
void check_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("ops test: ") + cudaGetErrorString(status));
}

template<class T>
struct Buffer {
    T* ptr = nullptr;
    std::size_t count;
    explicit Buffer(std::size_t n) : count(n) {
        check_cuda(cudaMalloc(reinterpret_cast<void**>(&ptr), n * sizeof(T)));
    }
    explicit Buffer(const std::vector<T>& src) : Buffer(src.size()) { upload(src); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload(const std::vector<T>& src) {
        if (src.size() != count) throw std::runtime_error("test buffer size mismatch");
        check_cuda(cudaMemcpy(ptr, src.data(), count * sizeof(T), cudaMemcpyHostToDevice));
    }
    std::vector<T> read() const {
        std::vector<T> dst(count);
        check_cuda(cudaMemcpy(dst.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost));
        return dst;
    }
};

// Compare with CPU double arithmetic on the actual (rounded BF16) inputs.
double val(B x) { return __bfloat162float(x); }
B bf(double x) { return __float2bfloat16_rn(static_cast<float>(x)); }

void expect(const char* op, int i, double got, double ref,
            double rel = .0041, double abs = 1e-6) {
    if (!(std::abs(got - ref) <= abs + rel * std::abs(ref))) {
        throw std::runtime_error(std::string(op) + "[" + std::to_string(i) + "]: got " +
                                 std::to_string(got) + ", expected " + std::to_string(ref));
    }
}

void test_norm_and_pointwise() {
    constexpr int T = 5, C = 259, n = T * C;
    std::vector<B> x(n), dy(n), initial(n);
    for (int i = 0; i < n; ++i) {
        const double scale = i < C ? 0. : (i < 2 * C ? 1e-5 : .0625);
        x[i] = bf(((i * 67) % 193 - 96) * scale);
        dy[i] = bf(((i * 41) % 79 - 39) / 32.);
        initial[i] = bf(((i * 21) % 43 - 21) / 64.);
    }
    Buffer<B> X(x), G(dy), Y(n), D(initial);
    rms(X.ptr, Y.ptr, T, C);
    rms_backward(X.ptr, G.ptr, D.ptr, T, C, false);
    auto y = Y.read(), dx = D.read();
    D.upload(initial);
    rms_backward(X.ptr, G.ptr, D.ptr, T, C, true);
    const auto accumulated = D.read();
    for (int t = 0; t < T; ++t) {
        double ss = 0., dot = 0.;
        for (int i = t * C; i < (t + 1) * C; ++i) {
            ss += val(x[i]) * val(x[i]);
            dot += val(x[i]) * val(dy[i]);
        }
        const double inv = 1. / std::sqrt(ss / C + 1e-5);
        for (int i = t * C; i < (t + 1) * C; ++i) {
            const double ref = val(dy[i]) * inv - val(x[i]) * (dot / C) * inv * inv * inv;
            expect("rms", i, val(y[i]), val(x[i]) * inv);
            expect("rms_backward", i, val(dx[i]), ref);
            expect("rms_backward(add)", i, val(accumulated[i]), val(initial[i]) + ref);
        }
    }

    gelu(X.ptr, Y.ptr, n);
    gelu_backward(X.ptr, G.ptr, D.ptr, n);
    y = Y.read();
    dx = D.read();
    add(X.ptr, G.ptr, n);
    const auto sum = X.read();
    for (int i = 0; i < n; ++i) {
        const double a = val(x[i]);
        const double cdf = .5 * std::erfc(-a / std::sqrt(2.));
        const double pdf = std::exp(-.5 * a * a) / std::sqrt(2. * std::acos(-1.));
        expect("gelu", i, val(y[i]), a * cdf, .0041, 1e-10);
        expect("gelu_backward", i, val(dx[i]), val(dy[i]) * (cdf + a * pdf), .0041, 1e-10);
        expect("add", i, val(sum[i]), val(bf(a + val(dy[i]))), 0., 0.);
    }
}

void test_embedding(int T, int C) {
    const int n = T * C, nw = 256 * C;
    std::vector<unsigned char> ids(T);
    std::vector<B> w(nw), p(n), dy(n), dw(nw), dp(n);
    std::vector<double> expected_dw(nw);
    for (int t = 0; t < T; ++t)
        ids[t] = static_cast<unsigned char>(t % 3 == 0 ? 255 : t % 19);
    for (int i = 0; i < nw; ++i) {
        w[i] = bf((i * 37 % 173 - 86) / 64.);
        dw[i] = bf((i * 29 % 79 - 39) / 128.);
        expected_dw[i] = val(dw[i]);
    }
    for (int i = 0; i < n; ++i) {
        p[i] = bf((i * 31 % 97 - 48) / 256.);
        dy[i] = bf((i * 17 % 193 - 96) / 256.);
        dp[i] = bf((i * 13 % 47 - 23) / 32.);
        expected_dw[ids[i / C] * C + i % C] += val(dy[i]);
    }
    Buffer<unsigned char> I(ids);
    Buffer<B> W(w), P(p), G(dy), DW(dw), DP(dp), Y(n);
    embedding(W.ptr, P.ptr, I.ptr, Y.ptr, T, C);
    embedding_backward(G.ptr, I.ptr, DW.ptr, DP.ptr, T, C);
    const auto out = Y.read(), weights = DW.read(), pos = DP.read();
    for (int i = 0; i < n; ++i) {
        const int j = ids[i / C] * C + i % C;
        expect("embedding", i, val(out[i]), val(bf(val(w[j]) + val(p[i]))), 0., 0.);
        expect("embedding dp", i, val(pos[i]), val(bf(val(dp[i]) + val(dy[i]))), 0., 0.);
    }
    for (int i = 0; i < nw; ++i)
        expect("embedding dw", i, val(weights[i]), val(bf(expected_dw[i])), 0., 0.);
    DW.upload(dw);
    DP.upload(dp);
    embedding_backward(G.ptr, I.ptr, DW.ptr, DP.ptr, T, C);
    const auto weights2 = DW.read(), pos2 = DP.read();
    if (std::memcmp(weights.data(), weights2.data(), nw * sizeof(B)) ||
        std::memcmp(pos.data(), pos2.data(), n * sizeof(B)))
        throw std::runtime_error("embedding_backward: non-deterministic accumulation");
}

void test_loss() {
    constexpr int T = 5, V = 256;
    constexpr float factor = .03125f;
    const std::vector<unsigned char> target{255, 0, 123, 7, 31};
    std::vector<B> x(T * V);
    for (int c = 0; c < V; ++c) {
        x[c] = bf(8192.);
        x[V + c] = bf(c == 255 ? 1024. : -1024.);
        x[2 * V + c] = bf((c * 37 % 149 - 74) / 16.);
        x[3 * V + c] = bf(c == 7 ? 25. : 0.);
        x[4 * V + c] = bf(-1024. + (c % 3) * 4.);
    }
    Buffer<B> X(x), D(x.size());
    Buffer<unsigned char> labels(target);
    Buffer<float> L(T), eval(T);
    cross_entropy(X.ptr, labels.ptr, D.ptr, L.ptr, T, factor);
    cross_entropy(X.ptr, labels.ptr, nullptr, eval.ptr, T, 0.f);
    const auto loss = L.read(), eval_loss = eval.read();
    const auto dx = D.read();
    for (int t = 0; t < T; ++t) {
        const int label = target[t], base = t * V;
        double peak = val(x[base]);
        for (int c = 1; c < V; ++c) peak = std::fmax(peak, val(x[base + c]));
        double other = 0.;
        for (int c = 0; c < V; ++c)
            if (c != label) other += std::exp(val(x[base + c]) - peak);
        const double denom = other + std::exp(val(x[base + label]) - peak);
        const double loss_ref = (peak - val(x[base + label])) + std::log(denom);
        expect("loss", t, loss[t], loss_ref, 2e-6, 1e-14);
        expect("loss(eval)", t, eval_loss[t], loss_ref, 2e-6, 1e-14);
        for (int c = 0; c < V; ++c) {
            const double grad = (c == label ? -other : std::exp(val(x[base + c]) - peak)) / denom;
            expect("cross_entropy grad", base + c, val(dx[base + c]), factor * grad, .0041, 1e-16);
        }
    }
}
}  // namespace

void test_ops() {
    test_norm_and_pointwise();
    test_embedding(37, 259);
    test_embedding(512, 17);
    test_loss();
}
}  // namespace wish
