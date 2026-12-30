#include "../src/optim.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace wish {
namespace {
using D8 = signed char;
using State = unsigned short;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(std::string("optimizer test: ") + message);
}

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

// Include an unused tail in every buffer. cudaMemcpy also checks asynchronous errors.
template<class T> struct Buffer {
    T* p = nullptr;
    std::vector<T> h;
    Buffer(int n, T value) : h(n, value) {
        check(cudaMalloc(reinterpret_cast<void**>(&p), n * sizeof(T)));
    }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void upload() { check(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice)); }
    void read() { check(cudaMemcpy(h.data(), p, h.size() * sizeof(T), cudaMemcpyDeviceToHost)); }
};

int direction(State q) {
    const int byte = q % 256;
    return byte < 128 ? byte : byte - 256;
}

double scale(State q) {
    const int u = q / 256;
    return std::ldexp(1.0 + (u % 8) / 8.0, u / 8 - 30);
}

// Reference value of a BF16 plus the residual measured *towards* its fine-grid
// neighbor. At a power of two the spacing halves on the side closer to zero.
double unit(double x) {
    return std::ldexp(1.0, x == 0 ? -141 : std::max(-126, std::ilogb(std::abs(x))) - 15);
}

double value(B b, D8 r) {
    const double w = __bfloat162float(b);
    int exp = 0;
    const double f = std::frexp(std::abs(w), &exp);
    const double step = f == 0.5 && exp > -125 && w * r < 0 ? unit(w) / 2 : unit(w);
    return w + r * step;
}

void test_reference(bool use_pem) {
    constexpr int n = 259, size = 512;
    Opt o{0.004f, 0.75f, 0.98f, 0.1f, 1e-9f};
    Buffer<B> w(size, B(7.0f)), g(size, B(3.0f));
    Buffer<D8> r(size, 53);
    Buffer<State> q(size, 0x4545);
    Buffer<float> m(size, 1.0f), v(size, 2.0f);
    for (int i = 0; i < n; ++i) {
        w.h[i] = B(float((i % 31) - 15) / 256.f);
        g.h[i] = B(float((i % 23) - 11) / 512.f);
        r.h[i] = 0;
        q.h[i] = 0;
        m.h[i] = v.h[i] = 0;
    }
    w.upload(); r.upload(); q.upload(); m.upload(); v.upload();
    for (int t = 1; t <= 6; ++t) {
        const auto prev_w = w.h; const auto prev_r = r.h; const auto prev_q = q.h;
        const auto prev_m = m.h; const auto prev_v = v.h;
        for (int i = 0; i < n; ++i) {
            if (t == 2) g.h[i] = B(-0.25f * __bfloat162float(g.h[i]));
            if (t == 3) g.h[i] = B(0.0f);
            if (t >= 4) g.h[i] = B(std::ldexp(float((i % 17) - 8), i % 26 - 34));
        }
        g.upload();
        o.grad_scale = t % 2 == 0 ? .321f : 1.f;
        if (use_pem) pem(w.p, g.p, q.p, r.p, n, o, 123, t);
        else adam(w.p, g.p, m.p, v.p, r.p, n, o, t);
        w.read(); r.read(); q.read(); m.read(); v.read();
        for (int i = 0; i < n; ++i) {
            const double grad = __bfloat162float(B(__bfloat162float(g.h[i]) * o.grad_scale));
            const double x = value(prev_w[i], prev_r[i]);
            double update;
            if (use_pem) {
                const double old_s = t == 1 ? 0.0 : scale(prev_q[i]);
                const double old_d = direction(prev_q[i]) / 127.0;
                const double a = o.beta * old_d * old_s + (1.0 - o.beta) * grad;
                const double s = std::max({double(o.eps), o.rho * old_s,
                                          o.beta * old_s + (1.0 - o.beta) * std::abs(grad)});
                update = a / s;
                require(std::abs(direction(q.h[i])) <= 127 &&
                        std::abs(direction(q.h[i]) - update * 127) <= 1.0001, "direction bin");
                const double bin = std::ldexp(1.0, std::ilogb(s) - 3);
                require(std::abs(scale(q.h[i]) - s) <= bin * 1.0001, "scale bin");
            } else {
                const double mt = double(o.beta) * prev_m[i] + (1.0 - o.beta) * grad;
                const double vt = double(o.rho) * prev_v[i] + (1.0 - o.rho) * grad * grad;
                require(std::abs(mt - m.h[i]) < 1e-9 && std::abs(vt - v.h[i]) < 1e-11,
                        "AdamW moment mismatch");
                const double mhat = mt / (1.0 - std::pow(double(o.beta), t));
                const double vhat = vt / (1.0 - std::pow(double(o.rho), t));
                update = mhat / (std::sqrt(vhat) + o.eps);
            }
            const double expected = x * (1.0 - double(o.lr) * o.decay) - o.lr * update;
            require(std::abs(value(w.h[i], r.h[i]) - expected) <= unit(expected) + 5e-9,
                    "compensated weight vs double reference");
        }
        for (int i = n; i < size; ++i) {
            require(__bfloat162float(w.h[i]) == 7 && r.h[i] == 53 && q.h[i] == 0x4545 &&
                    m.h[i] == 1 && v.h[i] == 2, "partial-block tail overwritten");
        }
    }
}

void test_rounding() {
    constexpr int n = 1025;
    constexpr unsigned long long seed = 0xc0ffee12345678abULL;
    const Opt tiny{1e-7f, 0.5f, 0.98f, 0.f, 1e-9f};
    Buffer<B> w(n, B(0.02f)), g(n, B(0.01f));
    Buffer<D8> r(n, 0);
    Buffer<State> q(n, 0);
    w.upload(); g.upload(); r.upload(); q.upload();
    const double initial = value(w.h[0], 0);
    for (int t = 1; t <= 512; ++t) pem(w.p, g.p, q.p, r.p, n, tiny, seed, t);
    w.read(); r.read(); q.read();
    double change = 0;
    for (int i = 0; i < n; ++i) change += initial - value(w.h[i], r.h[i]);
    const double fraction = change / (n * 512.0 * tiny.lr);
    require(fraction > 0.96 && fraction < 1.04, "lost sub-residual updates");

    const Opt decay{0.001f, 0.9f, 0.98f, 0.f, 1e-9f};
    std::fill(g.h.begin(), g.h.end(), B(0.f));
    g.upload();
    // Save, advance, restore, and repeat with nonzero step and three stochastic fields.
    auto advance = [&]() {
        for (int t = 513; t <= 527; ++t) pem(w.p, g.p, q.p, r.p, n, decay, seed, t);
    };
    const auto saved_w = w.h; const auto saved_q = q.h; const auto saved_r = r.h;
    advance(); w.read(); q.read(); r.read();
    const auto replay_w = w.h; const auto replay_q = q.h; const auto replay_r = r.h;
    w.h = saved_w; q.h = saved_q; r.h = saved_r;
    w.upload(); q.upload(); r.upload();
    advance(); w.read(); q.read(); r.read();
    require(!std::memcmp(w.h.data(), replay_w.data(), n * sizeof(B)) &&
            q.h == replay_q && r.h == replay_r, "rounding did not replay exactly");
    for (int t = 528; t <= 1024; ++t) pem(w.p, g.p, q.p, r.p, n, decay, seed, t);
    q.read();
    for (auto s : q.h) {
        require(direction(s) == 0 && scale(s) < 1e-4, "frozen state after zero gradients");
    }
}
} // namespace

void test_optim() {
    test_reference(true);
    test_reference(false);
    test_rounding();
}
} // namespace wish
