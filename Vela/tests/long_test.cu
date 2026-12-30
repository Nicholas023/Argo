#include <vela/attention.hpp>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {
using B = vela::BFloat16;
constexpr int T = 8192, H = 12, G = 4, D = 64;
constexpr int Q = T*H*D, K = T*G*D;

void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

template<class V> struct Buffer {
    std::vector<V> host;
    V* p = nullptr;
    explicit Buffer(int n) : host(n, V(0.f)) { check(cudaMalloc(&p, bytes())); }
    ~Buffer() { cudaFree(p); }
    size_t bytes() const { return sizeof(V)*host.size(); }
    void upload() { check(cudaMemcpy(p, host.data(), bytes(), cudaMemcpyHostToDevice)); }
    void download() { check(cudaMemcpy(host.data(), p, bytes(), cudaMemcpyDeviceToHost)); }
};

struct Error {
    double worst = 0;
    void compare(double x, double ref) {
        if (!std::isfinite(x)) throw std::runtime_error("nonfinite long result");
        worst = std::fmax(worst, std::abs(x-ref)/(1.+std::abs(ref)));
    }
};

void run() {
    vela::AttentionPlan plan({1,T,H,G});
    Buffer<B> q(Q), k(K), v(K), o(Q), grad(Q), dq(Q), dk(K), dv(K);
    Buffer<float> lse(T*H), work(T*H);
    // Orthogonal Q and K give uniform causal weights but nonzero dQ and dK.
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            q.host[(t*H+h)*D] = float(h%3+1);
            grad.host[(t*H+h)*D+2] = float(h%3+1)*0.25f;
        }
        for (int g = 0; g < G; ++g) {
            const float sign = t%2 ? -1.f : 1.f;
            k.host[(t*G+g)*D+1] = sign;
            v.host[(t*G+g)*D+2] = sign*float(g+1)*0.25f;
        }
    }
    q.upload(); k.upload(); v.upload(); grad.upload();
    plan.forward({q.p,k.p,v.p,o.p,lse.p});
    plan.backward({q.p,k.p,v.p,o.p,lse.p,grad.p,dq.p,dk.p,dv.p,work.p,work.bytes()});
    o.download(); lse.download(); dq.download(); dk.download(); dv.download();
    Error out, ls, qerr, kerr, verr;
    double harmonic = 0, correction = 0;
    for (int t = T-1; t >= 0; --t) {
        const double sign = t%2 ? -1. : 1.;
        const double mean = t%2 ? 0. : 1./(t+1);
        harmonic += 1./(t+1);
        correction += mean/(t+1);
        for (int h = 0; h < H; ++h) {
            const int row = t*H+h;
            const double factor = (h/3+1)*0.25;
            ls.compare(lse.host[row], std::log(double(t+1)));
            for (int d = 0; d < D; ++d) {
                out.compare(float(o.host[row*D+d]), d == 2 ? mean*factor : 0.);
                const double dq1 = factor*(h%3+1)*(1.-mean*mean)/32.;
                qerr.compare(float(dq.host[row*D+d]), d == 1 ? dq1 : 0.);
            }
        }
        // Sum_h(q_h*dO_h)/sqrt(D) = 14/32; sum_h(dO_h) = 6/4.
        for (int g = 0; g < G; ++g) {
            const double dk0 = (g+1)*0.25*(sign*harmonic - correction)*14./32.;
            for (int d = 0; d < D; ++d) {
                const int i = (t*G+g)*D+d;
                kerr.compare(float(dk.host[i]), d == 0 ? dk0 : 0.);
                verr.compare(float(dv.host[i]), d == 2 ? 1.5*harmonic : 0.);
            }
        }
    }
    std::printf("T=8192 max |error|/(1+|ref|): O %.6g LSE %.6g dQ %.6g dK %.6g dV %.6g\n",
                out.worst, ls.worst, qerr.worst, kerr.worst, verr.worst);
    if (out.worst > .002 || ls.worst > 1e-6 || qerr.worst > .002 || kerr.worst > .006 || verr.worst > .006)
        throw std::runtime_error("analytic long-sequence mismatch");
}
} // namespace

int main() {
    try { run(); std::puts("long analytic: PASS"); return 0; }
    catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
}
