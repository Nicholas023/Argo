// Standalone oracle: no Python, Torch, bridge or explicit stream. Emit raw bytes as hex.
#include "optim.cuh"
#include <cuda_runtime.h>
#include <cstdio>
#include <stdexcept>

using namespace wish;
constexpr int N = 259;

void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}

template<class T> struct Buffer {
    T host[N], *p;
    Buffer() {
        check(cudaMalloc(&p, sizeof host));
        check(cudaMemset(p, 0, sizeof host));
    }
    ~Buffer() { cudaFree(p); }
    void upload() { check(cudaMemcpy(p, host, sizeof host, cudaMemcpyHostToDevice)); }
    void emit() {
        check(cudaMemcpy(host, p, sizeof host, cudaMemcpyDeviceToHost));
        for (unsigned char x : bytes()) std::printf("%02x", unsigned(x));
    }
    using Bytes = unsigned char[sizeof(T)*N];
    const Bytes& bytes() { return reinterpret_cast<const Bytes&>(host); }
};

void run(bool use_adam) {
    Buffer<B> w, g;
    Buffer<signed char> r;
    Buffer<unsigned short> packed;
    Buffer<float> m, v;
    for (int i=0; i<N; ++i) w.host[i] = B(float(i%31 - 15) / 16);
    w.upload();
    const float scales[] = {0.25f,0.5f,1,0,1,0.25f};
    for (int t=1; t<=6; ++t) {
        for (int i=0; i<N; ++i) g.host[i] = B(float((i*7 + t*3)%23 - 11) / 256);
        g.upload();
        const float lr = t==3 ? 0.f : 0.001f*t;
        Opt o{lr, use_adam ? 0.9f : 0.5f, 0.98f, 0.01f, use_adam ? 1e-8f : 1e-9f, scales[t-1]};
        if (use_adam) adam(w.p, g.p, m.p, v.p, r.p, N, o, t);
        else pem(w.p, g.p, packed.p, r.p, N, o, 0, t);
        w.emit(); r.emit();
        if (use_adam) { m.emit(); v.emit(); } else packed.emit();
        std::puts("");
    }
}

int main() {
    try { run(false); run(true); }
    catch (const std::exception& e) { std::fprintf(stderr, "%s", e.what()); return 1; }
}
