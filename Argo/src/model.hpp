#pragma once
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>
#include <utility>

namespace wish {
using B = __nv_bfloat16;
using Byte = unsigned char;
using U64 = unsigned long long;
inline void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
inline void check(cublasStatus_t code) {
    if (code != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cuBLAS failed: " + std::to_string(int(code)));
}

// Unique owner. Views into buffers are borrowed and never free device memory.
template<class T> class Device {
    T* p_ = nullptr;
    size_t n_;
public:
    explicit Device(size_t n) : n_(n) {
        if (n) check(cudaMalloc(reinterpret_cast<void**>(&p_), bytes()));
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    ~Device() { if (p_) cudaFree(p_); }
    T* data() const { return p_; }
    size_t bytes() const { return n_ * sizeof(T); }
    void zero() const { if (p_) check(cudaMemsetAsync(p_, 0, bytes())); }
};
struct Blas {
    cublasHandle_t h{};
    Blas() { check(cublasCreate(&h)); }
    ~Blas() { cublasDestroy(h); }
    Blas(const Blas&) = delete;
    Blas& operator=(const Blas&) = delete;
};

struct Shape {
    int T, C, H, L; // context, width, heads, layers
    void validate() const;
    int parameters() const { return (512+T)*C + L*12*C*C; }
    int hidden() const { return T*C; }
    int scores() const { return H*T*T; }
    int layer() const { return 16*hidden()+scores(); }
    int tape() const { return L*layer()+2*hidden()+T*256; }
    int scratch() const { return 9*hidden()+scores()+T*256; }
    int blocks() const { return (parameters()+1023)/1024; }
    size_t bytes(bool adam) const;
};
struct Settings {
    Shape shape{64,64,2,2};
    int accum = 1;
    bool adam = false;
    float lr = 0.003f, decay = 0.01f;
    U64 seed = 2026;
    void validate() const;
};
struct StepResult { float loss, norm; };

// Element offsets are compiled once; execution never performs string lookup.
struct ByteLayout {
    struct Row { size_t x,norm,qkv,prob,attn,skip,norm2,fc,act; };
    std::vector<Row> layers;
    size_t final_x, final_norm, logits, dy, u, v, dp, dlogits, tape_count, scratch_count;
    explicit ByteLayout(const Shape&);
};

// One sequence per microbatch. All activations, weights and gradients are BF16.
class Model {
    ByteLayout offsets_;
    Blas blas_;
    Device<B> tape_, scratch_;
    Device<Byte> ids_;
    Device<float> losses_, partial_, sum_;
    B* forward();
    void backward(B* dlogits);
public:
    const Settings cfg;
    Device<B> w, g;
    Device<unsigned short> packed;
    Device<signed char> residual;
    Device<float> first, second;
    explicit Model(const Settings& config);
    void initialize();
    void clear_grad() { g.zero(); }
    float sequence(const Byte* tokens, bool train); // T+1 bytes, adds gradients on train
    void accumulate(const Byte* tokens);
    StepResult update(U64 step); // 1-based; gradients already scaled by 1/accum
    std::vector<float> predict(const Byte* context, int position);
    std::vector<std::pair<void*, size_t>> persistent() const;
};
} // namespace wish
