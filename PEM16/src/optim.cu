#include "optim.cuh"
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>
#include <string>

namespace wish {
namespace {
static_assert(sizeof(B) == 2 && sizeof(unsigned short) == 2);
constexpr int threads = 256;

// Counter-based rounding: no persistent RNG pool, no dependence on launch order.
// A different odd affine permutation per step, then a 32-bit avalanche mixer.
uint2 round_key(unsigned long long seed, unsigned long long step) {
    auto k = seed + step * 0x9e3779b97f4a7c15ULL;
    k = (k ^ (k >> 30)) * 0xbf58476d1ce4e5b9ULL;
    k = (k ^ (k >> 27)) * 0x94d049bb133111ebULL;
    k ^= k >> 31;
    return make_uint2(static_cast<unsigned>(k >> 32) | 1u, static_cast<unsigned>(k));
}

__device__ __forceinline__ unsigned mix(unsigned x) {
    x = (x ^ (x >> 16)) * 0x7feb352du;
    x = (x ^ (x >> 15)) * 0x846ca68bu;
    return x ^ (x >> 16);
}

// We round FP32 to sign + 8 exponent + 15 mantissa bits. Store the nearest
// BF16 and a signed *code* distance on that finer grid. This handles powers of
// two (unequal ULPs on either side) and subnormals without an extra scale.
__device__ __forceinline__ float restore(B w, signed char r) {
    const int raw = __bfloat16_as_ushort(w);
    const int mag = ((raw & 0x7fff) << 8) + ((raw & 0x8000) ? -int(r) : int(r));
    return __uint_as_float((unsigned(raw & 0x8000) << 16) | (unsigned(mag) << 8));
}

__device__ __forceinline__ void store(float x, unsigned rand_bits, B& w, signed char& r) {
    const unsigned bits = __float_as_uint(x);
    const int sign = int(bits >> 31);
    const unsigned mag = min(bits & 0x7fffffffu, 0x7f7f0000u);
    const int fine = int((mag + (rand_bits & 255u)) >> 8);
    // Ties toward +infinity keep the signed difference in [-128,127].
    const int base = (fine + 128 - sign) >> 8;
    const int delta = fine - (base << 8);
    r = static_cast<signed char>(sign ? -delta : delta);
    w = __ushort_as_bfloat16(static_cast<unsigned short>((sign << 15) | base));
}

// E5M3: 2^(E-30) * (1+M/8). Low 20 FP32 bits are the rounding probability.
// The caller clips the gradient norm to 1, within the maximum scale 3.75.
__device__ __forceinline__ unsigned encode_scale(float s, unsigned rand_bits) {
    const unsigned bits = __float_as_uint(s);
    const int rounded = int((bits + (rand_bits & 0xfffffu)) >> 20) - ((127 - 30) << 3);
    return unsigned(max(0, min(255, rounded)));
}

// Preserve BF16 clipping semantics without writing and rereading the gradient pool.
__device__ __forceinline__ float clipped(B g,float scale) {
    return __bfloat162float(__float2bfloat16_rn(__bfloat162float(g)*scale));
}

__global__ void pem_kernel(B* w, const B* g, unsigned short* state, signed char* residual,
                           int n, Opt opt, uint2 key, bool first) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const unsigned q = state[i];
    const int dir = int((q & 255u) ^ 128u) - 128;
    const float old_s = first ? 0.f : __uint_as_float((((127 - 30) << 3) + (q >> 8)) << 20);
    const float old_m = old_s * (float(dir) * (1.f / 127.f));
    const float dg = (1.f - opt.beta) * clipped(g[i],opt.grad_scale);
    const float m = fmaf(opt.beta, old_m, dg);
    const float s = fmaxf(fmaxf(opt.rho * old_s, opt.eps), fmaf(opt.beta, old_s, fabsf(dg)));
    const float d = fminf(1.f, fmaxf(-1.f, __fdividef(m, s)));

    // Update from the unquantized direction; round only the *next* state.
    const unsigned u = mix(key.x * unsigned(i) + key.y);
    const unsigned v = mix((key.x + 2u) * unsigned(i) + (key.y ^ 0x68bc21ebu));
    const float z = 127.f * d;
    const int lo = __float2int_rd(z);
    const int code = lo + (float(u >> 8) * 0x1p-24f < z - float(lo));
    state[i] = static_cast<unsigned short>((encode_scale(s, v) << 8) | (unsigned(code) & 255u));
    const float x = restore(w[i], residual[i]);
    store(fmaf(-opt.lr, fmaf(opt.decay, x, d), x), u, w[i], residual[i]);
}

__global__ void adam_kernel(B* w, const B* g, float* m, float* v, signed char* residual,
                            int n, Opt opt, uint2 key, float bc1, float bc2) {
    const int i = int(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    const float grad = clipped(g[i],opt.grad_scale);
    const float mt = fmaf(opt.beta, m[i], (1.f - opt.beta) * grad);
    const float vt = fmaf(opt.rho, v[i], (1.f - opt.rho) * grad * grad);
    m[i] = mt;
    v[i] = vt;
    const float d = (mt * bc1) / (sqrtf(vt * bc2) + opt.eps);
    const float x = restore(w[i], residual[i]);
    const unsigned u = mix(key.x * unsigned(i) + key.y);
    store(fmaf(-opt.lr, fmaf(opt.decay, x, d), x), u, w[i], residual[i]);
}

void validate(Opt o, int n, unsigned long long step) {
    if (n < 0 || !step || !(o.grad_scale>=0 && o.grad_scale<=1) || !(o.beta >= 0 && o.beta < 1 && o.rho >= 0 && o.rho < 1) ||
        !(o.eps > 0 && o.lr >= 0 && o.decay >= 0) || !std::isfinite(o.lr) ||
        !std::isfinite(o.decay) || !std::isfinite(o.eps))
        throw std::runtime_error("Invalid optimizer step, parameter count or hyperparameters");
}

void check_launch() {
    const auto err = cudaGetLastError();
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("optimizer launch: ") + cudaGetErrorString(err));
}
} // namespace

void pem(B* w, const B* g, unsigned short* state, signed char* residual, int n,
         Opt opt, unsigned long long seed, unsigned long long step, cudaStream_t stream) {
    validate(opt, n, step);
    if (!(opt.rho > opt.beta)) throw std::runtime_error("PEM requires rho > beta");
    if (!n) return;
    if (!w || !g || !state || !residual) throw std::runtime_error("Null PEM buffer");
    pem_kernel<<<1 + (n-1)/threads, threads, 0, stream>>>(w, g, state, residual, n, opt,
                                               round_key(seed, step), step == 1);
    check_launch();
}

void adam(B* w, const B* g, float* m, float* v, signed char* residual, int n,
          Opt opt, unsigned long long step, unsigned long long seed, cudaStream_t stream) {
    validate(opt, n, step);
    if (!n) return;
    if (!w || !g || !m || !v || !residual) throw std::runtime_error("Null AdamW buffer");
    const float bc1 = float(1.0 / (1.0 - std::pow(double(opt.beta), double(step))));
    const float bc2 = float(1.0 / (1.0 - std::pow(double(opt.rho), double(step))));
    adam_kernel<<<1 + (n-1)/threads, threads, 0, stream>>>(w, g, m, v, residual, n, opt,
                                                round_key(seed, step), bc1, bc2);
    check_launch();
}
} // namespace wish
