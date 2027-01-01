#include "rotary.cuh"
#include "capabilities.hpp"

#include <math_constants.h>

#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace argo::rotary {
namespace {

using P = __nv_bfloat162;

constexpr int Width = caps::Vela::head_dim;
static_assert(Width == 2 * 32, "rotary uses one pair per warp lane");
constexpr int Pairs = Width / 2;
constexpr int Group = 16;   // tokens owned by one backward warp
constexpr int Warps = 8;    // warps per block in the QKV kernels
constexpr int LossThreads = 1024;

void require(bool ok, const char* op, const char* what) {
    if (!ok) throw std::invalid_argument(std::string(op) + ": " + what);
}

void check_launch(const char* op) {
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}

void check_shape(const char* op, int n, int t, int h, int g, int d) {
    require(n > 0 && t > 0 && h > 0 && g > 0 && d == Width, op,
            "require n,t,h,g > 0 and d == 64");
    require(h % g == 0, op, "require g divides h");
    const long long heads = (long long)h + 2LL * g;
    require((long long)n * heads <= INT_MAX, op, "shape exceeds index range");
    const long long groups = ((long long)n + Group - 1) / Group;
    require(groups * ((long long)h + g) <= INT_MAX - Warps, op,
            "shape exceeds index range");
}

bool aligned4(const void* p) {
    return (reinterpret_cast<std::uintptr_t>(p) & 3u) == 0;
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, mask);
    return v;
}

template<bool Max>
__device__ __forceinline__ float block_reduce(float v, float* sm) {
    constexpr int Count = LossThreads / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        const float a = __shfl_xor_sync(0xffffffffu, v, mask);
        if constexpr (Max) v = fmaxf(v, a);
        else v += a;
    }
    if (lane == 0) sm[warp] = v;
    __syncthreads();
    if (warp == 0) {
        float r = lane < Count ? sm[lane] : (Max ? -CUDART_INF_F : 0.f);
        #pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float a = __shfl_xor_sync(0xffffffffu, r, mask);
            if constexpr (Max) r = fmaxf(r, a);
            else r += a;
        }
        if (lane == 0) sm[0] = r;
    }
    __syncthreads();
    const float r = sm[0];
    __syncthreads();
    return r;
}

// Preserve the BF16 rounding points of the eager QK-Norm and RoPE reference.
template<bool Back>
__device__ __forceinline__ P rotate(P x, B c, B s) {
    const P a = __hmul2(x, P(c, c));
    const P b = __hmul2(P(x.y, x.x), P(s, s));
    if constexpr (Back) return P(__hadd(a.x, b.x), __hsub(a.y, b.y));
    return P(__hsub(a.x, b.x), __hadd(a.y, b.y));
}

template<bool Aligned>
__device__ __forceinline__ P load2(const B* p) {
    if constexpr (Aligned) return *reinterpret_cast<const P*>(p);
    else return P(p[0], p[1]);
}

template<bool Aligned>
__device__ __forceinline__ void store2(B* p, P v) {
    if constexpr (Aligned) *reinterpret_cast<P*>(p) = v;
    else { p[0] = v.x; p[1] = v.y; }
}

// One warp per (token, head) pair. Q and K get RMSNorm + RoPE, V is copied.
template<bool Aligned>
__global__ void forward_kernel(const B* packed, const B* qw, const B* kw,
                               const B* cos, const B* sin, B* q, B* k, B* v,
                               int n, int t, int h, int g, float eps) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int task = blockIdx.x * Warps + warp;
    const int heads = h + 2 * g;
    if (task >= n * heads) return;
    const int row = task / heads, slot = task - row * heads;
    if (slot >= h + g) {
        const int vh = slot - h - g;
        const size_t src = ((size_t)row * heads + slot) * Width + 2 * lane;
        const size_t dst = ((size_t)row * g + vh) * Width + 2 * lane;
        store2<Aligned>(v + dst, load2<Aligned>(packed + src));
        return;
    }
    const bool key = slot >= h;
    const int head = key ? slot - h : slot;
    const size_t src = ((size_t)row * heads + slot) * Width + 2 * lane;
    const float2 a = __bfloat1622float2(load2<Aligned>(packed + src));
    const float2 w = __bfloat1622float2(load2<Aligned>((key ? kw : qw) + 2 * lane));
    const float r = rsqrtf(warp_sum(a.x * a.x + a.y * a.y) * (1.f / Width) + eps);
    const P u = __floats2bfloat162_rn(a.x * r * w.x, a.y * r * w.y);
    const size_t c = (size_t)(row % t) * Pairs + lane;
    const P y = rotate<false>(u, cos[c], sin[c]);
    const size_t z = ((size_t)row * (key ? g : h) + head) * Width + 2 * lane;
    store2<Aligned>((key ? k : q) + z, y);
}

// One warp owns Group consecutive tokens of one Q or K head. Partial sums are
// planar per task: [x lanes, y lanes] so scratch needs no alignment beyond float.
template<bool Aligned>
__global__ void backward_kernel(const B* packed, const B* qw, const B* kw,
                                const B* cos, const B* sin,
                                const B* dq, const B* dk, const B* dv,
                                B* dx, float* partial,
                                int n, int t, int h, int g, float eps) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int ktotal = h + g;
    const int groups = (n + Group - 1) / Group;
    const int task = blockIdx.x * Warps + warp;
    if (task >= groups * ktotal) return;
    const int gg = task / ktotal, j = task - gg * ktotal;
    const bool key = j >= h;
    const int head = key ? j - h : j;
    const float2 w = __bfloat1622float2(load2<Aligned>((key ? kw : qw) + 2 * lane));
    float wx = 0.f, wy = 0.f;
    const int heads = h + 2 * g;
    const int begin = gg * Group;
    const int end = begin + Group < n ? begin + Group : n;
    for (int row = begin; row < end; ++row) {
        const size_t src = ((size_t)row * heads + j) * Width + 2 * lane;
        const float2 a0 = __bfloat1622float2(load2<Aligned>(packed + src));
        const size_t z = ((size_t)row * (key ? g : h) + head) * Width + 2 * lane;
        const size_t c = (size_t)(row % t) * Pairs + lane;
        const float2 gr = __bfloat1622float2(
            rotate<true>(load2<Aligned>((key ? dk : dq) + z), cos[c], sin[c]));
        const float r = rsqrtf(warp_sum(a0.x * a0.x + a0.y * a0.y) * (1.f / Width) + eps);
        const float ax = a0.x * r, ay = a0.y * r;
        wx += gr.x * ax;
        wy += gr.y * ay;
        const float gx = gr.x * w.x, gy = gr.y * w.y;
        const float dot = warp_sum(ax * gx + ay * gy) * (1.f / Width);
        store2<Aligned>(dx + src,
                        __floats2bfloat162_rn((gx - ax * dot) * r, (gy - ay * dot) * r));
        if (key) {
            const size_t vi = ((size_t)row * g + head) * Width + 2 * lane;
            const size_t vo = ((size_t)row * heads + h + g + head) * Width + 2 * lane;
            store2<Aligned>(dx + vo, load2<Aligned>(dv + vi));
        }
    }
    float* part = partial + (size_t)task * Width;
    part[lane] = wx;
    part[Pairs + lane] = wy;
}

// Block 0 reduces Q head partials, block 1 reduces K head partials.
template<bool Aligned>
__global__ void finish_kernel(const float* partial, B* dqw, B* dkw,
                              int groups, int h, int g, bool accumulate) {
    __shared__ float sx[Warps][Pairs];
    __shared__ float sy[Warps][Pairs];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const bool key = blockIdx.x != 0;
    const int heads = key ? g : h, offset = key ? h : 0, ktotal = h + g;
    const int total = groups * heads;
    float ax = 0.f, ay = 0.f;
    for (int i = warp; i < total; i += Warps) {
        const int gg = i / heads, hd = i - gg * heads;
        const float* p = partial + ((size_t)gg * ktotal + hd + offset) * Width;
        ax += p[lane];
        ay += p[Pairs + lane];
    }
    sx[warp][lane] = ax;
    sy[warp][lane] = ay;
    __syncthreads();
    if (warp == 0) {
        ax = sx[0][lane];
        ay = sy[0][lane];
        #pragma unroll
        for (int k = 1; k < Warps; ++k) {
            ax += sx[k][lane];
            ay += sy[k][lane];
        }
        B* dw = key ? dkw : dqw;
        if (accumulate) {
            const float2 old = __bfloat1622float2(load2<Aligned>(dw + 2 * lane));
            ax += old.x;
            ay += old.y;
        }
        store2<Aligned>(dw + 2 * lane, __floats2bfloat162_rn(ax, ay));
    }
}

// One CTA per row; the private logits row is overwritten only after all reads.
template<int Items>
__global__ void __launch_bounds__(LossThreads, 1)
nll_cached_kernel(B* logits, const uint16_t* labels, float* losses,
                  int vocab, float scale) {
    __shared__ float sm[LossThreads / 32];
    const int tid = threadIdx.x;
    B* row = logits + (size_t)blockIdx.x * vocab;
    const int label = labels[blockIdx.x];
    const float target = label < vocab ? __bfloat162float(row[label])
                                       : __int_as_float(0x7fc00000);
    float z[Items];
    float m = -CUDART_INF_F;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = tid + j * LossThreads;
        z[j] = i < vocab ? __bfloat162float(row[i]) : -CUDART_INF_F;
        m = fmaxf(m, z[j]);
    }
    m = block_reduce<true>(m, sm);
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = tid + j * LossThreads;
        z[j] = i < vocab ? expf(z[j] - m) : 0.f;
        sum += z[j];
    }
    sum = block_reduce<false>(sum, sm);
    if (tid == 0) losses[blockIdx.x] = (m - target) + logf(sum);
    const float inv = 1.f / sum;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = tid + j * LossThreads;
        if (i < vocab)
            row[i] = __float2bfloat16_rn((z[j] * inv - (i == label ? 1.f : 0.f)) * scale);
    }
}

// Large-vocabulary fallback: same reduction order without a register cache.
__global__ void __launch_bounds__(LossThreads, 1)
nll_long_kernel(B* logits, const uint16_t* labels, float* losses,
                int vocab, float scale) {
    __shared__ float sm[LossThreads / 32];
    const int tid = threadIdx.x;
    B* row = logits + (size_t)blockIdx.x * vocab;
    const int label = labels[blockIdx.x];
    const float target = label < vocab ? __bfloat162float(row[label])
                                       : __int_as_float(0x7fc00000);
    float m = -CUDART_INF_F;
    for (int i = tid; i < vocab; i += LossThreads)
        m = fmaxf(m, __bfloat162float(row[i]));
    m = block_reduce<true>(m, sm);
    float sum = 0.f;
    for (int i = tid; i < vocab; i += LossThreads)
        sum += expf(__bfloat162float(row[i]) - m);
    sum = block_reduce<false>(sum, sm);
    if (tid == 0) losses[blockIdx.x] = (m - target) + logf(sum);
    const float inv = 1.f / sum;
    for (int i = tid; i < vocab; i += LossThreads) {
        const float p = expf(__bfloat162float(row[i]) - m) * inv
                        - (i == label ? 1.f : 0.f);
        row[i] = __float2bfloat16_rn(p * scale);
    }
}

// Weighted counterparts of the two loss kernels. They keep the original
// reduction order, cache layout and BF16 write points; only the per-row
// signed gradient coefficient and the raw (unweighted) loss differ.
template<int Items>
__global__ void __launch_bounds__(LossThreads, 1)
weighted_nll_cached_kernel(B* logits, const uint16_t* labels,
                           const float* coefficients, float* losses, int vocab) {
    __shared__ float sm[LossThreads / 32];
    const int tid = threadIdx.x;
    B* row = logits + (size_t)blockIdx.x * vocab;
    const float scale = coefficients[blockIdx.x];
    const int label = labels[blockIdx.x];
    const float target = label < vocab ? __bfloat162float(row[label])
                                       : __int_as_float(0x7fc00000);
    float z[Items];
    float m = -CUDART_INF_F;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = tid + j * LossThreads;
        z[j] = i < vocab ? __bfloat162float(row[i]) : -CUDART_INF_F;
        m = fmaxf(m, z[j]);
    }
    m = block_reduce<true>(m, sm);
    float sum = 0.f;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = tid + j * LossThreads;
        z[j] = i < vocab ? expf(z[j] - m) : 0.f;
        sum += z[j];
    }
    sum = block_reduce<false>(sum, sm);
    if (tid == 0) losses[blockIdx.x] = (m - target) + logf(sum);
    const float inv = 1.f / sum;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int i = tid + j * LossThreads;
        if (i < vocab)
            row[i] = __float2bfloat16_rn((z[j] * inv - (i == label ? 1.f : 0.f)) * scale);
    }
}

// Weighted large-vocabulary fallback: same reduction order without a cache.
__global__ void __launch_bounds__(LossThreads, 1)
weighted_nll_long_kernel(B* logits, const uint16_t* labels,
                         const float* coefficients, float* losses, int vocab) {
    __shared__ float sm[LossThreads / 32];
    const int tid = threadIdx.x;
    B* row = logits + (size_t)blockIdx.x * vocab;
    const float scale = coefficients[blockIdx.x];
    const int label = labels[blockIdx.x];
    const float target = label < vocab ? __bfloat162float(row[label])
                                       : __int_as_float(0x7fc00000);
    float m = -CUDART_INF_F;
    for (int i = tid; i < vocab; i += LossThreads)
        m = fmaxf(m, __bfloat162float(row[i]));
    m = block_reduce<true>(m, sm);
    float sum = 0.f;
    for (int i = tid; i < vocab; i += LossThreads)
        sum += expf(__bfloat162float(row[i]) - m);
    sum = block_reduce<false>(sum, sm);
    if (tid == 0) losses[blockIdx.x] = (m - target) + logf(sum);
    const float inv = 1.f / sum;
    for (int i = tid; i < vocab; i += LossThreads) {
        const float p = expf(__bfloat162float(row[i]) - m) * inv
                        - (i == label ? 1.f : 0.f);
        row[i] = __float2bfloat16_rn(p * scale);
    }
}

// Full-vocabulary, one block per physical position. Do not overwrite a BF16
// logit until the three normalizers and the original target have been read.
__global__ void __launch_bounds__(LossThreads,1)
distill_kernel(B* data,const float* teacher,const uint16_t* labels,const float* coeff,
               float* losses,int vocab,float temp,float lambda) {
    __shared__ float sm[LossThreads/32];
    int tid=threadIdx.x, r=blockIdx.x;
    B* s=data+size_t(r)*vocab; const float* t=teacher+size_t(r)*vocab;
    int y=labels[r]; float scale=coeff[r];
    float target=y<vocab ? __bfloat162float(s[y]) : CUDART_NAN_F;
    float a=-CUDART_INF_F,b=-CUDART_INF_F;
    for(int j=tid;j<vocab;j+=LossThreads) {
        a=fmaxf(a,__bfloat162float(s[j])); b=fmaxf(b,t[j]);
    }
    a=block_reduce<true>(a,sm); b=block_reduce<true>(b,sm);
    float hard=0.f,qsum=0.f,psum=0.f;
    for(int j=tid;j<vocab;j+=LossThreads) {
        float x=__bfloat162float(s[j])-a;
        hard+=expf(x); qsum+=expf(x/temp); psum+=expf((t[j]-b)/temp);
    }
    hard=block_reduce<false>(hard,sm);
    qsum=block_reduce<false>(qsum,sm); psum=block_reduce<false>(psum,sm);
    float lq=logf(qsum),lp=logf(psum),kl=0.f;
    for(int j=tid;j<vocab;j+=LossThreads) {
        float x=__bfloat162float(s[j])-a, logq=x/temp-lq, logp=(t[j]-b)/temp-lp;
        float p=expf(logp),q=expf(logq),d=logq-logp;
        // Generalized KL: sum(q-p)=0, avoid cancellation near identical logits.
        kl+=fabsf(d)<.25f ? p*(expm1f(d)-d) : (q-p)-p*d;
        float g=(1.f-lambda)*(expf(x)/hard-float(j==y))+lambda*temp*(q-p);
        s[j]=__float2bfloat16_rn(scale*g);
    }
    kl=block_reduce<false>(kl,sm);
    if(!tid) losses[r]=(1.f-lambda)*((a-target)+logf(hard))+lambda*temp*temp*kl;
}

}  // namespace

void distill(B* logits,const float* teacher,const uint16_t* labels,const float* coefficients,
             float* losses,int rows,int vocab,float temperature,float lambda,cudaStream_t stream) {
    require(logits && teacher && labels && coefficients && losses && rows>0 && caps::valid_vocab(vocab),
            "distill","bad buffers or shape");
    require(temperature>=.01f && temperature<=100.f && lambda>=0.f && lambda<=1.f,"distill","bad hyperparameters");
    if(!lambda) {weighted_nll(logits,labels,coefficients,losses,rows,vocab,stream); return;}
    distill_kernel<<<rows,LossThreads,0,stream>>>(logits,teacher,labels,coefficients,losses,vocab,temperature,lambda);
    check_launch("distill");
}

void forward(const B* packed, const B* qw, const B* kw, const B* cos, const B* sin,
             B* q, B* k, B* v, int n, int t, int h, int g, int d, float eps,
             cudaStream_t stream) {
    require(packed && qw && kw && cos && sin && q && k && v, "rotary forward",
            "missing buffer");
    check_shape("rotary forward", n, t, h, g, d);
    const bool aligned = aligned4(packed) && aligned4(qw) && aligned4(kw) &&
        aligned4(cos) && aligned4(sin) && aligned4(q) && aligned4(k) && aligned4(v);
    const long long tasks = (long long)n * (h + 2 * g);
    const int blocks = int((tasks + Warps - 1) / Warps);
    if (aligned)
        forward_kernel<true><<<blocks, Warps * 32, 0, stream>>>(packed, qw, kw, cos, sin,
                                                                q, k, v, n, t, h, g, eps);
    else
        forward_kernel<false><<<blocks, Warps * 32, 0, stream>>>(packed, qw, kw, cos, sin,
                                                                 q, k, v, n, t, h, g, eps);
    check_launch("rotary forward");
}

void backward(const B* packed, const B* qw, const B* kw, const B* cos, const B* sin,
              const B* dq, const B* dk, const B* dv, B* dx, B* dqw, B* dkw,
              float* scratch, int n, int t, int h, int g, int d, float eps,
              bool accumulate, cudaStream_t stream) {
    require(packed && qw && kw && cos && sin && dq && dk && dv && dx && dqw && dkw &&
                scratch, "rotary backward", "missing buffer");
    check_shape("rotary backward", n, t, h, g, d);
    const bool aligned = aligned4(packed) && aligned4(qw) && aligned4(kw) &&
        aligned4(cos) && aligned4(sin) && aligned4(dq) && aligned4(dk) && aligned4(dv) &&
        aligned4(dx) && aligned4(dqw) && aligned4(dkw);
    const int groups = (n + Group - 1) / Group;
    const long long tasks = (long long)groups * (h + g);
    const int blocks = int((tasks + Warps - 1) / Warps);
    if (aligned) {
        backward_kernel<true><<<blocks, Warps * 32, 0, stream>>>(packed, qw, kw, cos, sin,
                                                                 dq, dk, dv, dx, scratch, n, t,
                                                                 h, g, eps);
        check_launch("rotary backward data");
        finish_kernel<true><<<2, Warps * 32, 0, stream>>>(scratch, dqw, dkw, groups, h, g,
                                                          accumulate);
    } else {
        backward_kernel<false><<<blocks, Warps * 32, 0, stream>>>(packed, qw, kw, cos, sin,
                                                                  dq, dk, dv, dx, scratch, n, t,
                                                                  h, g, eps);
        check_launch("rotary backward data");
        finish_kernel<false><<<2, Warps * 32, 0, stream>>>(scratch, dqw, dkw, groups, h, g,
                                                           accumulate);
    }
    check_launch("rotary backward finish");
}

size_t partial_count(int n, int h, int g, int d) {
    require(n >= 0, "rotary partial_count", "require n >= 0");
    require(h > 0 && g > 0 && d == Width, "rotary partial_count",
            "require h,g > 0 and d == 64");
    require(h % g == 0, "rotary partial_count", "require g divides h");
    if (n == 0) return 0;
    const size_t groups = ((size_t)n + Group - 1) / Group;
    return groups * ((size_t)h + g) * Width;
}

void nll(B* logits, const uint16_t* labels, float* losses, int rows, int vocab,
         float grad_scale, cudaStream_t stream) {
    require(logits && labels && losses, "rotary nll", "missing buffer");
    require(rows > 0, "rotary nll", "require rows > 0");
    require(caps::valid_vocab(vocab), "rotary nll",
            "require vocab multiple of 8 in [8, 65536]");
    const int items = (vocab + LossThreads - 1) / LossThreads;
    if (items <= 4)
        nll_cached_kernel<4><<<rows, LossThreads, 0, stream>>>(logits, labels, losses, vocab,
                                                              grad_scale);
    else if (items <= 8)
        nll_cached_kernel<8><<<rows, LossThreads, 0, stream>>>(logits, labels, losses, vocab,
                                                              grad_scale);
    else if (items <= 16)
        nll_cached_kernel<16><<<rows, LossThreads, 0, stream>>>(logits, labels, losses, vocab,
                                                               grad_scale);
    else if (items <= 32)
        nll_cached_kernel<32><<<rows, LossThreads, 0, stream>>>(logits, labels, losses, vocab,
                                                               grad_scale);
    else if (items <= 36)
        nll_cached_kernel<36><<<rows, LossThreads, 0, stream>>>(logits, labels, losses, vocab,
                                                               grad_scale);
    else
        nll_long_kernel<<<rows, LossThreads, 0, stream>>>(logits, labels, losses, vocab,
                                                         grad_scale);
    check_launch("rotary nll");
}

void weighted_nll(B* logits, const uint16_t* labels, const float* coefficients,
                  float* losses, int rows, int vocab, cudaStream_t stream) {
    require(logits && labels && coefficients && losses, "rotary weighted_nll",
            "missing buffer");
    require(rows > 0, "rotary weighted_nll", "require rows > 0");
    require(caps::valid_vocab(vocab), "rotary weighted_nll",
            "require vocab multiple of 8 in [8, 65536]");
    const int items = (vocab + LossThreads - 1) / LossThreads;
    if (items <= 4)
        weighted_nll_cached_kernel<4><<<rows, LossThreads, 0, stream>>>(
            logits, labels, coefficients, losses, vocab);
    else if (items <= 8)
        weighted_nll_cached_kernel<8><<<rows, LossThreads, 0, stream>>>(
            logits, labels, coefficients, losses, vocab);
    else if (items <= 16)
        weighted_nll_cached_kernel<16><<<rows, LossThreads, 0, stream>>>(
            logits, labels, coefficients, losses, vocab);
    else if (items <= 32)
        weighted_nll_cached_kernel<32><<<rows, LossThreads, 0, stream>>>(
            logits, labels, coefficients, losses, vocab);
    else if (items <= 36)
        weighted_nll_cached_kernel<36><<<rows, LossThreads, 0, stream>>>(
            logits, labels, coefficients, losses, vocab);
    else
        weighted_nll_long_kernel<<<rows, LossThreads, 0, stream>>>(
            logits, labels, coefficients, losses, vocab);
    check_launch("rotary weighted_nll");
}

}  // namespace argo::rotary
