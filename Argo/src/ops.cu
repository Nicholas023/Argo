#include "ops.cuh"

#include <math_constants.h>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <string>

namespace wish {
namespace {
constexpr int threads = 256;
constexpr int warps = threads / 32;
constexpr int vocab = 256;
constexpr int max_tokens = 512;
constexpr float norm_eps = 1e-5f;

void require(bool ok, const char* op) {
    if (!ok) throw std::runtime_error(std::string(op) + ": invalid device pointer or shape");
}

void check_launch(const char* op) {
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}

bool shape(int rows, int cols) {
    return rows > 0 && cols > 0 && cols <= (INT_MAX - threads) / rows;
}

int blocks(int n) { return (n - 1) / threads + 1; }

template<bool Max>
__device__ __forceinline__ float combine(float x, float y) {
    return Max ? fmaxf(x, y) : x + y;
}

// One block per row. Each reduction in a kernel uses a distinct scratch array.
template<bool Max = false>
__device__ __forceinline__ float reduce_row(float x, float* scratch) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    for (int delta = 16; delta; delta /= 2)
        x = combine<Max>(x, __shfl_down_sync(0xffffffffu, x, delta));
    if (lane == 0) scratch[warp] = x;
    __syncthreads();
    // Fold the same eight partials in every warp to broadcast without a second barrier.
    x = lane < warps ? scratch[lane] : (Max ? -CUDART_INF_F : 0.f);
    for (int delta = warps / 2; delta; delta /= 2)
        x = combine<Max>(x, __shfl_down_sync(0xffffffffu, x, delta));
    return __shfl_sync(0xffffffffu, x, 0);
}

template<bool Backward>
__global__ void rms_kernel(const B* x, const B* dy, B* out, int cols, bool add_to_out) {
    __shared__ float square[warps];
    [[maybe_unused]] __shared__ float dot[warps];
    const int base = blockIdx.x * cols;
    float ss = 0.f;
    [[maybe_unused]] float sd = 0.f;
    for (int c = threadIdx.x; c < cols; c += threads) {
        const float a = __bfloat162float(x[base + c]);
        ss = fmaf(a, a, ss);
        if constexpr (Backward) sd = fmaf(a, __bfloat162float(dy[base + c]), sd);
    }
    const float inv = rsqrtf(reduce_row(ss, square) / cols + norm_eps);
    [[maybe_unused]] float projection = 0.f;
    if constexpr (Backward) projection = (reduce_row(sd, dot) / cols) * inv * inv;
    for (int c = threadIdx.x; c < cols; c += threads) {
        const int i = base + c;
        const float a = __bfloat162float(x[i]);
        float result = inv * a;
        if constexpr (Backward) {
            result = inv * fmaf(-a, projection, __bfloat162float(dy[i]));
            if (add_to_out) result += __bfloat162float(out[i]);
        }
        out[i] = __float2bfloat16_rn(result);
    }
}

template<bool Backward>
__global__ void gelu_kernel(const B* x, const B* dy, B* out, int n) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= n) return;
    const float a = __bfloat162float(x[i]);
    // erfc avoids cancellation for negative inputs. This is exact GELU, not tanh GELU.
    const float cdf = .5f * erfcf(-a * .7071067811865475f);
    float result = a * cdf;
    if constexpr (Backward) {
        const float pdf = .3989422804014327f * expf(-.5f * a * a);
        result = __bfloat162float(dy[i]) * fmaf(a, pdf, cdf);
    }
    out[i] = __float2bfloat16_rn(result);
}

__global__ void add_kernel(B* y, const B* x, int n) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i < n) y[i] = __float2bfloat16_rn(__bfloat162float(y[i]) + __bfloat162float(x[i]));
}

__global__ void embed_kernel(const B* weights, const B* pos, const unsigned char* ids,
                             B* out, int n, int cols) {
    const int i = blockIdx.x * threads + threadIdx.x;
    if (i >= n) return;
    const int t = i / cols;
    const int index = ids[t] * cols + (i - t * cols);
    out[i] = __float2bfloat16_rn(__bfloat162float(weights[index]) + __bfloat162float(pos[i]));
}

// One owner per vocabulary row. Bitsets retain repeated token positions in temporal
// order so that accumulation is deterministic, without BF16 atomic additions.
__global__ void embed_grad_kernel(const B* dy, const unsigned char* ids, B* dw, B* dp,
                                  int tokens, int cols) {
    __shared__ unsigned matches[max_tokens / 32];
    const int token = blockIdx.x, lane = threadIdx.x;
    for (int t = lane; t < max_tokens; t += threads) {
        const unsigned bits = __ballot_sync(0xffffffffu, t < tokens && ids[t] == token);
        if ((lane % 32) == 0) matches[t / 32] = bits;
    }
    __syncthreads();
    for (int c = lane; c < cols; c += threads) {
        const int i = token * cols + c;
        float sum = __bfloat162float(dw[i]);
        for (int group = 0; group < (tokens + 31) / 32; ++group) {
            for (unsigned mask = matches[group]; mask; mask &= mask - 1) {
                const int t = group * 32 + __ffs(mask) - 1;
                sum += __bfloat162float(dy[t * cols + c]);
            }
        }
        dw[i] = __float2bfloat16_rn(sum);
    }
    for (int t = token; t < tokens; t += vocab) {
        for (int c = lane; c < cols; c += threads) {
            const int i = t * cols + c;
            dp[i] = __float2bfloat16_rn(__bfloat162float(dp[i]) + __bfloat162float(dy[i]));
        }
    }
}

__global__ void ce_kernel(const B* logits, const unsigned char* targets, B* dlogits,
                          float* losses, float factor) {
    __shared__ float maxima[warps], sums[warps];
    static_assert(threads == vocab);
    const int row = blockIdx.x, c = threadIdx.x, i = row * vocab + c;
    const float score = __bfloat162float(logits[i]);
    const float peak = reduce_row<true>(score, maxima);
    const float ex = expf(score - peak);
    const int label = targets[row];
    const bool target = c == label;
    // When the correct class dominates, summing its 1 with the other probabilities
    // can erase the entire loss and target gradient. Keep that 1 separate.
    const bool leading = __bfloat162float(logits[row * vocab + label]) == peak;
    const float sum = reduce_row((leading && target) ? 0.f : ex, sums);
    const float denom = leading ? 1.f + sum : sum;
    if (target) losses[row] = leading ? log1pf(sum) : (peak - score) + logf(denom);
    if (dlogits) {
        const float grad = (leading && target) ? -sum / denom : ex / denom - float(target);
        dlogits[i] = __float2bfloat16_rn(factor * grad);
    }
}
}  // namespace

void rms(const B* x, B* y, int T, int C) {
    require(x && y && shape(T, C), "rms");
    rms_kernel<false><<<T, threads>>>(x, nullptr, y, C, false);
    check_launch("rms");
}

void rms_backward(const B* x, const B* dy, B* dx, int T, int C, bool add) {
    require(x && dy && dx && shape(T, C), "rms_backward");
    rms_kernel<true><<<T, threads>>>(x, dy, dx, C, add);
    check_launch("rms_backward");
}

void gelu(const B* x, B* y, int n) {
    require(x && y && n > 0, "gelu");
    gelu_kernel<false><<<blocks(n), threads>>>(x, nullptr, y, n);
    check_launch("gelu");
}

void gelu_backward(const B* x, const B* dy, B* dx, int n) {
    require(x && dy && dx && n > 0, "gelu_backward");
    gelu_kernel<true><<<blocks(n), threads>>>(x, dy, dx, n);
    check_launch("gelu_backward");
}

void add(B* y, const B* x, int n) {
    require(x && y && n > 0, "add");
    add_kernel<<<blocks(n), threads>>>(y, x, n);
    check_launch("add");
}

void embedding(const B* weights, const B* positions, const unsigned char* ids,
               B* out, int T, int C) {
    require(weights && positions && ids && out && T <= max_tokens && shape(T, C)
            && shape(vocab, C), "embedding");
    embed_kernel<<<blocks(T*C), threads>>>(weights, positions, ids, out, T*C, C);
    check_launch("embedding");
}

void embedding_backward(const B* dy, const unsigned char* ids, B* dw, B* dp,
                        int T, int C) {
    require(dy && ids && dw && dp && T <= max_tokens && shape(T, C)
            && shape(vocab, C), "embedding_backward");
    embed_grad_kernel<<<vocab, threads>>>(dy, ids, dw, dp, T, C);
    check_launch("embedding_backward");
}

void cross_entropy(const B* logits, const unsigned char* targets, B* dlogits,
                   float* losses, int T, float factor) {
    require(logits && targets && losses && shape(T, vocab), "cross_entropy");
    ce_kernel<<<T, threads>>>(logits, targets, dlogits, losses, factor);
    check_launch("cross_entropy");
}
}  // namespace wish
