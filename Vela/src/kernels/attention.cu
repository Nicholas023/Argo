#include "../core/forward_launch.cuh"
#include "../primitives/tile.cuh"
#include <stdexcept>
#include <string>

namespace vela {
namespace {
using namespace tile;
constexpr float Scale = 0.125f;
static_assert(Rows % Cols == 0, "The causal tile boundary must align to a column block");

__device__ __forceinline__ void prefetch(Shared& sm, const B* x, const B* y, int stride, int start, int t) {
    stage(sm.left, x, stride, start, t);
    stage(sm.right, y, stride, start, t);
    asm volatile("cp.async.commit_group;" ::: "memory");
}

__device__ __forceinline__ void ready() {
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
}

// Each quad maintains two independently normalized rows. The denominator is
// FP32; only the numerator weights are rounded to BF16 for the product with V.
template<bool Mask>
__device__ __forceinline__ void online(Scores& s, Output& o, int row, int col,
                                       float (&peak)[2], float (&sum)[2]) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        float m = peak[i];
        #pragma unroll
        for (int n = 0; n < Cols/8; ++n) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float& w = s.n[n].x[i*2+j];
                w = (!Mask || col + n*8 + col8() + j <= row + 8*i) ? w*Scale : -CUDART_INF_F;
                m = fmaxf(m, w);
            }
        }
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        const float rescale = __expf(peak[i] - m);
        float z = 0.f;
        #pragma unroll
        for (int n = 0; n < Cols/8; ++n) {
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float& w = s.n[n].x[i*2+j];
                w = __expf(w - m);
                z += w;
            }
        }
        z += __shfl_xor_sync(0xffffffffu, z, 1);
        z += __shfl_xor_sync(0xffffffffu, z, 2);
        sum[i] = sum[i] * rescale + z;
        peak[i] = m;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            o.d[d].x[2*i] *= rescale;
            o.d[d].x[2*i+1] *= rescale;
        }
    }
}

// Off-diagonal tiles have no future positions and cannot contain row zero.
template<bool Mask>
__device__ __forceinline__ void score_grad(Scores& s, const Scores& dp, int r, int col,
        const float (&lse)[2], const float (&bias)[2]) {
    #pragma unroll
    for (int n = 0; n < Cols/8; ++n) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float& score = s.n[n].x[i];
            const int key = col + n*8 + col8() + i%2;
            const float p = (!Mask || key <= r + (i/2)*8) ? __expf(score*Scale - lse[i/2]) : 0.f;
            // A singleton softmax is constant, even when the two dot
            // products round differently in the two reductions.
            score = (Mask && r + (i/2)*8 == 0) ? 0.f : p * (dp.n[n].x[i] - bias[i/2]);
        }
    }
}

// delta_i = dot(O_i, dO_i). Each warp reduces in the same fixed order.
__global__ void row_delta(const B* o, const B* grad, float* delta, int rows) {
    const int r = blockIdx.x * (Threads/32) + threadIdx.x/32;
    if (r >= rows) return;
    const int ix = r*D + lane();
    float x = __bfloat162float(o[ix]) * __bfloat162float(grad[ix])
            + __bfloat162float(o[ix+32]) * __bfloat162float(grad[ix+32]);
    #pragma unroll
    for (int i = 16; i; i >>= 1) x += __shfl_down_sync(0xffffffffu, x, i);
    if (lane() == 0) delta[r] = x;
}

// Own 64 query rows. Traverse only past and diagonal K/V tiles. The barrier
// at ready() also releases the previous buffer for the next async load.
template<bool Grad>
__global__ void query_rows(AttentionConfig c, const B* q, const B* k, const B* v,
                           B* dst, float* out_lse, const B* grad, const float* saved_lse,
                           const float* delta) {
    __shared__ Shared buffers[2];
    const int t = c.sequence_length, h = c.query_heads, g = c.kv_heads;
    const int qh = blockIdx.y, b = blockIdx.z;
    const int base = blockIdx.x * Rows, stop = min(t, base + Rows);
    const int r = base + (threadIdx.x/32)*16 + row8();
    const int qi = b*t*h + qh, kv = (b*t*g + qh/(h/g))*D;
    const Matrix queries = hold(q + qi*D, h*D, r, t);
    [[maybe_unused]] Matrix upstream;
    [[maybe_unused]] float lse[2], bias[2];
    if constexpr (Grad) {
        upstream = hold(grad + qi*D, h*D, r, t);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = qi + (r + i*8)*h;
            lse[i] = r + i*8 < t ? saved_lse[idx] : 0.f;
            bias[i] = r + i*8 < t ? delta[idx] : 0.f;
        }
    }
    Output out{};
    [[maybe_unused]] float peak[2] = {-CUDART_INF_F, -CUDART_INF_F}, sum[2] = {};
    prefetch(buffers[0], k + kv, v + kv, g*D, 0, t);
    for (int col = 0; col < stop; col += Cols) {
        const int id = (col/Cols) & 1;
        const Shared& sm = buffers[id];
        ready();
        if (col + Cols < stop) prefetch(buffers[1-id], k + kv, v + kv, g*D, col + Cols, t);
        Scores s = dot(queries, sm.left);
        if constexpr (Grad) {
            const Scores dp = dot(upstream, sm.right);
            if (col < base) score_grad<false>(s, dp, r, col, lse, bias);
            else score_grad<true>(s, dp, r, col, lse, bias);
            product(out, s, sm.left);
        } else {
            if (col < base) online<false>(s, out, r, col, peak, sum);
            else online<true>(s, out, r, col, peak, sum);
            product(out, s, sm.right);
        }
    }
    if constexpr (Grad) {
        store(dst + qi*D, h*D, r, t, out, Scale, Scale);
    } else {
        store(dst + qi*D, h*D, r, t, out, 1.f/sum[0], 1.f/sum[1]);
        if (col8() == 0) {
            if (r < t) out_lse[qi + r*h] = peak[0] + logf(sum[0]);
            if (r+8 < t) out_lse[qi + (r+8)*h] = peak[1] + logf(sum[1]);
        }
    }
}

// Work in transposed score space: K * Q^T and V * dO^T. One block owns
// all gradients for a KV tile, including all query heads in its group.
__global__ void kv_rows(AttentionConfig c, BackwardArgs a) {
    __shared__ Shared buffers[2];
    const int t = c.sequence_length, h = c.query_heads, g = c.kv_heads;
    const int group = h/g, head = blockIdx.y, b = blockIdx.z;
    const int start = blockIdx.x * Rows, r = start + threadIdx.x/32*16 + row8();
    const int kv = (b*t*g + head)*D;
    const Matrix keys = hold(a.k + kv, g*D, r, t);
    const Matrix values = hold(a.v + kv, g*D, r, t);
    const float* delta = static_cast<const float*>(a.workspace);
    Output dk{}, dv{};
    for (int sub = 0; sub < group; ++sub) {
        const int qi = b*t*h + head*group + sub;
        const B* q = a.q + qi*D;
        const B* grad = a.grad_output + qi*D;
        if (sub) __syncthreads();
        prefetch(buffers[0], q, grad, h*D, start, t);
        for (int col = start; col < t; col += Cols) {
            const int id = ((col-start)/Cols) & 1;
            Shared& sm = buffers[id];
            if (threadIdx.x < Cols) {
                const int token = col + threadIdx.x, idx = qi + token*h;
                sm.lse[threadIdx.x] = token < t ? a.lse[idx] : 0.f;
                sm.delta[threadIdx.x] = token < t ? delta[idx] : 0.f;
            }
            ready();
            if (col + Cols < t) prefetch(buffers[1-id], q, grad, h*D, col + Cols, t);
            Scores p = dot(keys, sm.left);
            Scores ds = dot(values, sm.right);
            #pragma unroll
            for (int n = 0; n < Cols/8; ++n) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int j = n*8 + col8() + i%2;
                    const int token = col + j;
                    float& w = p.n[n].x[i];
                    w = token < t && token >= r + (i/2)*8 ? __expf(w*Scale - sm.lse[j]) : 0.f;
                    ds.n[n].x[i] = token == 0 ? 0.f : w * (ds.n[n].x[i] - sm.delta[j]);
                }
            }
            product(dk, ds, sm.left);
            product(dv, p, sm.right);
        }
    }
    store(a.grad_k + kv, g*D, r, t, dk, Scale, Scale);
    store(a.grad_v + kv, g*D, r, t, dv, 1.f, 1.f);
}

void checked(const char* name) {
    const auto e = cudaGetLastError();
    if (e != cudaSuccess) throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(e));
}
} // namespace

void launch_forward(const AttentionConfig& c, const ForwardArgs& a) {
    const dim3 grid((c.sequence_length + Rows - 1)/Rows, c.query_heads, c.batch_size);
    query_rows<false><<<grid, Threads, 0, a.stream>>>(c, a.q, a.k, a.v, a.output, a.lse,
                                                     nullptr, nullptr, nullptr);
    checked("Vela forward");
}

void launch_backward(const AttentionConfig& c, const BackwardArgs& a) {
    const int count = c.batch_size * c.sequence_length * c.query_heads;
    const int blocks = (c.sequence_length + Rows - 1)/Rows;
    auto delta = static_cast<float*>(a.workspace);
    row_delta<<<(count+3)/4, Threads, 0, a.stream>>>(a.output, a.grad_output, delta, count);
    checked("Vela delta");
    const dim3 q_grid(blocks, c.query_heads, c.batch_size);
    query_rows<true><<<q_grid, Threads, 0, a.stream>>>(c, a.q, a.k, a.v, a.grad_q, nullptr,
                                                     a.grad_output, a.lse, delta);
    checked("Vela dQ");
    const dim3 kv_grid(blocks, c.kv_heads, c.batch_size);
    kv_rows<<<kv_grid, Threads, 0, a.stream>>>(c, a);
    checked("Vela dKV");
}
} // namespace vela
