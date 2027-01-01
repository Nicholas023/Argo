#include "layers.cuh"
#include "capabilities.hpp"

#include <cmath>
#include <stdexcept>
#include <string>

namespace argo::layers {
namespace {

constexpr int kThreads = 256;
constexpr int kWarps = kThreads / 32;
constexpr int kGradBlocks = 4096;

[[noreturn]] void fail(const char* op, const char* message) {
    throw std::invalid_argument(std::string(op) + ": " + message);
}

void require(bool ok, const char* op, const char* message) {
    if (!ok) fail(op, message);
}

void check_launch(const char* op) {
    const cudaError_t status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(status));
}

bool valid_rows(int n) { return n >= 1 && n <= caps::row_limit; }

bool valid_width(int c) {
    return c > 0 && c <= caps::width_limit && c % 32 == 0;
}

bool valid_eps(float eps) { return std::isfinite(eps) && eps >= 0.f; }

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int delta = 16; delta > 0; delta >>= 1)
        v += __shfl_down_sync(0xffffffffu, v, delta);
    return v;
}

// Requires blockDim.x == kThreads.
__device__ __forceinline__ void block_sum_pair(float& a, float& b, float* sa, float* sb) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    a = warp_sum(a);
    b = warp_sum(b);
    if (lane == 0) {
        sa[warp] = a;
        sb[warp] = b;
    }
    __syncthreads();
    if (warp == 0) {
        a = lane < kWarps ? sa[lane] : 0.f;
        b = lane < kWarps ? sb[lane] : 0.f;
        a = warp_sum(a);
        b = warp_sum(b);
        if (lane == 0) {
            sa[0] = a;
            sb[0] = b;
        }
    }
    __syncthreads();
    a = sa[0];
    b = sb[0];
    __syncthreads();
}

__global__ __launch_bounds__(kThreads) void rms_kernel(const B* x, const B* w, B* y,
                                                        int c, float eps) {
    __shared__ float sa[kWarps], sb[kWarps];
    const int row = blockIdx.x;
    const int64_t base = int64_t(row) * c;
    float ss = 0.f;
    for (int col = threadIdx.x; col < c; col += kThreads) {
        const float v = __bfloat162float(x[base + col]);
        ss = fmaf(v, v, ss);
    }
    float unused = 0.f;
    block_sum_pair(ss, unused, sa, sb);
    const float inv = rsqrtf(ss / float(c) + eps);
    for (int col = threadIdx.x; col < c; col += kThreads) {
        const float v = __bfloat162float(x[base + col]);
        const float weight = __bfloat162float(w[col]);
        y[base + col] = __float2bfloat16_rn((v * inv) * weight);
    }
}

__global__ __launch_bounds__(kThreads) void rms_back_kernel(const B* x, const B* w,
                                                              const B* dy, B* dx,
                                                              float* partial, int c,
                                                              float eps) {
    __shared__ float sa[kWarps], sb[kWarps];
    const int row = blockIdx.x;
    const int64_t base = int64_t(row) * c;
    float ss = 0.f, dot = 0.f;
    for (int col = threadIdx.x; col < c; col += kThreads) {
        const float xv = __bfloat162float(x[base + col]);
        const float gv = __bfloat162float(dy[base + col]);
        const float wv = __bfloat162float(w[col]);
        ss = fmaf(xv, xv, ss);
        dot = fmaf(gv * wv, xv, dot);
    }
    block_sum_pair(ss, dot, sa, sb);
    const float inv = rsqrtf(ss / float(c) + eps);
    const float coeff = dot * inv * inv / float(c);
    for (int col = threadIdx.x; col < c; col += kThreads) {
        const float xv = __bfloat162float(x[base + col]);
        const float gv = __bfloat162float(dy[base + col]);
        const float wv = __bfloat162float(w[col]);
        dx[base + col] = __float2bfloat16_rn(inv * fmaf(-xv, coeff, gv * wv));
        partial[base + col] = gv * xv * inv;
    }
}

template<bool Accumulate>
__global__ __launch_bounds__(kThreads) void rms_dw_kernel(const float* partial, B* dw,
                                                           int n, int c) {
    __shared__ float tile[kWarps][32];
    const int lane = threadIdx.x & 31;
    const int row_lane = threadIdx.x >> 5;
    const int col = blockIdx.x * 32 + lane;
    float sum = 0.f;
    for (int row = row_lane; row < n; row += kWarps)
        sum += partial[int64_t(row) * c + col];
    tile[row_lane][lane] = sum;
    __syncthreads();
    if (row_lane == 0) {
        float total = 0.f;
        #pragma unroll
        for (int r = 0; r < kWarps; ++r)
            total += tile[r][lane];
        const int64_t out = int64_t(blockIdx.x) * 32 + lane;
        if constexpr (Accumulate)
            total += __bfloat162float(dw[out]);
        dw[out] = __float2bfloat16_rn(total);
    }
}

__global__ void add_kernel(B* x, const B* y, int count) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        x[i] = __float2bfloat16_rn(__bfloat162float(x[i]) + __bfloat162float(y[i]));
}

// Columns stay on x. Split rows evenly between z slices when y would overflow.
dim3 gate_grid(int n, int f, int threads) {
    const int slices = 1 + (n - 1) / 65535;
    return dim3(1 + (f - 1) / threads, 1 + (n - 1) / slices, slices);
}

__global__ void gate_kernel(const B* packed, B* out, int n, int f) {
    const int row = blockIdx.z * gridDim.y + blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= f) return;
    const int64_t p = int64_t(row) * (int64_t(f) * 2) + col;
    const float x = __bfloat162float(packed[p]);
    const float up = __bfloat162float(packed[p + f]);
    const float den = 1.f + expf(-x);
    const float silu = __bfloat162float(__float2bfloat16_rn(x / den));
    out[int64_t(row) * f + col] = __float2bfloat16_rn(silu * up);
}

__global__ void gate_back_kernel(const B* packed, const B* dy, B* dx, int n, int f) {
    const int row = blockIdx.z * gridDim.y + blockIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n || col >= f) return;
    const int64_t p = int64_t(row) * (int64_t(f) * 2) + col;
    const int64_t i = int64_t(row) * f + col;
    const float x = __bfloat162float(packed[p]);
    const float up = __bfloat162float(packed[p + f]);
    const float den = 1.f + expf(-x);
    const float silu = __bfloat162float(__float2bfloat16_rn(x / den));
    const float s = 1.f / den;
    const float g = __bfloat162float(dy[i]);
    const float d_gate = __bfloat162float(__float2bfloat16_rn(up * g)) *
                         (s * (1.f + x * (1.f - s)));
    dx[p] = __float2bfloat16_rn(d_gate);
    dx[p + f] = __float2bfloat16_rn(g * silu);
}

__global__ void embed_kernel(const B* w, const uint16_t* ids, B* y, int c) {
    const int row = blockIdx.x;
    const int64_t id = ids[row];
    for (int col = threadIdx.x; col < c; col += kThreads)
        y[int64_t(row) * c + col] = w[id * c + col];
}

__global__ void embed_init_kernel(int* head, int* tail, int vocab) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < vocab) {
        head[i] = -1;
        tail[i] = -1;
    }
}

// Builds ascending-token linked lists. One warp appends each 32-token chunk
// in lane order; within a chunk, ids are grouped by match_any and linked
// deterministically.
__global__ __launch_bounds__(32) void embed_list_kernel(const uint16_t* ids, int* head,
                                                         int* tail, int* next, int n) {
    const int lane = threadIdx.x;
    for (int base = 0; base < n; base += 32) {
        const int t = base + lane;
        const bool active = t < n;
        const unsigned active_mask = __ballot_sync(0xffffffffu, active);
        unsigned group = 0u;
        int id = 0;
        if (active) {
            id = static_cast<int>(ids[t]);
            group = __match_any_sync(active_mask, static_cast<unsigned>(id));
        }
        const int lead = active ? (__ffs(group) - 1) : -1;
        const int last = active ? (31 - __clz(group)) : -1;
        const unsigned higher = group & (~0u << lane) & ~(1u << lane);
        const int prev = (active && lane == lead) ? tail[id] : -1;
        if (active && lane == lead) {
            if (prev >= 0)
                next[prev] = t;
            else
                head[id] = t;
        }
        if (active)
            next[t] = higher ? base + (__ffs(higher) - 1) : -1;
        __syncwarp();
        if (active && lane == last)
            tail[id] = t;
        __syncwarp();
    }
}

__global__ __launch_bounds__(1024) void embed_back_kernel(const B* dy, const int* head,
                                                           const int* next, B* dw, int c,
                                                           int vocab) {
    const int col = threadIdx.x;
    for (int v = blockIdx.x; v < vocab; v += gridDim.x) {
        int t = head[v];
        if (t < 0) continue;
        float sum = 0.f;
        for (; t >= 0; t = next[t])
            sum += __bfloat162float(dy[int64_t(t) * c + col]);
        const int64_t i = int64_t(v) * c + col;
        dw[i] = __float2bfloat16_rn(__bfloat162float(dw[i]) + sum);
    }
}

}  // namespace

void rms(const B* x, const B* w, B* y, int n, int c, float eps, cudaStream_t stream) {
    require(x && w && y, "rms", "null pointer");
    require(valid_rows(n) && valid_width(c), "rms", "invalid shape");
    require(valid_eps(eps), "rms", "eps must be finite and nonnegative");
    rms_kernel<<<n, kThreads, 0, stream>>>(x, w, y, c, eps);
    check_launch("rms");
}

void rms_back(const B* x, const B* w, const B* dy, B* dx, B* dw,
              float* partial, int n, int c, float eps, bool accumulate,
              cudaStream_t stream) {
    require(x && w && dy && dx && dw && partial, "rms_back", "null pointer");
    require(valid_rows(n) && valid_width(c), "rms_back", "invalid shape");
    require(valid_eps(eps), "rms_back", "eps must be finite and nonnegative");
    rms_back_kernel<<<n, kThreads, 0, stream>>>(x, w, dy, dx, partial, c, eps);
    check_launch("rms_back");
    const int blocks = c / 32;
    if (accumulate)
        rms_dw_kernel<true><<<blocks, kThreads, 0, stream>>>(partial, dw, n, c);
    else
        rms_dw_kernel<false><<<blocks, kThreads, 0, stream>>>(partial, dw, n, c);
    check_launch("rms_back");
}

void add(B* x, const B* y, int count, cudaStream_t stream) {
    require(x && y, "add", "null pointer");
    require(count > 0, "add", "count must be positive");
    const int blocks = int((int64_t(count) + kThreads - 1) / kThreads);
    add_kernel<<<blocks, kThreads, 0, stream>>>(x, y, count);
    check_launch("add");
}

void gate(const B* packed, B* out, int n, int f, cudaStream_t stream) {
    require(packed && out, "gate", "null pointer");
    require(valid_rows(n), "gate", "invalid row count");
    require(f > 0 && f % 8 == 0, "gate", "f must be a positive multiple of 8");
    const int threads = f < kThreads ? int(((int64_t(f) + 31) / 32) * 32) : kThreads;
    const dim3 grid = gate_grid(n, f, threads);
    gate_kernel<<<grid, threads, 0, stream>>>(packed, out, n, f);
    check_launch("gate");
}

void gate_back(const B* packed, const B* dy, B* dx, int n, int f, cudaStream_t stream) {
    require(packed && dy && dx, "gate_back", "null pointer");
    require(valid_rows(n), "gate_back", "invalid row count");
    require(f > 0 && f % 8 == 0, "gate_back", "f must be a positive multiple of 8");
    const int threads = f < kThreads ? int(((int64_t(f) + 31) / 32) * 32) : kThreads;
    const dim3 grid = gate_grid(n, f, threads);
    gate_back_kernel<<<grid, threads, 0, stream>>>(packed, dy, dx, n, f);
    check_launch("gate_back");
}

void embed(const B* w, const uint16_t* ids, B* y, int n, int c, cudaStream_t stream) {
    require(w && ids && y, "embed", "null pointer");
    require(valid_rows(n) && valid_width(c), "embed", "invalid shape");
    embed_kernel<<<n, kThreads, 0, stream>>>(w, ids, y, c);
    check_launch("embed");
}

void embed_back(const B* dy, const uint16_t* ids, B* dw, int* scratch,
                int n, int c, int vocab, cudaStream_t stream) {
    require(dy && ids && dw && scratch, "embed_back", "null pointer");
    require(valid_rows(n) && valid_width(c), "embed_back", "invalid shape");
    require(vocab >= 1 && vocab <= caps::vocabulary, "embed_back", "invalid vocabulary");
    int* head = scratch;
    int* tail = scratch + vocab;
    int* next = scratch + 2 * vocab;
    const int init_blocks = (vocab + kThreads - 1) / kThreads;
    embed_init_kernel<<<init_blocks, kThreads, 0, stream>>>(head, tail, vocab);
    check_launch("embed_back");
    embed_list_kernel<<<1, 32, 0, stream>>>(ids, head, tail, next, n);
    check_launch("embed_back");
    const int blocks = vocab < kGradBlocks ? vocab : kGradBlocks;
    embed_back_kernel<<<blocks, c, 0, stream>>>(dy, head, next, dw, c, vocab);
    check_launch("embed_back");
}


// Low nibble precedes high nibble. Scales and codebook were validated at load.
__global__ void unpack_nf4_kernel(const uint8_t* codes,const float* scales,const float* book,B* out,int n) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<unsigned(n)) {
        unsigned k=(codes[i/2]>>(4*(i%2)))&15;
        out[i]=__float2bfloat16_rn(__fmul_rn(scales[i/64],book[k]));
    }
}
void unpack_nf4(const uint8_t* codes,const float* scales,const float* book,B* out,int n,cudaStream_t stream) {
    require(n>0 && codes && scales && book && out,"unpack_nf4","invalid tensor");
    unpack_nf4_kernel<<<1+(n-1)/kThreads,kThreads,0,stream>>>(codes,scales,book,out,n);
    check_launch("unpack_nf4");
}

}  // namespace argo::layers
