#pragma once
#include <vela/attention.hpp>
#include <cuda_runtime.h>
#include <math_constants.h>

namespace vela::tile {
using B = BFloat16;
constexpr int Rows = 64, Cols = 32, D = 64, Pitch = D + 8;
constexpr int Threads = 128;
struct A { unsigned x[4]; };
struct Pair { unsigned x, y; };
struct Acc { float x[4]; };
struct Matrix { A k[4]; };
struct Output { Acc d[8]; };
struct Scores { Acc n[Cols/8]; };
struct alignas(16) Shared {
    B left[Cols][Pitch], right[Cols][Pitch];
    float lse[Cols], delta[Cols];
};

__device__ __forceinline__ int lane() { return threadIdx.x & 31; }
__device__ __forceinline__ int row8() { return lane() >> 2; }
__device__ __forceinline__ int col8() { return (lane() & 3) * 2; }
__device__ __forceinline__ unsigned addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

// Row-major A and column-major B in m16n8k16 register order.
__device__ __forceinline__ void mma(Acc& c, const A& a, Pair b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x[0]), "+f"(c.x[1]), "+f"(c.x[2]), "+f"(c.x[3])
        : "r"(a.x[0]), "r"(a.x[1]), "r"(a.x[2]), "r"(a.x[3]), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ unsigned pack(float x, float y) {
    unsigned bits;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(y), "f"(x));
    return bits;
}

template<bool Transpose>
__device__ __forceinline__ Pair load_b(const B* p) {
    Pair b;
    if constexpr (Transpose)
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b.x), "=r"(b.y) : "r"(addr(p)) : "memory");
    else
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b.x), "=r"(b.y) : "r"(addr(p)) : "memory");
    return b;
}

// A warp owns 16 output rows; lanes in a quad share two rows, eight apart.
__device__ __forceinline__ Matrix hold(const B* p, int stride, int row, int t) {
    Matrix m;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = row + (i & 1) * 8;
            const int d = k*16 + (i/2)*8 + col8();
            m.k[k].x[i] = r < t ? *reinterpret_cast<const unsigned*>(p + r*stride + d) : 0;
        }
    }
    return m;
}

__device__ __forceinline__ void stage(B dst[][Pitch], const B* p, int stride, int start, int t) {
    #pragma unroll
    for (int i = 0; i < Cols*8; i += Threads) {
        const int y = (i + threadIdx.x) / 8, x = (threadIdx.x % 8) * 8;
        const int r = start + y;
        const B* src = r < t ? p + r*stride + x : p;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(addr(&dst[y][x])), "l"(src), "r"(r < t ? 16 : 0) : "memory");
    }
}

__device__ __forceinline__ Scores dot(const Matrix& m, const B p[][Pitch]) {
    Scores s{};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        #pragma unroll
        for (int n = 0; n < Cols/8; ++n) {
            Pair b = load_b<false>(&p[n*8 + lane()%8][k*16 + ((lane()/8)%2)*8]);
            mma(s.n[n], m.k[k], b);
        }
    }
    return s;
}

// Cast one probability or score-gradient fragment to BF16 at the MMA boundary.
__device__ __forceinline__ void product(Output& out, const Scores& s, const B p[][Pitch]) {
    #pragma unroll
    for (int n = 0; n < Cols/16; ++n) {
        A a;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float* v = s.n[2*n + i/2].x + 2*(i%2);
            a.x[i] = pack(v[0], v[1]);
        }
        #pragma unroll
        for (int d = 0; d < 8; ++d)
            mma(out.d[d], a, load_b<true>(&p[n*16 + lane()%16][d*8]));
    }
}

__device__ __forceinline__ void store(B* dst, int stride, int r, int t, const Output& o, float scale0, float scale1) {
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        if (r + 8*i < t) {
            const float scale = i ? scale1 : scale0;
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                const float* x = o.d[d].x + i*2;
                *reinterpret_cast<unsigned*>(dst + (r+8*i)*stride + d*8 + col8()) = pack(x[0]*scale, x[1]*scale);
            }
        }
    }
}
} // namespace vela::tile
