#include "attention.cuh"
#include <math_constants.h>

#include <cmath>
#include <stdexcept>
#include <string>

namespace wish {
namespace {

void checked(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("attention: ") + cublasGetStatusString(status));
    }
}

cudaStream_t stream_for(cublasHandle_t h, int T, int C, int H) {
    if (!h || T <= 0 || T > 512 || C <= 0 || C > 1024 || H <= 0 || C % H != 0) {
        throw std::runtime_error("attention: invalid handle or shape");
    }
    cudaStream_t stream;
    cublasPointerMode_t mode;
    checked(cublasGetPointerMode(h, &mode));
    if (mode != CUBLAS_POINTER_MODE_HOST) {
        throw std::runtime_error("attention: host scalar pointer mode required");
    }
    checked(cublasGetStream(h, &stream));
    return stream;
}

// A sequence of matrices, one per head. Strides count elements, not bytes.
// Q/K/V have token stride 3*C and head stride D: no transpose or packing kernel.
template <typename T> struct Heads {
    T* ptr;
    int row_stride;
    long long head_stride;
};

// Row-major result = alpha * op(a) * op(b). For column-major cuBLAS
// compute the transposed result by reversing the order of the operands.
void product(cublasHandle_t h, int heads, int m, int n, int k, float alpha,
             cublasOperation_t op_a, Heads<const B> a,
             cublasOperation_t op_b, Heads<const B> b, Heads<B> out) {
    const float zero = 0.0f;
    checked(cublasGemmStridedBatchedEx(
        h, op_b, op_a, n, m, k, &alpha,
        b.ptr, CUDA_R_16BF, b.row_stride, b.head_stride,
        a.ptr, CUDA_R_16BF, a.row_stride, a.head_stride, &zero,
        out.ptr, CUDA_R_16BF, out.row_stride, out.head_stride,
        heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}

template <bool Max> __device__ float warp_reduce(float x) {
    #pragma unroll
    for (int mask = 16; mask; mask >>= 1) {
        float v = __shfl_xor_sync(0xffffffffu, x, mask);
        if constexpr (Max) x = fmaxf(x, v);
        else x += v;
    }
    return x;
}

// One warp per query. Forward replaces scores with P. Backward replaces dP
// with dS = P * (dP - dot(P,dP)), where S is already scaled by 1/sqrt(D).
template <int Items, bool Backward>
__global__ void causal_rows(B* data, const B* prob, int T, int rows) {
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= rows) return;
    const int lane = threadIdx.x % 32;
    const int last = row % T;
    const int base = row * T;
    float v[Items];
    [[maybe_unused]] float p[Items];
    float acc = Backward ? 0.0f : -CUDART_INF_F;
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int col = j * 32 + lane;
        v[j] = col <= last ? __bfloat162float(data[base + col]) : 0.0f;
        if constexpr (Backward) {
            p[j] = col <= last ? __bfloat162float(prob[base + col]) : 0.0f;
            acc += v[j] * p[j];
        } else if (col <= last) {
            acc = fmaxf(acc, v[j]);
        }
    }
    if constexpr (Backward) {
        const float dot = warp_reduce<false>(acc);
        #pragma unroll
        for (int j = 0; j < Items; ++j) v[j] = p[j] * (v[j] - dot);
    } else {
        const float peak = warp_reduce<true>(acc);
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < Items; ++j) {
            v[j] = (j * 32 + lane <= last) ? expf(v[j] - peak) : 0.0f;
            sum += v[j];
        }
        const float inv = 1.0f / warp_reduce<false>(sum);
        #pragma unroll
        for (int j = 0; j < Items; ++j) v[j] *= inv;
    }
    #pragma unroll
    for (int j = 0; j < Items; ++j) {
        const int col = j * 32 + lane;
        if (col < T) data[base + col] = __float2bfloat16_rn(col <= last ? v[j] : 0.0f);
    }
}

template <bool Backward>
void softmax(B* data, const B* prob, int T, int H, cudaStream_t stream) {
    const int rows = T * H;
    const int blocks = (rows + 3) / 4;
    if (T <= 32) causal_rows<1, Backward><<<blocks, 128, 0, stream>>>(data, prob, T, rows);
    else if (T <= 64) causal_rows<2, Backward><<<blocks, 128, 0, stream>>>(data, prob, T, rows);
    else if (T <= 128) causal_rows<4, Backward><<<blocks, 128, 0, stream>>>(data, prob, T, rows);
    else if (T <= 256) causal_rows<8, Backward><<<blocks, 128, 0, stream>>>(data, prob, T, rows);
    else causal_rows<16, Backward><<<blocks, 128, 0, stream>>>(data, prob, T, rows);
    const auto err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("causal softmax: ") + cudaGetErrorString(err));
    }
}

}  // namespace

void attend(cublasHandle_t h, const B* qkv, B* prob, B* y, int T, int C, int H) {
    const auto stream = stream_for(h, T, C, H);
    if (!qkv || !prob || !y) throw std::runtime_error("attention: missing buffer");
    const int D = C / H;
    const float scale = 1.0f / std::sqrt(float(D));
    // P = causal_softmax(Q @ K^T / sqrt(D)); Y = P @ V.
    product(h, H, T, T, D, scale, CUBLAS_OP_N, {qkv, 3*C, D},
            CUBLAS_OP_T, {qkv+C, 3*C, D}, {prob, T, T*T});
    softmax<false>(prob, nullptr, T, H, stream);
    product(h, H, T, D, T, 1.0f, CUBLAS_OP_N, {prob, T, T*T},
            CUBLAS_OP_N, {qkv+2*C, 3*C, D}, {y, C, D});
}

void attend_backward(cublasHandle_t h, const B* qkv, const B* prob, const B* dy,
                     B* dqkv, B* dprob, int T, int C, int H) {
    const auto stream = stream_for(h, T, C, H);
    if (!qkv || !prob || !dy || !dqkv || !dprob) {
        throw std::runtime_error("attention backward: missing buffer");
    }
    const int D = C / H;
    const float scale = 1.0f / std::sqrt(float(D));
    // dV = P^T @ dY; dP = dY @ V^T.
    product(h, H, T, D, T, 1.0f, CUBLAS_OP_T, {prob, T, T*T},
            CUBLAS_OP_N, {dy, C, D}, {dqkv+2*C, 3*C, D});
    product(h, H, T, T, D, 1.0f, CUBLAS_OP_N, {dy, C, D},
            CUBLAS_OP_T, {qkv+2*C, 3*C, D}, {dprob, T, T*T});
    softmax<true>(dprob, prob, T, H, stream);
    // dQ = dS @ K / sqrt(D); dK = dS^T @ Q / sqrt(D).
    product(h, H, T, D, T, scale, CUBLAS_OP_N, {dprob, T, T*T},
            CUBLAS_OP_N, {qkv+C, 3*C, D}, {dqkv, 3*C, D});
    product(h, H, T, D, T, scale, CUBLAS_OP_T, {dprob, T, T*T},
            CUBLAS_OP_N, {qkv, 3*C, D}, {dqkv+C, 3*C, D});
}

}  // namespace wish
