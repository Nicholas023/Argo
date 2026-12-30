// Minimal C ABI: non-owning device pointers, validated by the Python adapter.
#include "optim.cuh"
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <exception>

#if defined(_WIN32)
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
using U64 = unsigned long long;
using I8 = signed char;
using U16 = unsigned short;
using wish::B;

namespace {
// Error text stays valid until the calling thread makes another call.
template<class F> const char* checked(F call) noexcept {
    try {
        call();
        return nullptr;
    } catch (const std::exception& e) {
        static thread_local char error[512];
        std::snprintf(error, sizeof error, "%s", e.what());
        return error;
    } catch (...) {
        return "Unknown exception in WishTrain";
    }
}

// Separate, opt-in snapshot. Signed bins run from -128 to 127.
__global__ void histogram(const I8* residual, const U16* packed, int n, U64* out) {
    __shared__ unsigned bins[3][256];
    const unsigned t = threadIdx.x;
    bins[0][t] = bins[1][t] = bins[2][t] = 0;
    __syncthreads();
    for (unsigned i = blockIdx.x * 256 + t; i < unsigned(n); i += gridDim.x * 256) {
        atomicAdd(&bins[0][int(residual[i]) + 128], 1u);
        if (packed) {
            const unsigned q = packed[i];
            atomicAdd(&bins[1][(q & 255u) ^ 128u], 1u);
            atomicAdd(&bins[2][q >> 8], 1u);
        }
    }
    __syncthreads();
    for (int j = 0; j < (packed ? 3 : 1); ++j)
        if (bins[j][t]) atomicAdd(out + 256 * j + t, U64(bins[j][t]));
}
} // namespace

API int wish_abi() noexcept { return 1; }

API const char* wish_step(B* w, const B* g, void* first, float* second, I8* residual,
                          int n, float lr, float beta, float rho, float decay, float eps,
                          float scale, U64 seed, U64 step, cudaStream_t stream) noexcept {
    return checked([&] {
        const wish::Opt opt{lr, beta, rho, decay, eps, scale};
        // Second moment exists only for AdamW. No Torch linkage or buffer copies.
        if (second)
            wish::adam(w, g, static_cast<float*>(first), second, residual, n, opt, step, seed, stream);
        else
            wish::pem(w, g, static_cast<U16*>(first), residual, n, opt, seed, step, stream);
    });
}

API const char* wish_hist(const I8* residual, const U16* packed, int n, U64* out,
                          cudaStream_t stream) noexcept {
    histogram<<<std::min(1024, 1 + (n-1)/256), 256, 0, stream>>>(residual, packed, n, out);
    const auto err = cudaGetLastError();
    return err == cudaSuccess ? nullptr : cudaGetErrorString(err);
}
