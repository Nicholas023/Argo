#pragma once

#include <vela/limits.hpp>
#include <cuda_bf16.h>
#include <cuda_runtime_api.h>
#include <cstddef>

namespace vela {

using BFloat16 = __nv_bfloat16;

struct AttentionConfig {
    int batch_size = 1;
    int sequence_length = 1;
    int query_heads = 3;
    int kv_heads = 1;
    int head_dim = 64;
    bool causal = true;
    bool deterministic = true;
    // Optional token pitches (BF16 elements). Zero selects contiguous storage.
    int query_stride = 0;
    int kv_stride = 0;
};

struct ForwardArgs {
    const BFloat16* q = nullptr; // [B,T,H,D], contiguous
    const BFloat16* k = nullptr; // [B,T,KV,D], contiguous
    const BFloat16* v = nullptr; // [B,T,KV,D], contiguous
    BFloat16* output = nullptr;  // [B,T,H,D], contiguous
    float* lse = nullptr;        // [B,T,H], contiguous
    void* workspace = nullptr;
    std::size_t workspace_bytes = 0;
    cudaStream_t stream = nullptr;
};

struct BackwardArgs {
    const BFloat16* q;
    const BFloat16* k;
    const BFloat16* v;
    const BFloat16* output;
    const float* lse;
    const BFloat16* grad_output;
    BFloat16* grad_q;
    BFloat16* grad_k;
    BFloat16* grad_v;
    void* workspace;          // FP32 delta[B,T,H], see workspace_bytes()
    std::size_t workspace_bytes;
    cudaStream_t stream = nullptr;
};

// All tensor storage is caller-owned, contiguous BTHD; no overlapping writes.
// Bind to the current device. Launches are asynchronous on the supplied stream.
class AttentionPlan {
public:
    explicit AttentionPlan(AttentionConfig config);
    const AttentionConfig& config() const noexcept { return config_; }
    std::size_t workspace_bytes() const noexcept; // backward only, alignof(float)
    void forward(const ForwardArgs& args) const;
    void backward(const BackwardArgs& args) const;
    void forward_reference(const ForwardArgs& args) const; // slower FP32 oracle
private:
    void check_device() const;
    AttentionConfig config_;
    int device_;
};

} // namespace vela
