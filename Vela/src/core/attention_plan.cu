#include "forward_launch.cuh"
#include <cstdint>
#include <stdexcept>
#include <string>

namespace vela {
namespace {
void check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

void require_aligned(const void* p, unsigned alignment) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % alignment != 0)
        throw std::invalid_argument("Vela: missing or misaligned buffer");
}

void validate(const ForwardArgs& a) {
    for (const BFloat16* p : {a.q, a.k, a.v, static_cast<const BFloat16*>(a.output)})
        require_aligned(p, 16);
    require_aligned(a.lse, alignof(float));
}
} // namespace

AttentionPlan::AttentionPlan(AttentionConfig c) : config_(c) {
    if (c.batch_size < 1 || c.batch_size > Limits::max_batch(c.sequence_length, c.query_heads) ||
        c.kv_heads < 1 || c.query_heads % c.kv_heads || c.head_dim != Limits::head_dim ||
        !c.causal || !c.deterministic ||
        (c.query_stride && c.query_stride != c.query_heads * Limits::head_dim) ||
        (c.kv_stride && c.kv_stride != c.kv_heads * Limits::head_dim))
        throw std::invalid_argument("Vela: unsupported shape, mode or stride");
    check(cudaGetDevice(&device_));
    int major = 0;
    check(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device_));
    if (major < 8) throw std::runtime_error("Vela requires SM80+");
}

void AttentionPlan::check_device() const {
    int current;
    check(cudaGetDevice(&current));
    if (current != device_) throw std::invalid_argument("Vela: plan device mismatch");
}

std::size_t AttentionPlan::workspace_bytes() const noexcept {
    return sizeof(float) * config_.batch_size * config_.sequence_length * config_.query_heads;
}

void AttentionPlan::forward(const ForwardArgs& a) const {
    validate(a);
    check_device();
    launch_forward(config_, a);
}

void AttentionPlan::forward_reference(const ForwardArgs& a) const {
    validate(a);
    check_device();
    launch_forward_baseline(config_, a);
}

void AttentionPlan::backward(const BackwardArgs& a) const {
    for (auto p : {a.q, a.k, a.v, a.output, a.grad_output}) require_aligned(p, 16);
    for (auto p : {a.grad_q, a.grad_k, a.grad_v}) require_aligned(p, 16);
    require_aligned(a.lse, alignof(float));
    require_aligned(a.workspace, alignof(float));
    if (a.workspace_bytes < workspace_bytes())
        throw std::invalid_argument("Vela: backward workspace too small");
    check_device();
    launch_backward(config_, a);
}
} // namespace vela
