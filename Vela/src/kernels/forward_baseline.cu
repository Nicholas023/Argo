#include "../core/forward_launch.cuh"
#include <cuda_runtime.h>
#include <math_constants.h>
#include <stdexcept>
#include <string>

namespace vela {
namespace {

__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__global__ void forward_baseline_kernel(
    const BFloat16* q, const BFloat16* k, const BFloat16* v,
    BFloat16* output, float* lse, int batch, int sequence,
    int query_heads, int kv_heads, int head_dim) {
    const int row = static_cast<int>(blockIdx.x) * 4 + threadIdx.x / 32;
    const int total_rows = batch * sequence * query_heads;
    if (row >= total_rows) return;

    const int lane = threadIdx.x & 31;
    const int q_head = row % query_heads;
    const int bt = row / query_heads;
    const int token = bt % sequence;
    const int batch_id = bt / sequence;
    const int group = query_heads / kv_heads;
    const int kv_head = q_head / group;
    const std::size_t q_base = (static_cast<std::size_t>(batch_id) * sequence * query_heads +
        static_cast<std::size_t>(token) * query_heads + q_head) * head_dim;

    float max_score = -CUDART_INF_F;
    float normalizer = 0.0f;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const float scale = rsqrtf(static_cast<float>(head_dim));

    for (int key_token = 0; key_token <= token; ++key_token) {
        const std::size_t k_base = (static_cast<std::size_t>(batch_id) * sequence * kv_heads +
            static_cast<std::size_t>(key_token) * kv_heads + kv_head) * head_dim;
        float partial = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            partial += __bfloat162float(q[q_base + d]) * __bfloat162float(k[k_base + d]);
        }
        float score = warp_sum(partial) * scale;
        score = __shfl_sync(0xffffffffu, score, 0);

        const float next_max = fmaxf(max_score, score);
        const float old_weight = max_score == -CUDART_INF_F ? 0.0f : expf(max_score - next_max);
        const float new_weight = expf(score - next_max);
        normalizer = normalizer * old_weight + new_weight;

        const std::size_t v_base = k_base;
        const int d0 = lane;
        const int d1 = lane + 32;
        acc0 = acc0 * old_weight + __bfloat162float(v[v_base + d0]) * new_weight;
        acc1 = acc1 * old_weight + __bfloat162float(v[v_base + d1]) * new_weight;
        max_score = next_max;
    }

    const std::size_t o_base = q_base;
    output[o_base + lane] = __float2bfloat16_rn(acc0 / normalizer);
    output[o_base + lane + 32] = __float2bfloat16_rn(acc1 / normalizer);
    if (lane == 0) lse[row] = max_score + logf(normalizer);
}

} // namespace

void launch_forward_baseline(const AttentionConfig& config, const ForwardArgs& args) {
    const int total_rows = config.batch_size * config.sequence_length * config.query_heads;
    const int blocks = (total_rows + 3) / 4;
    forward_baseline_kernel<<<blocks, 128, 0, args.stream>>>(
        args.q, args.k, args.v, args.output, args.lse, config.batch_size,
        config.sequence_length, config.query_heads, config.kv_heads, config.head_dim);
    const cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("Vela forward launch: ") + cudaGetErrorString(error));
    }
}
} // namespace vela
