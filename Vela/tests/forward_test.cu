#include <vela/attention.hpp>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include <limits>

namespace {
using vela::BFloat16;

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
}

BFloat16 bf(float x) { return __float2bfloat16_rn(x); }
float ff(BFloat16 x) { return __bfloat162float(x); }

void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

void test_forward() {
    const vela::AttentionConfig cfg{1, 37, 3, 1, 64, true, true};
    const std::size_t qn = static_cast<std::size_t>(cfg.batch_size) * cfg.sequence_length * cfg.query_heads * cfg.head_dim;
    const std::size_t kvn = static_cast<std::size_t>(cfg.batch_size) * cfg.sequence_length * cfg.kv_heads * cfg.head_dim;
    const std::size_t rn = static_cast<std::size_t>(cfg.batch_size) * cfg.sequence_length * cfg.query_heads;
    std::vector<BFloat16> hq(qn), hk(kvn), hv(kvn), ho(qn), ho2(qn);
    std::vector<float> hl(rn), hl2(rn);
    for (std::size_t i = 0; i < qn; ++i) hq[i] = bf(0.08f * std::sin(float(i % 97)) + 0.003f * float(i % 11));
    for (std::size_t i = 0; i < kvn; ++i) {
        hk[i] = bf(0.07f * std::cos(float(i % 71)) - 0.002f * float(i % 13));
        hv[i] = bf(0.05f * std::sin(float(i % 53)) + 0.001f * float(i % 17));
    }
    BFloat16 *dq = nullptr, *dk = nullptr, *dv = nullptr, *do_dev = nullptr;
    float *dl = nullptr;
    check(cudaMalloc(&dq, qn * sizeof(BFloat16)), "cudaMalloc q");
    check(cudaMalloc(&dk, kvn * sizeof(BFloat16)), "cudaMalloc k");
    check(cudaMalloc(&dv, kvn * sizeof(BFloat16)), "cudaMalloc v");
    check(cudaMalloc(&do_dev, qn * sizeof(BFloat16)), "cudaMalloc output");
    check(cudaMalloc(&dl, rn * sizeof(float)), "cudaMalloc lse");
    check(cudaMemcpy(dq, hq.data(), qn * sizeof(BFloat16), cudaMemcpyHostToDevice), "copy q");
    check(cudaMemcpy(dk, hk.data(), kvn * sizeof(BFloat16), cudaMemcpyHostToDevice), "copy k");
    check(cudaMemcpy(dv, hv.data(), kvn * sizeof(BFloat16), cudaMemcpyHostToDevice), "copy v");
    vela::AttentionPlan plan(cfg);
    plan.forward_reference({dq, dk, dv, do_dev, dl, nullptr, 0, nullptr});
    check(cudaDeviceSynchronize(), "forward synchronize");
    check(cudaMemcpy(ho.data(), do_dev, qn * sizeof(BFloat16), cudaMemcpyDeviceToHost), "copy output");
    check(cudaMemcpy(hl.data(), dl, rn * sizeof(float), cudaMemcpyDeviceToHost), "copy lse");

    const float scale = 1.0f / std::sqrt(64.0f);
    float max_abs = 0.0f;
    float max_lse = 0.0f;
    for (int t = 0; t < cfg.sequence_length; ++t) {
        for (int h = 0; h < cfg.query_heads; ++h) {
            const std::size_t row = static_cast<std::size_t>(t) * cfg.query_heads + h;
            std::vector<float> scores(t + 1);
            float peak = -std::numeric_limits<float>::infinity();
            for (int j = 0; j <= t; ++j) {
                float score = 0.0f;
                for (int d = 0; d < cfg.head_dim; ++d) {
                    const std::size_t qi = (static_cast<std::size_t>(t) * cfg.query_heads + h) * cfg.head_dim + d;
                    const std::size_t ki = static_cast<std::size_t>(j) * cfg.head_dim + d;
                    score += ff(hq[qi]) * ff(hk[ki]);
                }
                scores[j] = score * scale;
                peak = std::max(peak, scores[j]);
            }
            float sum = 0.0f;
            for (float& score : scores) { score = std::exp(score - peak); sum += score; }
            float lse_ref = peak + std::log(sum);
            max_lse = std::max(max_lse, std::abs(hl[row] - lse_ref));
            for (int d = 0; d < cfg.head_dim; ++d) {
                float value = 0.0f;
                for (int j = 0; j <= t; ++j) {
                    const std::size_t vi = static_cast<std::size_t>(j) * cfg.head_dim + d;
                    value += (scores[j] / sum) * ff(hv[vi]);
                }
                const std::size_t oi = row * cfg.head_dim + d;
                max_abs = std::max(max_abs, std::abs(ff(ho[oi]) - value));
            }
        }
    }
    require(max_abs < 0.004f, "forward output error too large");
    require(max_lse < 0.0005f, "LSE error too large");

    plan.forward_reference({dq, dk, dv, do_dev, dl, nullptr, 0, nullptr});
    check(cudaDeviceSynchronize(), "repeat synchronize");
    check(cudaMemcpy(ho2.data(), do_dev, qn * sizeof(BFloat16), cudaMemcpyDeviceToHost), "copy repeat output");
    check(cudaMemcpy(hl2.data(), dl, rn * sizeof(float), cudaMemcpyDeviceToHost), "copy repeat lse");
    require(std::memcmp(ho.data(), ho2.data(), ho.size() * sizeof(BFloat16)) == 0, "forward output is not deterministic");
    require(std::memcmp(hl.data(), hl2.data(), hl.size() * sizeof(float)) == 0, "LSE is not deterministic");
    std::printf("forward correctness: PASS (max_abs=%.7g, max_lse=%.7g)\n", max_abs, max_lse);
    cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_dev); cudaFree(dl);
}

void benchmark() {
    const vela::AttentionConfig cfg{1, 256, 12, 4, 64, true, true};
    const std::size_t qn = static_cast<std::size_t>(cfg.batch_size) * cfg.sequence_length * cfg.query_heads * cfg.head_dim;
    const std::size_t kvn = static_cast<std::size_t>(cfg.batch_size) * cfg.sequence_length * cfg.kv_heads * cfg.head_dim;
    const std::size_t rn = static_cast<std::size_t>(cfg.batch_size) * cfg.sequence_length * cfg.query_heads;
    BFloat16 *q = nullptr, *k = nullptr, *v = nullptr, *o = nullptr; float* lse = nullptr;
    check(cudaMalloc(&q, qn * sizeof(BFloat16)), "benchmark q");
    check(cudaMalloc(&k, kvn * sizeof(BFloat16)), "benchmark k");
    check(cudaMalloc(&v, kvn * sizeof(BFloat16)), "benchmark v");
    check(cudaMalloc(&o, qn * sizeof(BFloat16)), "benchmark output");
    check(cudaMalloc(&lse, rn * sizeof(float)), "benchmark lse");
    check(cudaMemset(q, 0, qn * sizeof(BFloat16)), "benchmark init q");
    check(cudaMemset(k, 0, kvn * sizeof(BFloat16)), "benchmark init k");
    check(cudaMemset(v, 0, kvn * sizeof(BFloat16)), "benchmark init v");
    vela::AttentionPlan plan(cfg);
    for (int i = 0; i < 2; ++i) plan.forward_reference({q, k, v, o, lse, nullptr, 0, nullptr});
    check(cudaDeviceSynchronize(), "benchmark warmup");
    cudaEvent_t start = nullptr, stop = nullptr;
    check(cudaEventCreate(&start), "event start"); check(cudaEventCreate(&stop), "event stop");
    check(cudaEventRecord(start), "event record start");
    for (int i = 0; i < 3; ++i) plan.forward_reference({q, k, v, o, lse, nullptr, 0, nullptr});
    check(cudaEventRecord(stop), "event record stop"); check(cudaEventSynchronize(stop), "event synchronize");
    float ms = 0.0f; check(cudaEventElapsedTime(&ms, start, stop), "event elapsed");
    std::printf("forward benchmark: B=%d T=%d H=%d KV=%d average_ms=%.3f\n", cfg.batch_size, cfg.sequence_length, cfg.query_heads, cfg.kv_heads, ms / 3.0f);
    cudaEventDestroy(start); cudaEventDestroy(stop); cudaFree(q); cudaFree(k); cudaFree(v); cudaFree(o); cudaFree(lse);
}

}

int main(int argc, char** argv) {
    try {
        test_forward();
        if (argc > 1 && std::strcmp(argv[1], "--benchmark") == 0) benchmark();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vela_forward_test: %s\n", error.what());
        return 1;
    }
}
