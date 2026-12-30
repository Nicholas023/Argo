#include "../src/attention.cuh"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace wish {
namespace {

void check(cudaError_t err) {
    if (err != cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}

struct Handle {
    cublasHandle_t h{};
    Handle() {
        if (cublasCreate(&h) != CUBLAS_STATUS_SUCCESS) {
            throw std::runtime_error("attention test: cublasCreate failed");
        }
    }
    ~Handle() { cublasDestroy(h); }
    Handle(const Handle&) = delete;
    Handle& operator=(const Handle&) = delete;
};

struct Buffer {
    B* ptr{};
    int size;
    explicit Buffer(int n) : size(n) { check(cudaMalloc(&ptr, n * sizeof(B))); }
    ~Buffer() { cudaFree(ptr); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    void put(const std::vector<B>& v) {
        check(cudaMemcpy(ptr, v.data(), size * sizeof(B), cudaMemcpyHostToDevice));
    }
    std::vector<B> read() const {
        std::vector<B> v(size);
        check(cudaMemcpy(v.data(), ptr, size * sizeof(B), cudaMemcpyDeviceToHost));
        return v;
    }
};

double as_double(B x) { return __bfloat162float(x); }

// Reference operates on rounded inputs but keeps all intermediate values in
// double. Differentiate via dS_ij = P_ij * dot(dY_i, V_j - Y_i).
void reference(const std::vector<B>& qkv, const std::vector<B>& dy,
               std::vector<double>& prob, std::vector<double>& y,
               std::vector<double>& grad, int T, int C, int H) {
    const int D = C / H;
    const double scale = 1.0 / std::sqrt(double(D));
    for (int head = 0; head < H; ++head) {
        for (int i = 0; i < T; ++i) {
            const int q = i * 3*C + head*D, o = i*C + head*D;
            double* row = prob.data() + (head*T + i)*T;
            for (int j = 0; j <= i; ++j) {
                const int k = j * 3*C + C + head*D;
                for (int c = 0; c < D; ++c) {
                    row[j] += as_double(qkv[q+c]) * as_double(qkv[k+c]);
                }
                row[j] *= scale;
            }
            const double peak = *std::max_element(row, row+i+1);
            double sum = 0;
            for (int j = 0; j <= i; ++j) sum += (row[j] = std::exp(row[j] - peak));
            for (int j = 0; j <= i; ++j) {
                row[j] /= sum;
                const int v = j * 3*C + 2*C + head*D;
                for (int c = 0; c < D; ++c) y[o+c] += row[j] * as_double(qkv[v+c]);
            }
            for (int j = 0; j <= i; ++j) {
                const int k = j * 3*C + C + head*D, v = k + C;
                double dot = 0;
                for (int c = 0; c < D; ++c) {
                    dot += as_double(dy[o+c]) * (as_double(qkv[v+c]) - y[o+c]);
                    grad[v+c] += row[j] * as_double(dy[o+c]);
                }
                const double ds = row[j] * dot * scale;
                for (int c = 0; c < D; ++c) {
                    grad[q+c] += ds * as_double(qkv[k+c]);
                    grad[k+c] += ds * as_double(qkv[q+c]);
                }
            }
        }
    }
}

void compare(const char* label, const std::vector<B>& got, const std::vector<double>& ref,
             int rows, int stride, int offset, int width) {
    double diff = 0, norm = 0;
    for (int i = 0; i < rows; ++i) {
        for (int c = 0; c < width; ++c) {
            const int index = i * stride + offset + c;
            const double expected = ref[index];
            const double error = as_double(got[index]) - expected;
            if (!std::isfinite(error) || std::abs(error) > 0.01 + 0.03 * std::abs(expected)) {
                throw std::runtime_error(std::string("attention: ") + label + " mismatch at "
                    + std::to_string(index) + ", error=" + std::to_string(error));
            }
            diff += error * error;
            norm += expected * expected;
        }
    }
    const double relative = std::sqrt(diff / (norm + 1e-30));
    if (relative > 0.015) {
        throw std::runtime_error(std::string("attention: ") + label + " relative L2="
                                 + std::to_string(relative));
    }
}

void run_case(cublasHandle_t handle, int T, int C, int H) {
    const int tokens = T*C, scores = H*T*T;
    std::mt19937 rng(1107 + T);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<B> input(3*tokens), upstream(tokens);
    for (auto& x : input) x = __float2bfloat16_rn(dist(rng));
    for (auto& x : upstream) x = __float2bfloat16_rn(dist(rng));
    Buffer qkv(3*tokens), p(scores), y(tokens), dy(tokens), dqkv(3*tokens), dp(scores);
    qkv.put(input);
    dy.put(upstream);
    check(cudaMemset(dqkv.ptr, 0xff, 3*tokens * sizeof(B)));  // poison previous gradients
    attend(handle, qkv.ptr, p.ptr, y.ptr, T, C, H);
    attend_backward(handle, qkv.ptr, p.ptr, dy.ptr, dqkv.ptr, dp.ptr, T, C, H);

    const auto output = y.read(), prob = p.read(), grad = dqkv.read(), scratch = dp.read();
    std::vector<double> ref_p(scores), ref_y(tokens), ref_g(3*tokens);
    reference(input, upstream, ref_p, ref_y, ref_g, T, C, H);
    compare("P", prob, ref_p, H*T, T, 0, T);
    compare("Y", output, ref_y, T, C, 0, C);
    compare("dQ", grad, ref_g, T, 3*C, 0, C);
    compare("dK", grad, ref_g, T, 3*C, C, C);
    compare("dV", grad, ref_g, T, 3*C, 2*C, C);
    for (int r = 0; r < H*T; ++r) {
        double sum = 0;
        for (int j = 0; j < T; ++j) {
            const int index = r*T + j;
            sum += as_double(prob[index]);
            if (j > r%T && (as_double(prob[index]) != 0 || as_double(scratch[index]) != 0)) {
                throw std::runtime_error("attention: nonzero masked probability or derivative");
            }
        }
        if (std::abs(sum - 1) > 0.004) throw std::runtime_error("attention: invalid row sum");
    }

    // Mutate the suffix. Its equal Q and K give scores >= 362, beyond expf range.
    const int cut = T / 2;
    std::fill(input.begin() + cut*3*C, input.end(), __float2bfloat16_rn(8.0f));
    qkv.put(input);
    attend(handle, qkv.ptr, p.ptr, y.ptr, T, C, H);
    const auto changed = y.read();
    for (int i = 0; i < cut*C; ++i) {
        if (as_double(changed[i]) != as_double(output[i])) {
            throw std::runtime_error("attention: prefix depends on a future token");
        }
    }
    for (int i = cut*C; i < tokens; ++i) {
        if (!(std::abs(as_double(changed[i]) - 8.0) < 0.07)) {
            throw std::runtime_error("attention: unstable softmax for large logits");
        }
    }
}

}  // namespace

void test_attention() {
    Handle handle;
    run_case(handle.h, 19, 96, 3);   // odd sequence, non-square, 32-wide heads
    run_case(handle.h, 64, 128, 2);  // 64-wide heads
    run_case(handle.h, 97, 64, 2);
    run_case(handle.h, 145, 64, 1);
    run_case(handle.h, 512, 64, 2);
}

}  // namespace wish
