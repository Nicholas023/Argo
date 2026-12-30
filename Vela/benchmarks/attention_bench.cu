// Vela native attention benchmark: one standalone C++17 CUDA source file.
// Uses only the public vela/attention.hpp interface; no Python or PyTorch.
// Build with the Vela library objects, for example:
//   nvcc -std=c++17 -O3 -arch=sm_86 -Iinclude benchmarks/attention_bench.cu <vela objects> -o build/vela_bench.exe
// Command line: vela_bench.exe B T [iterations]  (B limited by grid.z and Q offset, T=1..8192, iterations=1..1000, default 10)
#include <vela/attention.hpp>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using vela::BFloat16;
using U64 = unsigned long long;

constexpr int kQueryHeads = 12;
constexpr int kKvHeads = 4;
constexpr int kHeadDim = 64;
constexpr int kMaxBatch = vela::Limits::grid_z;
constexpr int kMaxSeq = vela::Limits::sequence;
constexpr int kDefaultIters = 10;
constexpr int kMaxIters = 1000;
constexpr int kWarmup = 3;
constexpr int kOracleMaxSeq = 512;
constexpr std::uint64_t kSeed = 0x56454C415F42454EULL; // nonzero fixed seed

U64 widen(std::uint64_t value) { return static_cast<U64>(value); }

void usage() {
    std::fprintf(stderr,
        "usage: vela_bench.exe B T [iterations]\n"
        "  B in [1,%d], T in [1,%d], iterations in [1,%d] (default %d)\n"
        "  fixed Q=%d KV=%d D=%d, causal, deterministic, contiguous BTHD BF16\n",
        kMaxBatch, kMaxSeq, kMaxIters, kDefaultIters, kQueryHeads, kKvHeads, kHeadDim);
}

void check(cudaError_t error, const char* what) {
    if (error != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(error));
}

bool parse_uint(const char* text, long long& value) {
    if (!text || !*text) return false;
    value = 0;
    for (const char* p = text; *p; ++p) {
        if (*p < '0' || *p > '9') return false;
        value = value * 10 + (*p - '0');
        if (value > 1000000000LL) return false;
    }
    return true;
}

struct SplitMix64 {
    std::uint64_t state;
    explicit SplitMix64(std::uint64_t seed) : state(seed) {}
    std::uint64_t next() {
        std::uint64_t z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    float uniform_signed() {
        const float unit = static_cast<float>(static_cast<std::uint32_t>(next() >> 40)) * (1.0f / 8388608.0f);
        return unit - 1.0f; // [-1, 1), 24 random bits
    }
};

void fill_random(std::vector<BFloat16>& values, SplitMix64& rng) {
    for (BFloat16& value : values) value = __float2bfloat16_rn(rng.uniform_signed());
}

template <typename T>
class DevBuffer {
public:
    explicit DevBuffer(std::size_t count) : ptr_(nullptr), count_(count) {
        check(cudaMalloc(reinterpret_cast<void**>(&ptr_), count * sizeof(T)), "cudaMalloc");
    }
    ~DevBuffer() { if (ptr_) cudaFree(ptr_); }
    DevBuffer(const DevBuffer&) = delete;
    DevBuffer& operator=(const DevBuffer&) = delete;
    T* get() const noexcept { return ptr_; }
    std::size_t count() const noexcept { return count_; }
    std::size_t bytes() const noexcept { return count_ * sizeof(T); }
    void clear() const { check(cudaMemset(ptr_, 0, bytes()), "cudaMemset clear"); }
private:
    T* ptr_;
    std::size_t count_;
};

template <typename T>
void upload(const DevBuffer<T>& buffer, const std::vector<T>& host) {
    check(cudaMemcpy(buffer.get(), host.data(), buffer.bytes(), cudaMemcpyHostToDevice), "cudaMemcpy H2D");
}

template <typename T>
std::vector<T> download(const DevBuffer<T>& buffer) {
    std::vector<T> host(buffer.count());
    check(cudaMemcpy(host.data(), buffer.get(), buffer.bytes(), cudaMemcpyDeviceToHost), "cudaMemcpy D2H");
    return host;
}

class CudaEvent {
public:
    CudaEvent() { check(cudaEventCreate(&event_), "cudaEventCreate"); }
    ~CudaEvent() { if (event_) cudaEventDestroy(event_); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;
    CudaEvent(CudaEvent&& other) noexcept : event_(other.event_) { other.event_ = nullptr; }
    CudaEvent& operator=(CudaEvent&&) = delete;
    void record(cudaStream_t stream = nullptr) { check(cudaEventRecord(event_, stream), "cudaEventRecord"); }
    void synchronize() const { check(cudaEventSynchronize(event_), "cudaEventSynchronize"); }
    double elapsed_ms(const CudaEvent& start) const {
        float ms = 0.0f;
        check(cudaEventElapsedTime(&ms, start.event_, event_), "cudaEventElapsedTime");
        return static_cast<double>(ms);
    }
private:
    cudaEvent_t event_ = nullptr;
};

template <typename T> struct RawBits;
template <> struct RawBits<BFloat16> {
    using type = std::uint16_t;
    static constexpr type kExponent = 0x7F80u;
    static constexpr type kMagnitude = 0x7FFFu;
};
template <> struct RawBits<float> {
    using type = std::uint32_t;
    static constexpr type kExponent = 0x7F800000u;
    static constexpr type kMagnitude = 0x7FFFFFFFu;
};

struct Stats {
    std::size_t count = 0;
    std::size_t nonzero = 0;
    bool finite = true;
    bool varied = false;
};

template <typename T>
Stats inspect(const std::vector<T>& values) {
    using U = typename RawBits<T>::type;
    Stats s;
    s.count = values.size();
    U first = 0;
    bool have_first = false;
    for (const T& value : values) {
        U bits = 0;
        std::memcpy(&bits, &value, sizeof bits);
        if ((bits & RawBits<T>::kExponent) == RawBits<T>::kExponent) s.finite = false;
        if ((bits & RawBits<T>::kMagnitude) != 0) ++s.nonzero;
        if (!have_first) {
            first = bits;
            have_first = true;
        } else if (bits != first) {
            s.varied = true;
        }
    }
    return s;
}

struct ErrorStats {
    double max_abs = 0.0;
    double max_rel = 0.0;
};

inline float as_float(BFloat16 value) { return __bfloat162float(value); }
inline float as_float(float value) { return value; }

template <typename T>
ErrorStats errors(const std::vector<T>& got, const std::vector<T>& ref) {
    if (got.size() != ref.size()) throw std::runtime_error("oracle comparison size mismatch");
    ErrorStats e;
    for (std::size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(as_float(got[i]));
        const double r = static_cast<double>(as_float(ref[i]));
        if (!std::isfinite(g) || !std::isfinite(r)) {
            e.max_abs = e.max_rel = std::numeric_limits<double>::infinity();
            return e;
        }
        const double diff = std::fabs(g - r);
        e.max_abs = std::max(e.max_abs, diff);
        e.max_rel = std::max(e.max_rel, diff / std::max(std::fabs(r), 1e-6));
    }
    return e;
}

vela::ForwardArgs forward_args(const DevBuffer<BFloat16>& q, const DevBuffer<BFloat16>& k,
                              const DevBuffer<BFloat16>& v, BFloat16* output, float* lse) {
    vela::ForwardArgs args{};
    args.q = q.get();
    args.k = k.get();
    args.v = v.get();
    args.output = output;
    args.lse = lse;
    // workspace=nullptr, workspace_bytes=0, stream=nullptr (default stream)
    return args;
}

vela::BackwardArgs backward_args(const DevBuffer<BFloat16>& q, const DevBuffer<BFloat16>& k,
                                  const DevBuffer<BFloat16>& v, const DevBuffer<BFloat16>& output,
                                  const DevBuffer<float>& lse, const DevBuffer<BFloat16>& grad_output,
                                  BFloat16* grad_q, BFloat16* grad_k, BFloat16* grad_v,
                                  void* workspace, std::size_t workspace_bytes) {
    vela::BackwardArgs args{};
    args.q = q.get();
    args.k = k.get();
    args.v = v.get();
    args.output = output.get();
    args.lse = lse.get();
    args.grad_output = grad_output.get();
    args.grad_q = grad_q;
    args.grad_k = grad_k;
    args.grad_v = grad_v;
    args.workspace = workspace;
    args.workspace_bytes = workspace_bytes;
    args.stream = nullptr;
    return args;
}

struct Outputs {
    std::vector<BFloat16> o;
    std::vector<float> lse;
    std::vector<BFloat16> dq;
    std::vector<BFloat16> dk;
    std::vector<BFloat16> dv;
};

// Clears O, LSE, dQ, dK, dV and workspace before running forward and backward.
Outputs cleared_run(const vela::AttentionPlan& plan, const DevBuffer<BFloat16>& q,
                    const DevBuffer<BFloat16>& k, const DevBuffer<BFloat16>& v,
                    DevBuffer<BFloat16>& o, DevBuffer<float>& lse,
                    const DevBuffer<BFloat16>& grad_output, DevBuffer<BFloat16>& dq,
                    DevBuffer<BFloat16>& dk, DevBuffer<BFloat16>& dv,
                    DevBuffer<unsigned char>& workspace) {
    o.clear();
    lse.clear();
    dq.clear();
    dk.clear();
    dv.clear();
    workspace.clear();
    const vela::ForwardArgs fwd = forward_args(q, k, v, o.get(), lse.get());
    const vela::BackwardArgs bwd = backward_args(q, k, v, o, lse, grad_output, dq.get(), dk.get(),
                                                 dv.get(), workspace.get(), workspace.bytes());
    plan.forward(fwd);
    plan.backward(bwd);
    check(cudaDeviceSynchronize(), "validation synchronize");
    Outputs out;
    out.o = download(o);
    out.lse = download(lse);
    out.dq = download(dq);
    out.dk = download(dk);
    out.dv = download(dv);
    return out;
}

template <typename T>
void report_check(const char* name, const std::vector<T>& first, const std::vector<T>& second, bool& ok, bool expect_zero = false) {
    const Stats s = inspect(first);
    const bool same = first.size() == second.size() &&
        std::memcmp(first.data(), second.data(), first.size() * sizeof(T)) == 0;
    const bool pass = s.finite && same && (expect_zero ? s.nonzero == 0 : s.nonzero > 0 && s.varied);
    std::printf("  %-3s %s finite=%d nonzero_elems=%llu/%llu varied=%d bitwise_identical=%d\n",
                name, pass ? "PASS" : "FAIL", s.finite ? 1 : 0, widen(s.nonzero), widen(s.count),
                s.varied ? 1 : 0, same ? 1 : 0);
    ok = ok && pass;
}

struct Summary {
    double median_ms = 0.0;
    double p95_ms = 0.0;
};

Summary summarize(std::vector<double> samples) {
    std::sort(samples.begin(), samples.end());
    const std::size_t n = samples.size();
    Summary s;
    s.median_ms = (n % 2) ? samples[n / 2] : 0.5 * (samples[n / 2 - 1] + samples[n / 2]);
    const std::size_t rank = (95 * n + 99) / 100; // ceil(0.95*n), nearest-rank
    s.p95_ms = samples[rank - 1];
    return s;
}

void print_timing(const char* name, const std::vector<double>& samples) {
    const Summary s = summarize(samples);
    std::printf("  %-10s median_ms=%.4f p95_ms=%.4f\n", name, s.median_ms, s.p95_ms);
}

void run_benchmark(int batch, int sequence, int iterations) {
    int device = 0;
    check(cudaGetDevice(&device), "cudaGetDevice");
    cudaDeviceProp properties{};
    check(cudaGetDeviceProperties(&properties, device), "cudaGetDeviceProperties");
    int runtime_version = 0;
    check(cudaRuntimeGetVersion(&runtime_version), "cudaRuntimeGetVersion");

    const std::size_t bt = static_cast<std::size_t>(batch) * static_cast<std::size_t>(sequence);
    const std::size_t q_elements = bt * kQueryHeads * kHeadDim;
    const std::size_t kv_elements = bt * kKvHeads * kHeadDim;
    const std::size_t row_elements = bt * kQueryHeads;

    vela::AttentionConfig config;
    config.batch_size = batch;
    config.sequence_length = sequence;
    config.query_heads = kQueryHeads;
    config.kv_heads = kKvHeads;
    config.head_dim = kHeadDim;
    config.causal = true;
    config.deterministic = true;
    config.query_stride = 0;
    config.kv_stride = 0;
    vela::AttentionPlan plan(config);
    const std::size_t workspace_bytes = plan.workspace_bytes();

    const U64 q_bytes = widen(q_elements * sizeof(BFloat16));
    const U64 k_bytes = widen(kv_elements * sizeof(BFloat16));
    const U64 v_bytes = k_bytes;
    const U64 o_bytes = q_bytes;
    const U64 lse_bytes = widen(row_elements * sizeof(float));
    const U64 grad_output_bytes = q_bytes;
    const U64 grad_q_bytes = q_bytes;
    const U64 grad_k_bytes = k_bytes;
    const U64 grad_v_bytes = k_bytes;
    const U64 tensor_total = q_bytes + k_bytes + v_bytes + o_bytes + lse_bytes + grad_output_bytes +
                             grad_q_bytes + grad_k_bytes + grad_v_bytes;

    std::printf("Vela attention benchmark (native C++17 CUDA)\n");
    std::printf("device: %s (SM %d.%d), CUDA runtime %d.%d, runtime device=%d\n",
                properties.name, properties.major, properties.minor, runtime_version / 1000,
                (runtime_version / 10) % 100, device);
    std::printf("shape: B=%d T=%d Q=%d KV=%d D=%d causal=1 deterministic=1 contiguous=BTHD BF16\n",
                batch, sequence, kQueryHeads, kKvHeads, kHeadDim);
    std::printf("inputs: fixed SplitMix64 seed=0x%016llx, uniform [-1,1] BF16 q,k,v,grad_output\n",
                widen(kSeed));
    std::printf("iterations=%d warmup=%d stream=default\n", iterations, kWarmup);
    std::printf("requested_tensor_bytes (exact storage requested, not a memory peak):\n");
    std::printf("  q=%llu k=%llu v=%llu output=%llu lse=%llu grad_output=%llu grad_q=%llu grad_k=%llu grad_v=%llu\n",
                q_bytes, k_bytes, v_bytes, o_bytes, lse_bytes, grad_output_bytes, grad_q_bytes,
                grad_k_bytes, grad_v_bytes);
    std::printf("  total_tensor_bytes=%llu\n", tensor_total);
    std::printf("workspace_bytes=%llu (plan.workspace_bytes(), allocated once and caller-owned)\n",
                widen(workspace_bytes));

    DevBuffer<BFloat16> q(q_elements), k(kv_elements), v(kv_elements), o(q_elements),
                       grad_output(q_elements), dq(q_elements);
    DevBuffer<BFloat16> dk(kv_elements), dv(kv_elements);
    DevBuffer<float> lse(row_elements);
    DevBuffer<unsigned char> workspace(workspace_bytes);

    {
        std::vector<BFloat16> host_q(q_elements), host_k(kv_elements), host_v(kv_elements),
                                   host_grad(q_elements);
        SplitMix64 rng(kSeed);
        fill_random(host_q, rng);
        fill_random(host_k, rng);
        fill_random(host_v, rng);
        fill_random(host_grad, rng);
        upload(q, host_q);
        upload(k, host_k);
        upload(v, host_v);
        upload(grad_output, host_grad);
        check(cudaDeviceSynchronize(), "input upload synchronize");
    }

    std::printf("validation: two runs; O,LSE,dQ,dK,dV and workspace zeroed before each run; raw-bit compare\n");
    const Outputs first = cleared_run(plan, q, k, v, o, lse, grad_output, dq, dk, dv, workspace);
    const Outputs second = cleared_run(plan, q, k, v, o, lse, grad_output, dq, dk, dv, workspace);
    bool ok = true;
    report_check("O", first.o, second.o, ok);
    report_check("LSE", first.lse, second.lse, ok);
    report_check("dQ", first.dq, second.dq, ok, sequence == 1);
    report_check("dK", first.dk, second.dk, ok, sequence == 1);
    report_check("dV", first.dv, second.dv, ok);
    if (!ok) throw std::runtime_error("validation failed");
    std::printf("validation: PASS\n");

    const vela::ForwardArgs fwd = forward_args(q, k, v, o.get(), lse.get());
    const vela::BackwardArgs bwd = backward_args(q, k, v, o, lse, grad_output, dq.get(), dk.get(),
                                                 dv.get(), workspace.get(), workspace.bytes());
    for (int i = 0; i < kWarmup; ++i) {
        plan.forward(fwd);
        plan.backward(bwd);
    }
    check(cudaDeviceSynchronize(), "warmup synchronize");
    check(cudaGetLastError(), "warmup completion");

    std::vector<double> forward_ms, backward_ms, total_ms;
    {
        std::vector<CudaEvent> start(iterations), mid(iterations), stop(iterations);
        for (int i = 0; i < iterations; ++i) {
            start[i].record();
            plan.forward(fwd);
            mid[i].record();
            plan.backward(bwd);
            stop[i].record();
        }
        stop[iterations - 1].synchronize();
        check(cudaGetLastError(), "timing completion");
        for (int i = 0; i < iterations; ++i) {
            forward_ms.push_back(mid[i].elapsed_ms(start[i]));
            backward_ms.push_back(stop[i].elapsed_ms(mid[i]));
            total_ms.push_back(stop[i].elapsed_ms(start[i]));
        }
    }
    std::printf("timing_ms (CUDA events; iterations=%d warmup=%d; median=middle/avg-middle, p95=nearest-rank ceil(0.95*n)):\n",
                iterations, kWarmup);
    print_timing("forward", forward_ms);
    print_timing("backward", backward_ms);
    print_timing("total", total_ms);
    std::printf("  total is the outer start/stop event span per iteration, not a sum of medians\n");

    if (sequence <= kOracleMaxSeq) {
        DevBuffer<BFloat16> output_ref(q_elements);
        DevBuffer<float> lse_ref(row_elements);
        const vela::ForwardArgs ref_fwd = forward_args(q, k, v, output_ref.get(), lse_ref.get());
        o.clear();
        lse.clear();
        plan.forward(fwd);
        plan.forward_reference(ref_fwd);
        check(cudaDeviceSynchronize(), "oracle capture synchronize");
        const std::vector<BFloat16> o_host = download(o);
        const std::vector<BFloat16> o_ref_host = download(output_ref);
        const std::vector<float> lse_host = download(lse);
        const std::vector<float> lse_ref_host = download(lse_ref);
        const ErrorStats o_err = errors(o_host, o_ref_host);
        const ErrorStats lse_err = errors(lse_host, lse_ref_host);
        if (!std::isfinite(o_err.max_abs) || !std::isfinite(o_err.max_rel) ||
            !std::isfinite(lse_err.max_abs) || !std::isfinite(lse_err.max_rel))
            throw std::runtime_error("forward_reference comparison is non-finite");
        const U64 oracle_aux_bytes = q_bytes + lse_bytes;
        std::printf("oracle (T<=%d): same q,k,v; forward_reference FP32 oracle; aux buffers not in main tensor total\n",
                    kOracleMaxSeq);
        std::printf("  oracle_aux_bytes: output_ref=%llu lse_ref=%llu total=%llu\n",
                    o_bytes, lse_bytes, oracle_aux_bytes);
        std::printf("  error_vs_forward_reference: O max_abs=%.6g max_rel=%.6g | LSE max_abs=%.6g max_rel=%.6g (max_rel den=max(abs(ref),1e-6))\n",
                    o_err.max_abs, o_err.max_rel, lse_err.max_abs, lse_err.max_rel);
        for (int i = 0; i < kWarmup; ++i) plan.forward_reference(ref_fwd);
        check(cudaDeviceSynchronize(), "oracle warmup synchronize");
        std::vector<double> reference_ms;
        CudaEvent start, stop;
        for (int i = 0; i < iterations; ++i) {
            start.record();
            plan.forward_reference(ref_fwd);
            stop.record();
            stop.synchronize();
            reference_ms.push_back(stop.elapsed_ms(start));
        }
        check(cudaGetLastError(), "oracle timing completion");
        std::printf("oracle_timing_ms (CUDA events; iterations=%d warmup=%d; forward_reference only):\n",
                    iterations, kWarmup);
        print_timing("reference", reference_ms);
    } else {
        std::printf("oracle: skipped (T=%d > %d)\n", sequence, kOracleMaxSeq);
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3 || argc > 4) {
        usage();
        return 2;
    }
    long long batch = 0, sequence = 0, iterations = kDefaultIters;
    if (!parse_uint(argv[1], batch) || !parse_uint(argv[2], sequence) ||
        (argc == 4 && !parse_uint(argv[3], iterations))) {
        std::fprintf(stderr, "vela_bench: arguments must be unsigned decimal integers\n");
        usage();
        return 2;
    }
    if (sequence < 1 || sequence > kMaxSeq || batch < 1 ||
        batch > vela::Limits::max_batch(static_cast<int>(sequence), kQueryHeads) ||
        iterations < 1 || iterations > kMaxIters) {
        std::fprintf(stderr, "vela_bench: argument out of range\n");
        usage();
        return 2;
    }
    try {
        run_benchmark(static_cast<int>(batch), static_cast<int>(sequence), static_cast<int>(iterations));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "vela_bench: ERROR: %s\n", error.what());
        return 1;
    }
    return 0;
}
