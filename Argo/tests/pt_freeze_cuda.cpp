// PT09 CUDA freeze check. Host C++17 main; link with argo_decoder.
// Mirrors tests/pt_freeze_test.cpp, but every model buffer lives in the CUDA
// Decoder's device-resident arena: state(), weights() and gradients() spans
// are read through cudaMemcpy DeviceToHost and are never treated as host memory.
#include "decoder.hpp"
#include "pt_select.hpp"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

using namespace argo;
using namespace argo::pt;

namespace {
void cuda_check(cudaError_t e) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e));
}
void insist(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}
float bf16_at(const uint8_t* bytes, size_t index) {
    uint16_t bits = 0;
    std::memcpy(&bits, bytes + 2 * index, sizeof(bits));
    const uint32_t word = uint32_t(bits) << 16;
    float value = 0.f;
    std::memcpy(&value, &word, sizeof(value));
    return value;
}
void insist_device(const Span& span) {
    cudaPointerAttributes attributes{};
    cuda_check(cudaPointerGetAttributes(&attributes, span.data));
#if CUDART_VERSION >= 10000
    const bool device = attributes.type == cudaMemoryTypeDevice;
#else
    const bool device = attributes.memoryType == cudaMemoryTypeDevice;
#endif
    insist(device, "span is not device memory: " + span.name);
}
std::vector<uint8_t> device_bytes(const Span& span) {
    insist_device(span);
    std::vector<uint8_t> out(span.bytes);
    if (span.bytes) cuda_check(cudaMemcpy(out.data(), span.data, span.bytes, cudaMemcpyDeviceToHost));
    return out;
}
using Dump = std::map<std::string, std::vector<uint8_t>>;
Dump snapshot(Decoder& model) {
    Dump out;
    for (const Span& span : model.state()) {
        insist(!out.count(span.name), "duplicate state span: " + span.name);
        out.emplace(span.name, device_bytes(span));
    }
    return out;
}
void check() {
    Config c;
    c.layers = 3;
    c.heads = c.kv_heads = 1;
    c.width = 64;
    c.vocab = 64;
    c.ffn = 32;
    c.seq = 8;
    c.steps = 5;
    c.chunk = 5;
    c.clip = .01f;
    c.decay = .2f;
    c.validate();

    Decoder full(c, pt::Enabled{});
    Decoder partial(c, pt::Enabled{});

    const std::vector<uint16_t> ids{1, 3, 4, 19, 5, 8, 11, 7};
    const std::vector<uint16_t> labels{3, 4, 19, 5, 8, 11, 7, 2};
    const std::vector<float> coefficient{0, 0, .25f, 0, .25f, .125f, .125f, .25f};
    const Micro micro{ids.data(), labels.data(), coefficient.data()};
    const std::vector<Micro> batch{micro};

    // A full update before freezing must create live nonzero PEM/residual state;
    // a zero-initialized fixture would not prove that frozen state is preserved.
    full.update(batch, 1, .002f);
    partial.update(batch, 1, .002f);
    const Dump before = snapshot(partial);
    insist(snapshot(full) == before, "full and frozen baselines differ after warmup");
    for (const char* key : {"layer.1.down.pem", "layer.1.down.residual"}) {
        const auto found = before.find(key);
        insist(found != before.end(), std::string("missing warmup state: ") + key);
        insist(std::any_of(found->second.begin(), found->second.end(),
                           [](uint8_t v) { return v != 0; }),
               std::string("warmup left zero state: ") + key);
    }

    const std::vector<Span> weights = partial.weights();
    const Selection selection(weights, "layer.0.qkv,layer.2.down,!layer.1.*");
    insist(selection.mask.size() == weights.size(), "selection mask size mismatch");
    size_t expected_active = 0;
    size_t middle_parameters = 0;
    for (size_t i = 0; i < weights.size(); ++i) {
        const std::string& name = weights[i].name;
        const bool expected = name == "layer.0.qkv" || name == "layer.2.down";
        insist(bool(selection.mask[i]) == expected, "selection mismatch at " + name);
        if (expected) expected_active += weights[i].bytes / 2;
        if (name.rfind("layer.1.", 0) == 0) {
            ++middle_parameters;
            insist(selection.mask[i] == 0, "middle layer parameter is trainable: " + name);
        }
    }
    insist(middle_parameters == 8, "expected eight parameters in the frozen middle layer");
    insist(selection.active == expected_active, "trainable element count mismatch");
    insist(selection.active != 0 && selection.active < selection.total, "selection is not partial");
    partial.trainable(selection.mask);

    // First frozen step against the full model from the same baseline and input.
    const Result all = full.update(batch, 2, .002f);
    const Result actual = partial.update(batch, 2, .002f);
    const std::vector<Span> grads_full = full.gradients();
    const std::vector<Span> grads_part = partial.gradients();
    insist(grads_full.size() == weights.size() && grads_part.size() == weights.size(),
           "gradient span count mismatch");
    double sq_active = 0.0;
    double sq_all = 0.0;
    double upstream_peak = 0.0;
    double upstream_value = 0.0;
    size_t upstream_index = 0;
    for (size_t i = 0; i < weights.size(); ++i) {
        insist(grads_full[i].bytes == weights[i].bytes &&
               grads_part[i].bytes == weights[i].bytes,
               "gradient span bytes mismatch: " + weights[i].name);
        const std::vector<uint8_t> ga = device_bytes(grads_full[i]);
        const std::vector<uint8_t> gb = device_bytes(grads_part[i]);
        if (selection.mask[i]) {
            insist(ga == gb, "active gradient differs from the full model: " + weights[i].name);
        }
        double sq = 0.0;
        for (size_t j = 0; j < ga.size() / 2; ++j) {
            const float g = bf16_at(ga.data(), j);
            insist(std::isfinite(g), "non-finite gradient: " + weights[i].name);
            sq += double(g) * double(g);
            if (weights[i].name == "layer.0.qkv" && std::abs(g) > upstream_peak) {
                upstream_peak = std::abs(g);
                upstream_value = g;
                upstream_index = j;
            }
        }
        sq_all += sq;
        if (selection.mask[i]) sq_active += sq;
    }
    insist(upstream_peak > 1e-6, "frozen middle layer blocked upstream gradient at layer.0.qkv");
    insist(sq_all > sq_active, "frozen parameters did not contribute to the full gradient norm");

    const double reference_active = std::sqrt(sq_active);
    const double reference_all = std::sqrt(sq_all);
    auto close = [](double got, double reference, double relative, const std::string& what) {
        const double error = std::abs(got - reference);
        insist(std::isfinite(got) && error <= 2e-5 + relative * std::max(1.0, std::abs(reference)),
               what + ": got " + std::to_string(got) + " expected " + std::to_string(reference));
    };
    close(double(actual.norm), reference_active, 2e-4, "frozen active gradient norm");
    close(double(all.norm), reference_all, 2e-4, "full gradient norm");
    const double norm_error = std::abs(double(actual.norm) - reference_active);
    const double full_norm_error = std::abs(double(all.norm) - reference_all);
    insist(all.norm > actual.norm, "frozen norm must exclude frozen gradients");
    insist(actual.scale < 1.f && all.scale < actual.scale, "freeze clip fixture not exercised");
    const float expected_scale = actual.norm > c.clip ? c.clip / actual.norm : 1.f;
    insist(std::abs(actual.scale - expected_scale) <= 1e-7f * std::max(1.f, expected_scale),
           "frozen clip scale is not clip/active_norm");
    insist(std::abs(all.loss - actual.loss) <= 2e-5f * std::max(1.f, std::abs(all.loss)),
           "frozen step changed the objective");

    auto state_key = [](const std::string& name, const char* suffix) {
        return name + suffix;
    };
    auto frozen_stable_bytes = [&](const Dump& now, uint64_t step) {
        size_t stable = 0;
        for (size_t i = 0; i < weights.size(); ++i) {
            if (selection.mask[i]) continue;
            for (const char* suffix : {"", ".pem", ".residual"}) {
                const std::string key = state_key(weights[i].name, suffix);
                const auto old_it = before.find(key);
                const auto new_it = now.find(key);
                insist(old_it != before.end() && new_it != now.end(), "missing frozen state: " + key);
                insist(old_it->second == new_it->second,
                       "frozen state drifted after step " + std::to_string(step) + ": " + key);
                stable += old_it->second.size();
            }
        }
        return stable;
    };
    auto changed = [&](const Dump& now, const std::string& key) {
        const auto old_it = before.find(key);
        const auto new_it = now.find(key);
        insist(old_it != before.end() && new_it != now.end(), "missing state: " + key);
        return old_it->second != new_it->second;
    };

    // Steps 2..5 must leave every frozen weight, PEM state and residual bit-stable.
    Dump after = snapshot(partial);
    const size_t stable = frozen_stable_bytes(after, 2);
    insist(changed(after, "layer.0.qkv"), "upstream layer.0.qkv weights did not update");
    insist(changed(after, "layer.0.qkv.pem"), "upstream layer.0.qkv PEM state did not update");
    for (uint64_t step = 3; step <= c.steps; ++step) {
        partial.update(batch, step, .002f);
        after = snapshot(partial);
        frozen_stable_bytes(after, step);
    }

    size_t active_changed_bytes = 0;
    for (size_t i = 0; i < weights.size(); ++i) {
        for (const char* suffix : {"", ".pem", ".residual"}) {
            const std::string key = state_key(weights[i].name, suffix);
            const bool differs = changed(after, key);
            insist(differs == bool(selection.mask[i]), "bad state change: " + key);
            if (differs) active_changed_bytes += after.at(key).size();
        }
    }

    std::cout << std::setprecision(17)
              << "stable_bytes=" << stable
              << " active=" << selection.active
              << " unique=" << selection.total
              << " norm=" << actual.norm
              << " all_norm=" << all.norm
              << " clip_scale=" << actual.scale
              << " full_scale=" << all.scale
              << " upstream_peak=" << upstream_peak
              << " upstream_val=" << upstream_value
              << " upstream_index=" << upstream_index
              << " norm_err=" << norm_error
              << " full_norm_err=" << full_norm_error
              << " loss=" << actual.loss
              << " active_changed_bytes=" << active_changed_bytes
              << " frozen_steps=" << (c.steps - 1)
              << "\n";
}
} // namespace

int main() {
    try {
        check();
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }
}
