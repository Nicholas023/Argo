// Old N+1 token stream and explicit pt::Enabled micro-batches must produce
// the same update. Only this equivalence is tested here.
#include "decoder.hpp"
#include "pt_bridge.hpp"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using Bytes = std::vector<char>;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

Bytes readback(const std::vector<argo::Span>& spans) {
    Bytes bytes;
    for (const auto& span : spans) {
        const size_t offset = bytes.size();
        bytes.resize(offset + span.bytes);
        const cudaError_t error = cudaMemcpy(bytes.data() + offset, span.data, span.bytes,
                                             cudaMemcpyDeviceToHost);
        require(error == cudaSuccess,
                std::string("cudaMemcpy failed: ") + cudaGetErrorString(error));
    }
    return bytes;
}

// Compare span descriptors first so a shape/order mismatch cannot hide behind
// equal payload lengths, then compare every byte of the concatenated spans.
void require_same(const std::string& what, const std::vector<argo::Span>& a,
                  const std::vector<argo::Span>& b) {
    require(a.size() == b.size(), what + ": span count differs");
    for (size_t i = 0; i < a.size(); ++i) {
        require(a[i].name == b[i].name,
                what + ": span name differs at index " + std::to_string(i));
        require(a[i].bytes == b[i].bytes,
                what + ": span size differs for " + a[i].name);
    }
    const Bytes x = readback(a);
    const Bytes y = readback(b);
    if (x != y) {
        size_t i = 0;
        while (i < x.size() && i < y.size() && x[i] == y[i]) ++i;
        throw std::runtime_error(what + ": byte mismatch at offset " + std::to_string(i));
    }
}

uint32_t bits(float value) {
    uint32_t result = 0;
    std::memcpy(&result, &value, sizeof(result));
    return result;
}

void check_config(const std::string& path) {
    const argo::Config config = argo::load_config(path);
    require(config.accum >= 1, "configuration must define at least one micro-batch");
    require(config.tokens() > 0, "configuration must define positions");
    require(config.steps >= 1, "configuration must allow an update");
    const size_t n = size_t(config.tokens());
    // Same deterministic N+1 stream as decoder_test.cpp: accum consecutive
    // windows of n input tokens plus one look-ahead token each.
    std::vector<uint16_t> stream(n * size_t(config.accum) + 1);
    for (size_t i = 0; i < stream.size(); ++i)
        stream[i] = uint16_t((i % 7 == 0 ? 5 : i * 73 + i * i * 13 + 17) % config.vocab);

    // The explicit post-training path must put the legacy per-position head
    // factor 1/(n*accum) on every physical target position. Compute it with
    // the same integer product and float reciprocal as the legacy head.
    const float coefficient = 1.f / float(config.tokens() * config.accum);
    const std::vector<float> coefficients(n, coefficient);
    std::vector<argo::pt::Micro> micros;
    micros.reserve(size_t(config.accum));
    for (int i = 0; i < config.accum; ++i) {
        const size_t offset = size_t(i) * n;
        // Input is the left n tokens of window i; labels are its right n tokens,
        // exactly the old shift ids[offset+1 .. offset+n].
        argo::pt::Micro micro{stream.data() + offset, stream.data() + offset + 1,
                              coefficients.data(), nullptr, nullptr, nullptr};
        require(micro.input[0] == stream[offset] &&
                micro.labels[0] == stream[offset + 1] &&
                micro.input[n - 1] == stream[offset + n - 1] &&
                micro.labels[n - 1] == stream[offset + n],
                "micro-batch is not aligned with the legacy N+1 window");
        micros.push_back(micro);
    }

    // Same Config and seed; the only difference is the explicit pt::Enabled plan.
    argo::Decoder legacy(config);
    argo::pt::Enabled enabled{0, nullptr, false};
    argo::Decoder streamed(config, enabled);

    const Bytes initial = readback(legacy.state());
    require_same("initialization", legacy.state(), streamed.state());

    const argo::Result old_result = legacy.update(stream.data(), 1, config.lr);
    const argo::Result new_result = streamed.update(micros, 1, config.lr);

    require(std::isfinite(old_result.loss) && std::isfinite(new_result.loss) &&
            std::isfinite(old_result.norm) && std::isfinite(new_result.norm) &&
            old_result.norm > 0.f && new_result.norm > 0.f &&
            old_result.scale > 0.f && old_result.scale <= 1.f &&
            new_result.scale > 0.f && new_result.scale <= 1.f,
            "invalid update result");

    // The legacy path divides the float per-micro sum by n and accum; the new
    // path sums double(weighted per-token NLL). Only the loss permits this
    // float-reduction tolerance; gradients, state, norm and clip are exact.
    const float loss_tolerance = 1e-5f * std::max(1.f, std::abs(old_result.loss));
    const float loss_difference = std::abs(old_result.loss - new_result.loss);
    require(loss_difference <= loss_tolerance,
            "loss differs: legacy=" + std::to_string(old_result.loss) +
            " new=" + std::to_string(new_result.loss) +
            " diff=" + std::to_string(loss_difference) +
            " tol=" + std::to_string(loss_tolerance));
    require(bits(old_result.norm) == bits(new_result.norm), "gradient norm bits differ");
    require(bits(old_result.scale) == bits(new_result.scale), "clip scale bits differ");

    require_same("gradients", legacy.gradients(), streamed.gradients());
    require_same("state after update", legacy.state(), streamed.state());
    require(readback(legacy.state()) != initial, "update left state unchanged");

    std::cout << "[OK] " << path << " (n=" << n << ", accum=" << config.accum
              << "): initialization/gradients/state/norm/clip identical; loss diff="
              << loss_difference << " tol=" << loss_tolerance << "\n";
}
} // namespace

int main(int argc, char** argv) try {
    require(argc == 2 || argc == 3, "usage: pt_stream_test <config> [second-config]");
    for (int i = 1; i < argc; ++i) check_config(argv[i]);
    std::cout << "[OK] legacy N+1 stream and pt::Enabled micro-batches agree\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
