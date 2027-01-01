#pragma once
#include "pt_bridge.hpp"

namespace argo::pt {
// Host-only CPU reference for the tiny legal Argo decoder described by Config.
// weights() are BF16 in the canonical argo.weights.v1 order; state() appends
// PEM16 ".pem" (u16) and ".residual" (i8) blocks in parameter order; gradients()
// are raw pre-clip FP64 "name.grad" blocks. Forward and backward arithmetic is
// IEEE double over the exact BF16 parameter values and BF16 RoPE tables.
// This backend is an oracle for small synthetic offline checks, not a CUDA
// implementation or a performance path.
class CpuDecoder {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    explicit CpuDecoder(const Config&,Enabled options={});
    std::vector<double> project(Micro);
    std::vector<double> project64(Micro,const std::vector<double>& parameters) const;
    ~CpuDecoder();
    // Adapter plans keep immutable base blocks separate from trainable state().
    std::vector<Span> base();
    void validate_base();
    std::vector<Span> weights(); // ordered BF16 for argo.weights.v1
    std::vector<Span> state(); // weights and host optimizer state
    void trainable(const std::vector<uint8_t>& mask); // unique weights() order; PT only
    std::vector<Span> gradients();
    // Per-token unweighted NLL in input order; coefficient is ignored.
    // score() rounds to the bridge float; score64() exposes the raw double
    // values for double-precision reference checks.
    Evaluation score(Micro);
    std::vector<double> score64(Micro);
    // Sums coefficient * token-NLL gradients over every Micro without an
    // implicit 1/n or 1/accum factor. Returns the weighted objective in loss,
    // the pre-clip L2 norm, clip scale, and attention forward/backward counts.
    Result update(const std::vector<Micro>&, uint64_t step, float lr);
    size_t bytes() const;

    // Reference helpers used for central-difference checks. parameters()
    // returns stored BF16 parameters (unpacked base blocks first, then active weights).
    // weightedLoss() evaluates sum(coefficient * NLL) for the supplied double
    // parameter vector without quantizing it to BF16.
    // Host differential checks: gradients before tying the input lookup,
    // and a dense parameter oracle for W+sBA. Never modifies model state.
    struct Probe { double loss=0; std::vector<double> nll,dx,grad; };
    Probe probe(const std::vector<double>& parameters, Micro m,
                const std::vector<double>& input={}) const;
    std::vector<double> parameters() const;
    double weightedLoss(const std::vector<double>& parameters, const std::vector<Micro>& micros) const;
    // Clears PEM16 state and residuals, e.g. after overwriting weights() with
    // a pure weights snapshot.
    void resetOptimizer();
};
}
