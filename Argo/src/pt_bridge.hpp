#pragma once
#include "decoder.hpp"
#include <vector>

namespace argo::pt {
// Pointers refer to exactly batch*seq host elements. Output NLL is unscaled.
// Signed coefficients multiply the token NLL gradient (no implicit reduction).
// These views are borrowed only during a single synchronous decoder call.
// The provider emits row-major logits for physical positions [first,first+rows).
struct Teacher {
    float temperature=1, lambda=0;
    virtual void read(int first,int rows,int vocab,float* dst) const=0;
    virtual ~Teacher()=default;
};
struct LogitSink {
    virtual void accept(int first,int rows,int vocab,const double* values)=0;
    virtual ~LogitSink()=default;
};
struct Micro {
    const uint16_t* input;
    const uint16_t* labels;
    const float* coefficient;
    const float* projection_grad=nullptr; // optional [tokens,projection], already reduced
    const Teacher* teacher=nullptr;
    LogitSink* sink=nullptr; // read-only diagnostic/generation path, not a loss
};
struct Evaluation { std::vector<float> nll; };
// Caller validates IDs, cardinality and objective before invoking a backend.
}
