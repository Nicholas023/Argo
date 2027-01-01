#pragma once
#include <cstddef>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <string>
#include <vector>

namespace argo {
namespace pt { struct Micro; struct Evaluation; struct Adapter; struct Enabled { int projection=0; const Adapter* adapter=nullptr; bool distill=false; }; }
struct Config {
    int vocab=0, layers=0, width=0, heads=0, kv_heads=0, ffn=0;
    int batch=1, seq=0, chunk=0, keep=0, accum=1;
    bool full=false;
    float eps=1e-6f, theta=10000.f, lr=1e-4f, decay=.01f;
    float beta=.5f, rho=.98f, opt_eps=1e-9f, clip=1.f;
    uint64_t seed=2026, steps=0, warmup=0, budget=0;
    void validate() const;
    int tokens() const { return batch * seq; }
    int dim() const { return width / heads; }
    int kv() const { return dim() * kv_heads; }
    std::string signature() const;
};
Config load_config(const std::string& path);
struct Span { std::string name; void* data; size_t bytes; };
struct Result { float loss,norm,scale; int forwards,backwards; };

// state() is ordered, device-resident, and excludes ephemeral gradients.
class Decoder {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    static size_t planned_bytes(const Config&,pt::Enabled);
    explicit Decoder(const Config&);
    Decoder(const Config&, pt::Enabled); // separate static plan; ordinary runs pay no extra arena bytes
    pt::Evaluation score(pt::Micro);
    std::vector<double> project(pt::Micro); // [tokens,projection], without pooling
    Result update(const std::vector<pt::Micro>&, uint64_t step, float lr);
    ~Decoder();
    // Adapter plans keep immutable base blocks separate from trainable state().
    std::vector<Span> base();
    void validate_base();
    std::vector<Span> weights();
    std::vector<Span> state();
    void trainable(const std::vector<uint8_t>& mask); // unique weights() order; PT only
    std::vector<Span> gradients();
    Result update(const uint16_t* tokens, uint64_t step, float lr);
    float evaluate(const uint16_t* tokens);
    size_t bytes() const;
};
void describe(const Config&, std::ostream&);
} // namespace argo
