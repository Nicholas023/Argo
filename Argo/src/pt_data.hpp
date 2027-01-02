#pragma once
#include "pt_bridge.hpp"
#include <map>
#include <stdexcept>

namespace argo::pt {
inline void require(bool ok,const std::string& reason) {
    if(!ok) throw std::invalid_argument(reason);
}

struct Row {
    uint32_t id, task, group, candidate;
    std::vector<uint16_t> tokens;
    std::vector<float> weights; // indexed by target, not by the position predicting it
};
struct Corpus {
    std::string digest, tokenizer, format;
    std::vector<Row> rows;
    static Corpus load(const std::string& path,const Config& c,bool scoring,bool ranking=false,bool vector_task=false,bool prompts=false);
};

// Host-only answer key. Neither Batch nor the sampler can see these tokens.
struct AnswerKey {
    using Tokens=std::vector<uint16_t>;
    std::map<uint32_t,std::vector<Tokens>> answers;
    std::string digest;
    bool fixed=false;
    static AnswerKey load(const std::string& path,const Corpus& data,const Config& c,int limit,int eos);
    bool matches(const Row& generated,size_t prompt,bool ended_eos) const;
};

struct Batch {
    std::vector<uint16_t> input, labels;
    std::vector<float> coefficient;
    std::vector<const Row*> rows; // borrows Corpus rows; empty tail lanes omitted
    size_t targets=0;
    double mass=0;
    Batch(const Config& c,const std::vector<const Row*>& records);
    Micro view() const {return {input.data(),labels.data(),coefficient.data()};}
};
// Validation reduces raw NLL and raw weight, never averages microbatch means.
struct Metric {
    double numerator=0,mass=0;
    uint64_t count=0;
    void add(const Batch&,const Evaluation&);
    double mean() const;
};
struct Update {
    std::vector<Batch> batches;
    double mass=0;
    uint64_t targets=0;
    Update(const Config& c,const Corpus& data,uint64_t cursor);
    std::vector<Micro> views() const;
};
struct Progress {
    uint64_t step=0,samples=0,physical=0,targets=0;
    static Progress recover(const Config&,const Corpus&,uint64_t step,uint64_t samples);
};
} // namespace argo::pt
