#include "decoder.hpp"
#include "capabilities.hpp"
#include <cmath>
#include <climits>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <limits>
#include <locale>
#include <set>
#include <sstream>
#include <stdexcept>

namespace argo {
namespace {
template<class C, class Visit> void fields(C& c, Visit visit) {
    // Keep serialization and parsing on the same schema. Budget is a placement limit only.
#define FIELD(k) visit(#k, c.k)
    FIELD(vocab); FIELD(layers); FIELD(width); FIELD(heads); FIELD(kv_heads); FIELD(ffn);
    FIELD(batch); FIELD(seq); FIELD(chunk); FIELD(keep); FIELD(accum); FIELD(full);
    FIELD(eps); FIELD(theta); FIELD(lr); FIELD(decay); FIELD(beta); FIELD(rho);
    FIELD(opt_eps); FIELD(clip); FIELD(seed); FIELD(steps); FIELD(warmup);
#undef FIELD
}
std::string trim(const std::string& s) {
    auto start=s.find_first_not_of(" \t\r");
    return start==s.npos ? "" : s.substr(start,s.find_last_not_of(" \t\r")-start+1);
}
void vela_constraints(const Config& c) {
    using V = caps::Vela;
    const int max_batch=V::max_batch(c.seq,c.heads);
    if (c.batch>max_batch || c.dim()!=V::head_dim)
        throw std::invalid_argument("Vela requires batch<="+std::to_string(max_batch)+
            ", seq<="+std::to_string(V::sequence)+", heads<="+std::to_string(V::heads)+
            ", width/heads="+std::to_string(V::head_dim));
}
}

void Config::validate() const {
    if (!caps::valid_vocab(vocab) || layers<=0 || layers>1024 || width<=0 ||
        heads<=0 || width%heads || kv_heads<=0 || heads%kv_heads || ffn<8 || ffn%8 || batch<=0 || seq<=0)
        throw std::invalid_argument("invalid decoder shape: check GQA divisibility, dimensions and vocabulary");
    vela_constraints(*this);
    if (accum<=0 || accum>INT_MAX/(2*layers) || accum>INT_MAX/tokens() || chunk<1 || chunk>tokens() || keep<0 || keep>layers ||
        (full && keep!=layers) || ffn>INT_MAX/(2*tokens()) || ffn>INT_MAX/(2*width) ||
        vocab>INT_MAX/chunk || steps==0 || steps>UINT64_MAX/(uint64_t(tokens())*accum) || warmup>steps)
        throw std::invalid_argument("invalid training dimensions, cache or schedule");
    if (!(eps>0 && theta>0 && lr>0 && decay>=0 && beta>=0 && beta<1 && rho>=0 && rho<1 &&
          opt_eps>0 && clip>0) || !std::isfinite(eps+theta+lr+decay+beta+rho+opt_eps+clip))
        throw std::invalid_argument("invalid optimizer or normalization settings");
}

Config load_config(const std::string& path) {
    std::ifstream input(std::filesystem::u8path(path));
    if (!input) throw std::runtime_error("cannot open config: "+path);
    Config c; std::set<std::string> seen; std::string line;
    while (std::getline(input,line)) {
        line=trim(line.substr(0,line.find('#'))); if(line.empty()) continue;
        auto pos=line.find('='); auto key=trim(line.substr(0,pos));
        if (pos==line.npos || !seen.insert(key).second) throw std::invalid_argument("bad or duplicate key: "+key);
        auto text=trim(line.substr(pos+1)); bool found=false;
        auto parse=[&](const char* name, auto& value){
            if (key!=name) return;
            std::istringstream in(text); in.imbue(std::locale::classic());
            if (text.empty() || text.front()=='-' || !(in >> value) || in.peek()!=EOF)
                throw std::invalid_argument("invalid config value: "+line);
            found=true;
        };
        fields(c,parse); parse("budget",c.budget);
        if (!found) throw std::invalid_argument("unknown config key: "+key);
    }
    if (!input.eof()) throw std::runtime_error("config read failed");
    if (!seen.count("keep") && c.full) c.keep=c.layers;
    c.validate(); return c;
}

std::string Config::signature() const {
    std::ostringstream out; out.imbue(std::locale::classic());
    out<<"argo.decoder.v1.pem16.matrix-first;"<<std::setprecision(std::numeric_limits<float>::max_digits10);
    fields(*this,[&](const char* k, auto v){out<<k<<"="<<v<<";";});
    return out.str();
}
} // namespace argo
