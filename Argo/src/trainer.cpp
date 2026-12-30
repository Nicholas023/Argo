#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif
#include "trainer.hpp"
#include "model.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>

namespace wish {
namespace {
namespace fs = std::filesystem;
using std::string;
using std::runtime_error;
constexpr size_t MiB=1u<<20;
constexpr U64 basis=14695981039346656037ULL;
// FNV-1a detects unintentional changes, not malicious edits.
U64 digest(U64 h,const void* ptr,size_t n) {
    const auto* p=static_cast<const Byte*>(ptr);
    for(size_t i=0;i<n;i++) h=(h^p[i])*1099511628211ULL;
    return h;
}

// The host holds the text, not training state. Map the file read-only on Windows.
class Corpus {
#ifdef _WIN32
    struct Handle {
        HANDLE p=nullptr;
        ~Handle() { if(p && p!=INVALID_HANDLE_VALUE) CloseHandle(p); }
    } file, mapping;
#else
    std::vector<Byte> text;
#endif
public:
    const Byte* data=nullptr;
    size_t size=0, train_size=0;
    U64 fingerprint=0;
    Corpus(const Corpus&)=delete;
    Corpus& operator=(const Corpus&)=delete;
    Corpus(const fs::path& path,int t) {
#ifdef _WIN32
        file.p=CreateFileW(path.c_str(),GENERIC_READ,FILE_SHARE_READ,nullptr,OPEN_EXISTING,FILE_ATTRIBUTE_NORMAL,nullptr);
        LARGE_INTEGER bytes;
        if(file.p==INVALID_HANDLE_VALUE || !GetFileSizeEx(file.p,&bytes))
            throw runtime_error("Cannot open text file: "+path.u8string());
        size=size_t(bytes.QuadPart);
#else
        size=fs::file_size(path);
#endif
        if(size<=size_t(t)) throw runtime_error("Need at least "+std::to_string(t+1)+" bytes of text");
#ifdef _WIN32
        mapping.p=CreateFileMappingW(file.p,nullptr,PAGE_READONLY,0,0,nullptr);
        if(!mapping.p) throw runtime_error("Cannot map data file");
        data=static_cast<const Byte*>(MapViewOfFile(mapping.p,FILE_MAP_READ,0,0,0));
        if(!data) throw runtime_error("Cannot access mapped data");
#else
        text.resize(size);
        if(!std::ifstream(path,std::ios::binary).read(reinterpret_cast<char*>(text.data()),size))
            throw runtime_error("Cannot read text file");
        data=text.data();
#endif
        fingerprint=digest(basis,data,size);
        train_size=size-(size/10>size_t(t) ? size/10 : 0);
    }
    ~Corpus() {
#ifdef _WIN32
        if(data) UnmapViewOfFile(data);
#endif
    }
    const Byte* window(const Settings& c,U64 step,int micro) const {
        U64 k=c.seed+((step-1)*c.accum+micro+1)*0x9e3779b97f4a7c15ULL;
        k=(k^(k>>30))*0xbf58476d1ce4e5b9ULL;
        k=(k^(k>>27))*0x94d049bb133111ebULL;
        return data+((k^(k>>31))%(train_size-c.shape.T));
    }
    void evaluate(Model& model) const {
        const size_t t=model.cfg.shape.T;
        if(size==train_size) { std::cout<<"validation skipped (short file)\n"; return; }
        const size_t n=std::min<size_t>((size-train_size-1)/t,16);
        double val=0;
        for(size_t i=0;i<n;i++) {
            size_t pos=train_size+i*((size-train_size-1)/n);
            val+=model.sequence(data+pos,false);
        }
        if(!std::isfinite(val)) throw runtime_error("Non-finite validation loss");
        std::cout<<"validation loss="<<val/n<<" ("<<n*t<<" held-out bytes)\n";
    }
};

// Version includes the parameter order, optimizer constants and sampling scheme.
constexpr U64 format=0x01314e4941525457ULL; // WTRAIN1 + version byte
struct Header {
    U64 tag,step,seed,corpus_bytes,corpus_hash;
    Shape shape;
    int accum,adam;
    float lr,decay;
};
static_assert(sizeof(Header)==72, "Unexpected checkpoint ABI");
struct Reader {
    std::ifstream file;
    Header meta{};
    Settings open(const fs::path& path) {
        file.open(path,std::ios::binary);
        if(!file.read(reinterpret_cast<char*>(&meta),sizeof(meta)) || meta.tag!=format ||
           (meta.adam!=0 && meta.adam!=1) || !meta.step || meta.step>(1ULL<<48))
            throw runtime_error("Missing, damaged or incompatible checkpoint: "+path.u8string());
        Settings cfg{meta.shape,meta.accum,meta.adam!=0,meta.lr,meta.decay,meta.seed};
        cfg.validate();
        const size_t total=sizeof(Header)+sizeof(U64)+size_t(cfg.shape.parameters())*(cfg.adam ? 11 : 5);
        if(fs::file_size(path)!=total) throw runtime_error("Wrong checkpoint size");
        return cfg;
    }
    void restore(Model& model) {
        U64 h=digest(basis,&meta,sizeof(meta)), saved=0;
        std::vector<char> buf(MiB);
        for(auto [ptr,n]:model.persistent()) {
            for(size_t i=0;i<n;i+=MiB) {
                size_t len=std::min(MiB,n-i);
                if(!file.read(buf.data(),len)) throw runtime_error("Truncated checkpoint");
                h=digest(h,buf.data(),len);
                check(cudaMemcpy(static_cast<Byte*>(ptr)+i,buf.data(),len,cudaMemcpyHostToDevice));
            }
        }
        if(!file.read(reinterpret_cast<char*>(&saved),sizeof(saved)) || h!=saved)
            throw runtime_error("Checkpoint checksum mismatch");
        file.close();
    }
};

void save(const fs::path& path,const Model& model,const Corpus& corpus,U64 step) {
    const auto& c=model.cfg;
    const Header meta{format,step,c.seed,corpus.size,corpus.fingerprint,c.shape,c.accum,int(c.adam),c.lr,c.decay};
    U64 h=digest(basis,&meta,sizeof(meta));
    // Exclusive staging directory and no-replace publication, even on concurrent runs.
    auto stage=path; stage+=".partial";
    auto tmp=stage/"state";
    if(!fs::create_directory(stage)) throw runtime_error("Checkpoint staging directory already exists");
    try {
        std::ofstream out(tmp,std::ios::binary);
        out.exceptions(std::ios::badbit|std::ios::failbit);
        out.write(reinterpret_cast<const char*>(&meta),sizeof(meta));
        std::vector<char> buf(MiB);
        for(auto [ptr,n]:model.persistent()) {
            for(size_t i=0;i<n;i+=MiB) {
                size_t len=std::min(MiB,n-i);
                check(cudaMemcpy(buf.data(),static_cast<Byte*>(ptr)+i,len,cudaMemcpyDeviceToHost));
                h=digest(h,buf.data(),len);
                out.write(buf.data(),len);
            }
        }
        out.write(reinterpret_cast<const char*>(&h),sizeof(h));
        out.close();
#ifdef _WIN32
        if(!MoveFileW(tmp.c_str(),path.c_str())) throw runtime_error("Cannot publish checkpoint (destination exists or inaccessible)");
#else
        fs::create_hard_link(tmp,path); fs::remove(tmp);
#endif
    } catch(...) {
        std::error_code ec; fs::remove(tmp,ec); fs::remove(stage,ec); throw;
    }
    fs::remove(stage);
    std::cout<<"saved step "<<step<<": "<<path.u8string()<<"\n";
}

struct Options {
    std::map<string,string> values;
    Options(const std::vector<string>& args) {
        for(size_t i=1;i<args.size();i+=2) {
            if(args[i].rfind("--",0)!=0 || i+1>=args.size() || args[i+1].empty() ||
               !values.emplace(args[i],args[i+1]).second)
                throw runtime_error("Expected unique --option value near "+args[i]);
        }
    }
    string take(const string& key,const string& fallback="") {
        auto it=values.find(key);
        if(it==values.end()) return fallback;
        auto v=it->second; values.erase(it); return v;
    }
    template<class T> T number(const string& key,T fallback) {
        string v=take(key); if(v.empty()) return fallback;
        T x{}; auto r=std::from_chars(v.data(),v.data()+v.size(),x);
        if(r.ec!=std::errc{} || r.ptr!=v.data()+v.size()) throw runtime_error("Bad number for "+key);
        return x;
    }
    void done() const {
        if(!values.empty()) throw runtime_error("Unexpected option here: "+values.begin()->first);
    }
};

Settings preset(const string& name) {
    Settings c{};
    if(name=="tiny") return c;
    if(name=="small") { c.shape={128,256,4,8}; c.lr=0.0006f; c.accum=2; }
    else if(name=="120m") { c.shape={256,768,12,17}; c.lr=0.0001f; c.accum=2; }
    else throw runtime_error("--model must be tiny, small or 120m");
    return c;
}

size_t free_memory() {
    size_t available,total; check(cudaMemGetInfo(&available,&total)); return available;
}
size_t prepare(const Settings& c) {
    c.validate(); size_t available=free_memory();
    const auto s=c.shape;
    std::cout<<(c.adam ? "AdamW" : "PEM-16")<<"  params="<<s.parameters()<<"  T="<<s.T
             <<" C="<<s.C<<" H="<<s.H<<" L="<<s.L<<"  accum="<<c.accum<<"  lr="
             <<std::defaultfloat<<c.lr<<"  seed="<<c.seed<<std::fixed<<std::setprecision(2)
             <<"\npool="<<double(s.bytes(c.adam))/MiB<<" MiB  CUDA free="<<double(available)/MiB<<" MiB\n";
    if(s.bytes(c.adam)+256*MiB>available)
        throw runtime_error("Not enough free VRAM including 256 MiB reserve; choose a smaller preset");
    return available;
}

void train(Options& opt) {
    const string data=opt.take("--data");
    const string resume=opt.take("--resume"), output=opt.take("--save");
    const auto steps=opt.number("--steps",100);
    const auto every=opt.number("--every",0);
    if(data.empty() || steps<1 || steps>100000000 || every<0 || (every && output.empty()))
        throw runtime_error("Provide --data, positive --steps, and --save if using --every");
    Reader reader; Settings cfg; U64 initial=0;
    if(resume.empty()) {
        cfg=preset(opt.take("--model","tiny"));
        const string name=opt.take("--optim","pem");
        if(name!="pem" && name!="adamw") throw runtime_error("--optim must be pem or adamw");
        cfg.adam=name=="adamw"; cfg.seed=opt.number("--seed",cfg.seed);
        cfg.accum=opt.number("--accum",cfg.accum);
        cfg.shape.T=opt.number("--context",cfg.shape.T);
        cfg.lr=opt.number("--lr",cfg.lr); cfg.decay=opt.number("--decay",cfg.decay);
    } else {
        cfg=reader.open(fs::u8path(resume)); initial=reader.meta.step;
    }
    opt.done(); cfg.validate();
    const auto dest=fs::u8path(output);
    if(!output.empty()) {
        if(fs::exists(dest)) throw runtime_error("Output already exists; choose a new --save path");
        if(dest.has_parent_path()) fs::create_directories(dest.parent_path());
    }
    const auto s=cfg.shape;
    Corpus corpus(fs::u8path(data),s.T);
    if(initial && (corpus.size!=reader.meta.corpus_bytes || corpus.fingerprint!=reader.meta.corpus_hash))
        throw runtime_error("Corpus changed since checkpoint; use identical bytes for resume");
    const size_t before=prepare(cfg);
    Model model(cfg);
    if(initial) reader.restore(model); else model.initialize();
    std::cout<<"train bytes="<<corpus.train_size<<"  start="<<initial<<"  extra steps="<<steps<<"\n";
    std::cout<<std::setprecision(5);
    corpus.evaluate(model);
    check(cudaDeviceSynchronize());
    using clock=std::chrono::steady_clock;
    const int warm=steps>=3 ? std::min(3,steps/3) : 0;
    double seconds=0; size_t min_free=free_memory();
    auto start=clock::now();
    for(int i=1;i<=steps;i++) {
        const U64 step=initial+i;
        for(int j=0;j<cfg.accum;j++) model.accumulate(corpus.window(cfg,step,j));
        const auto r=model.update(step);
        const bool periodic=every && step%every==0 && i!=steps;
        if(i==warm || i==steps || periodic || i==1 || i%std::max(1,steps/10)==0) {
            check(cudaDeviceSynchronize());
            if(i>warm) seconds+=std::chrono::duration<double>(clock::now()-start).count();
            min_free=std::min(min_free,free_memory());
            std::cout<<"step "<<step<<"  loss="<<r.loss<<"  grad_norm="<<r.norm<<std::endl;
            if(periodic) save(fs::u8path(output+"."+std::to_string(step)),model,corpus,step);
            start=clock::now();
        }
    }
    std::cout<<std::setprecision(2)<<"throughput="<<double(steps-warm)*cfg.accum*s.T/seconds
             <<" bytes/s ("<<steps-warm<<" timed steps)  CUDA free drop (sampled)="
             <<(double(before)-double(min_free))/MiB<<" MiB\n"<<std::setprecision(5);
    corpus.evaluate(model);
    if(!output.empty()) save(dest,model,corpus,initial+steps);
    else std::cout<<"Not saved (supply --save FILE to keep this run).\n";
}

// Restrict *decoding*, not the training distribution, to printable UTF-8.
struct Utf8 {
    int left=0, lo=128, hi=191;
    bool accepts(int b,int budget) const {
        if(left) return lo<=b && b<=hi;
        if(b<128) return b==10 || b==9 || (32<=b && b<127);
        return b>=194 && b<=244 && budget>=(b<224?2:b<240?3:4);
    }
    void push(int b) {
        lo=128; hi=191;
        if(left) { --left; return; }
        if(b<128) return;
        left=b<224?1:b<240?2:3;
        if(b==194) lo=160; // exclude C1 controls
        if(b==224) lo=160;
        if(b==237) hi=159;
        if(b==240) lo=144;
        if(b==244) hi=143;
    }
};
void generate(Options& opt) {
    auto path=opt.take("--load");
    auto text=opt.take("--prompt","the sun rises");
    const auto length=opt.number("--length",64);
    opt.done();
    if(path.empty() || length<1 || length>4096) throw runtime_error("Provide --load file and --length 1..4096");
    Utf8 mask;
    for(Byte b:text) {
        if(!mask.accepts(b,4)) throw runtime_error("Prompt must be printable UTF-8");
        mask.push(b);
    }
    if(mask.left || text.empty()) throw runtime_error("Incomplete UTF-8 prompt");
    Reader reader; auto cfg=reader.open(fs::u8path(path));
    prepare(cfg); Model model(cfg); reader.restore(model);
    const size_t t=cfg.shape.T; std::vector<Byte> x(t);
    for(int i=0;i<length;i++) {
        const auto n=std::min(t,text.size());
        std::copy(text.end()-n,text.end(),x.begin());
        auto logits=model.predict(x.data(),int(n)-1);
        int best=-1;
        for(int j=0;j<256;j++) {
            if(!std::isfinite(logits[j])) throw runtime_error("Non-finite model output");
            if(mask.accepts(j,length-i) && (best<0 || logits[j]>logits[best])) best=j;
        }
        mask.push(best); text+=char(best);
    }
    std::cout<<"step "<<reader.meta.step<<" | continuation (prompt included):\n"<<text<<"\n";
}
} // namespace

void run(const std::vector<string>& args) {
#ifdef _WIN32
    constexpr auto cli = "train.exe";
#else
    constexpr auto cli = "train";
#endif
    if(args.empty() || args[0]=="--help" || args[0]=="help") {
        std::cout<<"WishTrain | native byte Transformer\n"
          <<cli<<" info\n"
          <<cli<<" train --data TEXT [--model tiny|small|120m] [--optim pem|adamw]\n"
          "                [--steps N] [--lr RATE] [--decay RATE] [--seed N] [--accum N] [--context N]\n"
          "                [--save NEW_FILE [--every N]]\n"
          <<cli<<" train --data TEXT --resume FILE --steps EXTRA_STEPS [--save NEW_FILE]\n"
          <<cli<<" generate --load FILE [--prompt TEXT] [--length BYTES]\n";
        return;
    }
    Options opt(args);
    cudaDeviceProp card{}; check(cudaGetDeviceProperties(&card,0));
    if(card.major<8) throw runtime_error("A BF16-capable CUDA device is required");
    if(args[0]=="info") {
        opt.done();
        std::cout<<card.name<<"  CUDA free "<<free_memory()/MiB<<" MiB\n";
        for(auto name:{"tiny","small","120m"}) {
            auto s=preset(name).shape;
            std::cout<<name<<"  params="<<s.parameters()<<"  context="<<s.T
                     <<"  planned pools (MiB): PEM "<<std::fixed<<std::setprecision(2)<<double(s.bytes(false))/MiB
                     <<", AdamW "<<double(s.bytes(true))/MiB<<"\n";
        }
    } else if(args[0]=="train") train(opt);
    else if(args[0]=="generate") generate(opt);
    else throw runtime_error(string("Unknown command. See ") + cli + " --help");
}
} // namespace wish
