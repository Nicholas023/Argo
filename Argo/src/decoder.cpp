#include "decoder.hpp"
#include "pt_bridge.hpp"
#include "pt_adapter.hpp"
#include "layout.hpp"
#include "tensor.hpp"
#include "layers.cuh"
#include "rotary.cuh"
#include "reduce.cuh"
#include <optim.cuh>
#include <vela/attention.hpp>
#include <cublas_v2.h>
#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <ostream>
#include <random>
#include <stdexcept>
#include <utility>

namespace argo {
namespace {
using B=__nv_bfloat16;
using Slot=size_t;
constexpr Slot none=~size_t(0);
void check(cudaError_t e) {if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));}
void check(cublasStatus_t e) {if(e!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error("cuBLAS status "+std::to_string(int(e)));}

struct ParameterBlock {
    Slot w, grad, state, residual;
    int out,in; float sigma;
    Slot absmax=none, factor=none;
    int size() const {return out*in;}
};
struct Block {ParameterBlock a, qkv, q, k, proj, b, up, down;};
template<class T> constexpr DType type_of();
template<> constexpr DType type_of<B>() {return DType::bf16;}
template<> constexpr DType type_of<float>() {return DType::fp32;}
template<> constexpr DType type_of<unsigned short>() {return DType::u16;}
template<> constexpr DType type_of<signed char>() {return DType::i8;}
template<> constexpr DType type_of<int>() {return DType::i32;}
struct Runtime {
    std::vector<TensorView> views;
    cublasHandle_t blas{};
    cudaStream_t stream{};
    vela::AttentionPlan* attention=nullptr;
    bool accumulate=false, training=false;
    const pt::Teacher* teacher=nullptr; pt::LogitSink* sink=nullptr;
    int forwards=0, backwards=0;
    template<class T=B> T* at(Slot id) const {
        const auto& v=views.at(id);
        if(v.shape.type!=type_of<T>()) throw std::logic_error("tensor dtype mismatch");
        return static_cast<T*>(v.data());
    }
};

// All cuBLAS calls view row-major storage as its column-major transpose.
struct Gemm {
    cublasHandle_t handle;
    void multiply(cublasOperation_t a,cublasOperation_t b,int m,int n,int k,
                  const B* x,int ldx,const B* y,int ldy,void* z,int ldz,bool add,bool fp32=false,float alpha=1.f) const {
        const float beta=add?1.f:0.f;
        check(cublasGemmEx(handle,a,b,m,n,k,&alpha,x,CUDA_R_16BF,ldx,y,CUDA_R_16BF,ldy,
              &beta,z,fp32?CUDA_R_32F:CUDA_R_16BF,ldz,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    }
    void fwd(ParameterBlock p,int n,const B* w,const B* x,B* y,bool add=false,float alpha=1.f) const {
        multiply(CUBLAS_OP_T,CUBLAS_OP_N,p.out,n,p.in,w,p.in,x,p.in,y,p.out,add,false,alpha);
    }
    void dx(ParameterBlock p,int n,const B* w,const B* dy,B* out,bool add=false,float alpha=1.f) const {
        multiply(CUBLAS_OP_N,CUBLAS_OP_N,p.in,n,p.out,w,p.in,dy,p.out,out,p.in,add,false,alpha);
    }
    void dw(ParameterBlock p,int n,const B* x,const B* dy,void* out,bool add,bool fp32=false,float alpha=1.f) const {
        multiply(CUBLAS_OP_N,CUBLAS_OP_T,p.in,p.out,n,x,p.in,dy,p.out,out,p.in,add,fp32,alpha);
    }
};

struct Storage {std::string name; Shape shape; int first,last; bool defined;};
struct Attention { Slot o=none,lse=none; };
struct Projections {Slot norm=none, packed=none, q=none, k=none, v=none;};
struct Feed {Slot skip=none, norm=none, packed=none, act=none;};
struct Tape {Slot x=none; Attention attention; Projections proj; Feed feed;};

// The same instruction list supplies liveness for offline planning and executes
// on a single stream. Inputs and outputs share a closed interval at each call.
struct Program {
    Config c; int n,h,d,g,w,f; size_t hidden,kv;
    std::vector<Storage> storage;
    std::vector<ParameterBlock> params, frozen;
    pt::Adapter adapter; Slot book=none;
    std::vector<std::function<void(Runtime&)>> code;
    Layout layout;
    Slot ids,cs,sn,loss,scalar,partials,blas_space;
    bool post,distill;
    int projection; Slot projected=none;
    Slot labels=none,coefficient=none;
    size_t norm_count=0, parameters=0, eval_end=0;
    static constexpr size_t blas_bytes=4u<<20;
    Slot reserve(std::string name,Shape shape,bool resident=false) {
        int step=int(code.size());
        storage.push_back({std::move(name),shape,resident?0:step,resident?INT_MAX:step,resident});
        return storage.size()-1;
    }
    Slot temp(const char* name,Shape shape) {
        return reserve(std::to_string(storage.size())+"."+name,shape);
    }
    // Read/write intersection means explicitly in-place. Scratch is write-only
    // at the operator boundary; parameter gradients accumulate after microstep 0.
    template<class Op> void emit(std::initializer_list<Slot> reads,std::initializer_list<Slot> writes,Op op) {
        const int step=int(code.size());
        for(Slot i:reads) {
            auto& t=storage.at(i);
            if(!t.defined) throw std::logic_error("read before write: "+t.name);
            t.last=std::max(t.last,step);
        }
        for(Slot i:writes) {
            if(i==none) continue; // optional outputs of the frozen vocabulary head
            auto& t=storage.at(i);
            // Resident gradients survive the next microbatch, including its forward.
            if(!t.defined && t.last!=INT_MAX) t.first=step;
            t.defined=true; t.last=std::max(t.last,step);
        }
        code.emplace_back(std::move(op));
    }
    // Frozen storage is never registered as a PEM parameter. In particular,
    // a packed matrix has no resident BF16 slot and no weight gradient.
    ParameterBlock param(const std::string& name,int out,int in=1,float sigma=0.f) {
        if(!adapter.rank) return active_param(name,out,in,sigma);
        size_t count=size_t(out)*in;
        if(count>INT_MAX) throw std::overflow_error("oversize parameter "+name);
        ParameterBlock p{none,none,none,none,out,in,sigma};
        if(adapter.nf4 && pt::matrix_name(name)) {
            p.w=reserve(name+".nf4",{(count+1)/2,DType::bytes},true);
            p.absmax=reserve(name+".absmax",{(count+63)/64,DType::fp32},true);
        } else p.w=reserve(name,Shape(out,in),true);
        if(adapter.matches(name)) {
            p.factor=params.size();
            active_param(name+".A",adapter.rank,in,.02f);
            active_param(name+".B",out,adapter.rank,0.f);
        }
        frozen.push_back(p);
        return p;
    }
    ParameterBlock active_param(const std::string& name,int out,int in,float sigma) {
        size_t count=size_t(out)*in;
        if(count>INT_MAX) throw std::overflow_error("oversize parameter "+name);
        parameters+=count; norm_count+=math::partials(count);
        Shape dims(out,in);
        ParameterBlock p{reserve(name,dims,true),reserve(name+".grad",dims,true),
            reserve(name+".pem",{size_t(out),size_t(in),DType::u16},true),
            reserve(name+".residual",{size_t(out),size_t(in),DType::i8},true),out,in,sigma};
        storage[p.grad].defined=false;
        params.push_back(p); return p;
    }
    Slot norm(Slot x,ParameterBlock p) {
        Slot y=temp("norm",Shape(n,w));
        emit({x,p.w},{y},[=](Runtime& r){layers::rms(r.at(x),r.at(p.w),r.at(y),n,w,c.eps,r.stream);});
        return y;
    }
    void norm_back(Slot x,ParameterBlock p,Slot dy) {
        if(adapter.rank) p.grad=temp("discard.rms",Shape(p.out,1));
        Slot s=temp("rms.partial",{hidden,DType::fp32});
        emit({x,p.w,dy},{dy,p.grad,s},[=](Runtime& r){
            layers::rms_back(r.at(x),r.at(p.w),r.at(dy),r.at(dy),r.at(p.grad),r.at<float>(s),
                n,w,c.eps,!adapter.rank && r.accumulate,r.stream);
        });
    }
    void add(Slot x,Slot y) {
        emit({x,y},{x},[=](Runtime& r){layers::add(r.at(x),r.at(y),int(hidden),r.stream);});
    }
    Slot matrix(ParameterBlock p) {
        if(p.absmax==none) return p.w;
        Slot out=temp("unpacked",Shape(p.out,p.in));
        emit({p.w,p.absmax,book},{out},[=](Runtime& r){
            layers::unpack_nf4(static_cast<const uint8_t*>(r.views[p.w].data()),r.at<float>(p.absmax),
                r.at<float>(book),r.at(out),p.size(),r.stream);
        });
        return out;
    }
    Slot linear(Slot x,ParameterBlock p) {
        Slot y=temp("linear",Shape(n,p.out));
        Slot w0=matrix(p);
        emit({x,w0},{y},[=](Runtime& r){Gemm{r.blas}.fwd(p,n,r.at(w0),r.at(x),r.at(y));});
        if(p.factor!=none) {
            auto a=params.at(p.factor), b=params.at(p.factor+1);
            Slot ax=linear(x,a);
            emit({ax,b.w,y},{y},[=](Runtime& r){
                Gemm{r.blas}.fwd(b,n,r.at(b.w),r.at(ax),r.at(y),true,adapter.scale);
            });
        }
        return y;
    }
    Slot linear_back(Slot x,ParameterBlock p,Slot dy) {
        if(!adapter.rank) emit({x,dy},{p.grad},[=](Runtime& r){
            Gemm{r.blas}.dw(p,n,r.at(x),r.at(dy),r.at(p.grad),r.accumulate);
        });
        Slot dx=temp("linear.dx",Shape(n,p.in));
        Slot w0=matrix(p);
        emit({dy,w0},{dx},[=](Runtime& r){Gemm{r.blas}.dx(p,n,r.at(w0),r.at(dy),r.at(dx));});
        if(p.factor!=none) {
            // Recompute A*x instead of keeping rank activations on the tape.
            auto a=params.at(p.factor), b=params.at(p.factor+1);
            Slot ax=linear(x,a), da=temp("adapter.dax",Shape(n,a.out));
            emit({ax,dy,b.w,x,a.w,dx},{b.grad,da,a.grad,dx},[=](Runtime& r){
                Gemm op{r.blas};
                op.dw(b,n,r.at(ax),r.at(dy),r.at(b.grad),r.accumulate,false,adapter.scale);
                op.dx(b,n,r.at(b.w),r.at(dy),r.at(da),false,adapter.scale);
                op.dw(a,n,r.at(x),r.at(da),r.at(a.grad),r.accumulate);
                op.dx(a,n,r.at(a.w),r.at(da),r.at(dx),true);
            });
        }
        return dx;
    }
    Projections project(Slot x,Block b) {
        auto a=norm(x,b.a), z=linear(a,b.qkv);
        auto q=temp("q",hidden), k=temp("k",kv), v=temp("v",kv);
        emit({z,b.q.w,b.k.w,cs,sn},{q,k,v},[=](Runtime& r){
            rotary::forward(r.at(z),r.at(b.q.w),r.at(b.k.w),r.at(cs),r.at(sn),r.at(q),r.at(k),r.at(v),
                n,c.seq,h,g,d,c.eps,r.stream);
        });
        return {a,z,q,k,v};
    }
    Attention attend(Projections p) {
        Slot o=temp("attention",hidden), l=temp("lse",{size_t(n)*h,DType::fp32});
        emit({p.q,p.k,p.v},{o,l},[=](Runtime& r){
            r.attention->forward({r.at(p.q),r.at(p.k),r.at(p.v),r.at(o),r.at<float>(l),nullptr,0,r.stream});
            ++r.forwards;
        });
        return {o,l};
    }
    void attention_back(Tape a,Block b,Slot dy) {
        Slot dout=linear_back(a.attention.o,b.proj,dy);
        auto p=a.proj;
        auto dq=temp("dq",hidden), dk=temp("dk",kv), dv=temp("dv",kv);
        size_t count=size_t(n)*h*sizeof(float);
        auto scratch=temp("attention.delta",{size_t(n)*h,DType::fp32});
        emit({p.q,p.k,p.v,a.attention.o,a.attention.lse,dout},{dq,dk,dv,scratch},[=](Runtime& r){
            r.attention->backward({r.at(p.q),r.at(p.k),r.at(p.v),r.at(a.attention.o),
                r.at<float>(a.attention.lse),r.at(dout),r.at(dq),r.at(dk),r.at(dv),r.at<float>(scratch),count,r.stream});
            ++r.backwards;
        });
        if(adapter.rank) {
            b.q.grad=temp("discard.q",Shape(d,1));
            b.k.grad=temp("discard.k",Shape(d,1));
        }
        auto grad=temp("rotary.partial",{rotary::partial_count(n,h,g,d),DType::fp32});
        emit({p.packed,dq,dk,dv,b.q.w,b.k.w,cs,sn},{p.packed,b.q.grad,b.k.grad,grad},[=](Runtime& r){
            rotary::backward(r.at(p.packed),r.at(b.q.w),r.at(b.k.w),r.at(cs),r.at(sn),
                r.at(dq),r.at(dk),r.at(dv),r.at(p.packed),r.at(b.q.grad),r.at(b.k.grad),r.at<float>(grad),
                n,c.seq,h,g,d,c.eps,!adapter.rank && r.accumulate,r.stream);
        });
        Slot dx=linear_back(p.norm,b.qkv,p.packed);
        norm_back(a.x,b.a,dx); add(dy,dx);
    }
    Feed feed(Slot x,Attention a,Block b) {
        auto skip=linear(a.o,b.proj); add(skip,x);
        auto t=norm(skip,b.b), packed=linear(t,b.up), act=temp("gate",Shape(n,f));
        emit({packed},{act},[=](Runtime& r){layers::gate(r.at(packed),r.at(act),n,f,r.stream);});
        return {skip,t,packed,act};
    }
    void feed_back(Feed a,Block b,Slot dy) {
        Slot da=linear_back(a.act,b.down,dy);
        emit({a.packed,da},{a.packed},[=](Runtime& r){
            layers::gate_back(r.at(a.packed),r.at(da),r.at(a.packed),n,f,r.stream);
        });
        auto dx=linear_back(a.norm,b.up,a.packed);
        norm_back(a.skip,b.b,dx); add(dy,dx);
    }
    Slot head(Slot x,ParameterBlock embedding) {
        auto dx=temp("head.dx",Shape(n,w));
        auto logits=temp("logits",Shape(c.chunk,c.vocab));
        auto teacher_slot=distill?temp("teacher",{size_t(c.chunk),size_t(c.vocab),DType::fp32}):none;
        auto dw=adapter.rank ? none : temp("head.dw",{size_t(embedding.out),size_t(w),DType::fp32});
        emit({x,embedding.w,ids},{dx,logits,dw,loss,scalar,embedding.grad,teacher_slot},[=](Runtime& r){
            Gemm op{r.blas}; auto z=r.at(logits);
            for(int i=0;i<n;i+=c.chunk) {
                int rows=std::min(c.chunk,n-i); auto a=static_cast<B*>(r.views[x].rows(i,rows).data());
                op.fwd(embedding,rows,r.at(embedding.w),a,z);
                if(r.sink) {
                    std::vector<B> block(size_t(rows)*c.vocab);
                    check(cudaMemcpyAsync(block.data(),z,block.size()*sizeof(B),cudaMemcpyDeviceToHost,r.stream));
                    check(cudaStreamSynchronize(r.stream));
                    std::vector<double> row(c.vocab);
                    for(int j=0;j<rows;++j) {
                        for(int k=0;k<c.vocab;++k) row[k]=__bfloat162float(block[size_t(j)*c.vocab+k]);
                        r.sink->accept(i+j,1,c.vocab,row.data());
                    }
                }
                if(r.teacher && r.teacher->lambda!=0) {
                    auto& source=*r.teacher;
                    std::vector<float> slab(size_t(rows)*c.vocab);
                    source.read(i,rows,c.vocab,slab.data());
                    check(cudaMemcpyAsync(r.at<float>(teacher_slot),slab.data(),slab.size()*sizeof(float),
                                          cudaMemcpyHostToDevice,r.stream));
                    check(cudaStreamSynchronize(r.stream)); // slab lifetime ends after the upload
                    rotary::distill(z,r.at<float>(teacher_slot),r.at<uint16_t>(labels)+i,r.at<float>(coefficient)+i,
                                    r.at<float>(loss)+i,rows,c.vocab,source.temperature,source.lambda,r.stream);
                } else if(post) {
                    rotary::weighted_nll(z,r.at<uint16_t>(labels)+i,r.at<float>(coefficient)+i,
                                         r.at<float>(loss)+i,rows,c.vocab,r.stream);
                } else {
                    rotary::nll(z,r.at<uint16_t>(ids)+1+i,r.at<float>(loss)+i,rows,c.vocab,
                                1.f/(n*c.accum),r.stream);
                }
                if (r.training) {
                    op.dx(embedding,rows,r.at(embedding.w),z,static_cast<B*>(r.views[dx].rows(i,rows).data()));
                    if(!adapter.rank) op.dw(embedding,rows,a,z,r.at<float>(dw),i!=0,true);
                }
            }
            if(r.training && !adapter.rank) math::combine(r.at<float>(dw),r.at(embedding.grad),embedding.size(),r.accumulate,r.stream);
            math::sum(r.at<float>(loss),n,r.at<float>(scalar),r.stream);
        });
        eval_end=code.size();
        return dx;
    }
    Program(const Program&)=delete;
    explicit Program(Config config,bool enable_pt=false,int dim=0,const pt::Adapter* spec=nullptr,bool kd=false):
        c(config),adapter(spec?*spec:pt::Adapter{}),post(enable_pt),distill(kd),projection(dim) {
        if(kd && (!post || dim || spec)) throw std::invalid_argument("invalid soft target plan");
        if(spec && (!post || dim || !adapter.rank)) throw std::invalid_argument("invalid adapter plan");
        if(dim<0 || dim>4096 || (dim && (!post || int64_t(config.batch)*config.seq>INT_MAX/dim)))
            throw std::invalid_argument("invalid projection width");
        c.validate(); n=c.tokens(); h=c.heads; d=c.dim(); g=c.kv_heads; w=c.width; f=c.ffn;
        hidden=size_t(n)*w; kv=size_t(n)*c.kv();
        // Persistent buffers are placed before activation slots.
        auto embedding=param("embedding",c.vocab,w,.02f);
        const float sigma=.02f/std::sqrt(2.f*c.layers);
        std::vector<Block> blocks;
        for(int i=0;i<c.layers;++i) {
            auto s="layer."+std::to_string(i)+".";
            blocks.push_back({param(s+"attn_norm",w),param(s+"qkv",w+2*c.kv(),w,.02f),
                param(s+"q_norm",d),param(s+"k_norm",d),param(s+"out",w,w,sigma),
                param(s+"ffn_norm",w),param(s+"gate_up",2*f,w,.02f),param(s+"down",w,f,sigma)});
        }
        auto last=param("norm",w);
        if(adapter.nf4) book=reserve("nf4.codebook",{16,DType::fp32},true);
        ParameterBlock head_weight{};
        if(projection) head_weight=param("pt.projection",projection,w,.02f);
        if(norm_count>INT_MAX) throw std::overflow_error("gradient reduction overflow");
        ids=reserve("ids",{size_t(n+1),DType::u16},true);
        if(post) {
            labels=reserve("pt.labels",{size_t(n),DType::u16},true);
            coefficient=reserve("pt.coefficient",{size_t(n),DType::fp32},true);
        }
        Shape angles(c.seq,d/2); cs=reserve("cos",angles,true); sn=reserve("sin",angles,true);
        loss=reserve("loss",{size_t(n),DType::fp32},true); scalar=reserve("metrics",{2,DType::fp32},true);
        partials=reserve("norm.partial",{norm_count,DType::fp32},true);
        blas_space=reserve("cublas",{blas_bytes,DType::bytes},true);
        Slot x=temp("embedding",hidden);
        emit({embedding.w,ids},{x},[=](Runtime& r){layers::embed(r.at(embedding.w),r.at<uint16_t>(ids),r.at(x),n,w,r.stream);});
        std::vector<Tape> tape;
        for(auto b:blocks) {
            auto p=project(x,b); auto a=attend(p); auto y=feed(x,a,b);
            tape.push_back({x,a,p,y});
            x=linear(y.act,b.down); add(x,y.skip);
        }
        Slot dy;
        if(projection) {
            // A row-wise linear followed by selecting the last valid token
            // equals a projection of the last-token pool. No vocab slab here.
            auto features=norm(x,last);
            projected=linear(features,head_weight);
            eval_end=code.size();
            // Forward output storage can be overwritten by dL/dprojected.
            // This barrier is also the first writer of the tied input gradient.
            emit({projected},{projected,embedding.grad},[=](Runtime& r){
                if(!r.accumulate) check(cudaMemsetAsync(r.at(embedding.grad),0,embedding.size()*sizeof(B),r.stream));
            });
            dy=linear_back(features,head_weight,projected);
        } else {
            dy=head(norm(x,last),embedding);
        }
        norm_back(x,last,dy);
        for(int i=c.layers-1;i>=0;--i) {
            auto a=tape[i]; auto b=blocks[i];
            if(i>=c.keep) {a.proj=project(a.x,b); a.attention=attend(a.proj);}
            if(!c.full) a.feed=feed(a.x,a.attention,b);
            feed_back(a.feed,b,dy);
            // Cached attention lets us postpone rebuilding QKV until after the FFN.
            if(!c.full && i<c.keep) a.proj=project(a.x,b);
            attention_back(a,b,dy);
        }
        if(!adapter.rank) {
            auto tmp=temp("embed.index",{size_t(3*n+2*c.vocab),DType::i32});
            emit({dy,ids,embedding.grad},{tmp,embedding.grad},[=](Runtime& r){
                layers::embed_back(r.at(dy),r.at<uint16_t>(ids),r.at(embedding.grad),r.at<int>(tmp),n,w,c.vocab,r.stream);
            });
        }
        for(auto& t:storage) if(!t.defined) throw std::logic_error("unwritten slot: "+t.name);
        for(auto& t:storage) layout.add(t.name,t.shape.bytes(),t.first,std::min(t.last,int(code.size())),256);
        layout.plan(c.budget);
    }
};

struct Resources {
    void* base=nullptr; cublasHandle_t handle=nullptr; cudaStream_t stream=nullptr;
    ~Resources(){
        if(stream) cudaStreamSynchronize(stream);
        if(handle) cublasDestroy(handle);
        if(base) cudaFree(base);
        if(stream) cudaStreamDestroy(stream);
    }
};
} // namespace

void describe(const Config& c,std::ostream& os) {
    Program p(c);
    os<<c.signature()<<"\nparameters="<<p.parameters<<" slots="<<p.storage.size()<<" instructions="<<p.code.size()
      <<" arena_bytes="<<p.layout.bytes()<<" arena_mib="<<p.layout.bytes()/1048576.0<<"\n";
    p.layout.report(os);
}

struct Decoder::Impl {
    std::vector<uint8_t> active; // empty: unchanged pretraining and full PT
    Program plan; Resources gpu; Runtime rt; vela::AttentionPlan backend;
    explicit Impl(const Config& c,bool post=false,int dim_out=0,const pt::Adapter* spec=nullptr,bool kd=false):plan(c,post,dim_out,spec,kd),backend({c.batch,c.seq,c.heads,c.kv_heads,c.dim()}) {
        if(backend.workspace_bytes()!=size_t(c.tokens())*c.heads*4) throw std::logic_error("Vela workspace contract changed");
        check(cudaStreamCreateWithFlags(&gpu.stream,cudaStreamNonBlocking));
        check(cublasCreate(&gpu.handle));
        rt.blas=gpu.handle; rt.stream=gpu.stream; rt.attention=&backend;
        check(cublasSetStream(rt.blas,rt.stream));
        check(cublasSetMathMode(rt.blas,static_cast<cublasMath_t>(CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)));
        check(cudaMalloc(&gpu.base,plan.layout.bytes()));
        int device; check(cudaGetDevice(&device));
        for(auto& t:plan.storage) rt.views.emplace_back(gpu.base,plan.layout.bytes(),rt.views.size(),
                                                       plan.layout.offset(t.name),t.shape,device);
        check(cublasSetWorkspace(rt.blas,rt.views[plan.blas_space].data(),plan.blas_bytes));
        std::mt19937_64 random(c.seed);
        for(auto p:plan.params) {
            std::vector<B> values(p.size());
            std::normal_distribution<float> gauss;
            for(auto& v:values) v=__float2bfloat16(p.sigma?gauss(random)*p.sigma:(plan.adapter.rank?0.f:1.f));
            upload(p.w,values);
            check(cudaMemsetAsync(rt.views[p.state].data(),0,p.size()*2ull,rt.stream));
            check(cudaMemsetAsync(rt.views[p.residual].data(),0,p.size(),rt.stream));
        }
        int dim=c.dim(); std::vector<B> cs(c.seq*dim/2),sn(cs.size());
        for(int j=0;j<dim/2;++j) {
            float inv=std::pow(c.theta,-2.f*j/dim);
            for(int t=0;t<c.seq;++t) {
                cs[t*dim/2+j]=__float2bfloat16(std::cos(t*inv));
                sn[t*dim/2+j]=__float2bfloat16(std::sin(t*inv));
            }
        }
        upload(plan.cs,cs); upload(plan.sn,sn);
    }
    void upload(Slot id,const std::vector<B>& values) {
        check(cudaMemcpyAsync(rt.views[id].data(),values.data(),values.size()*sizeof(B),cudaMemcpyHostToDevice,rt.stream));
        check(cudaStreamSynchronize(rt.stream));
    }
    Span span(Slot i) const {return {plan.storage[i].name,rt.views[i].data(),plan.storage[i].shape.bytes()};}
    void validate(pt::Micro m) const {
        if((m.teacher && !plan.distill) || (m.sink && (plan.projection || m.teacher)))
            throw std::invalid_argument("incompatible teacher or logits capture");
        if(!plan.post || !m.input || !m.labels || !m.coefficient)
            throw std::invalid_argument("missing post-training plan or buffer");
        for(int j=0;j<plan.n;++j) {
            if(m.input[j]>=plan.c.vocab || m.labels[j]>=plan.c.vocab || !std::isfinite(m.coefficient[j]))
                throw std::invalid_argument("invalid input, target or coefficient");
        }
    }
    std::vector<double> projection_run(pt::Micro m,bool train,bool add) {
        if(!plan.projection || train!=bool(m.projection_grad))
            throw std::invalid_argument("invalid projection mode");
        const size_t count=size_t(plan.n)*plan.projection;
        check(cudaMemcpyAsync(rt.views[plan.ids].data(),m.input,plan.n*sizeof(uint16_t),cudaMemcpyHostToDevice,rt.stream));
        rt.training=train; rt.accumulate=add;
        for(size_t i=0;i<plan.eval_end;++i) plan.code[i](rt);
        std::vector<B> buffer(count);
        B* ptr=rt.at(plan.projected);
        if(train) {
            for(size_t j=0;j<count;++j) {
                buffer[j]=__float2bfloat16(m.projection_grad[j]);
                if(!std::isfinite(__bfloat162float(buffer[j]))) throw std::invalid_argument("nonfinite dprojection");
            }
            check(cudaMemcpyAsync(ptr,buffer.data(),count*sizeof(B),cudaMemcpyHostToDevice,rt.stream));
            for(size_t i=plan.eval_end;i<plan.code.size();++i) plan.code[i](rt);
            check(cudaStreamSynchronize(rt.stream));
            return {};
        }
        check(cudaMemcpyAsync(buffer.data(),ptr,count*sizeof(B),cudaMemcpyDeviceToHost,rt.stream));
        check(cudaStreamSynchronize(rt.stream));
        std::vector<double> result(count);
        for(size_t j=0;j<count;++j) {
            result[j]=__bfloat162float(buffer[j]);
            if(!std::isfinite(result[j])) throw std::runtime_error("nonfinite projection");
        }
        return result;
    }
    pt::Evaluation post_run(pt::Micro m,bool train,bool add) {
        if(plan.projection || m.projection_grad) throw std::invalid_argument("expected a token head");
        if(train && (m.sink || plan.distill!=bool(m.teacher))) throw std::invalid_argument("wrong training objective");
        rt.teacher=m.teacher; rt.sink=m.sink;
        pt::Evaluation result; result.nll.resize(plan.n);
        auto copy=[&](Slot id,const void* data,size_t size) {
            check(cudaMemcpyAsync(rt.views[id].data(),data,size,cudaMemcpyHostToDevice,rt.stream));
        };
        copy(plan.ids,m.input,plan.n*sizeof(uint16_t));
        copy(plan.labels,m.labels,plan.n*sizeof(uint16_t));
        copy(plan.coefficient,m.coefficient,plan.n*sizeof(float));
        rt.training=train; rt.accumulate=add;
        size_t count=train?plan.code.size():plan.eval_end;
        for(size_t i=0;i<count;++i) plan.code[i](rt);
        check(cudaMemcpyAsync(result.nll.data(),rt.views[plan.loss].data(),plan.n*sizeof(float),
                              cudaMemcpyDeviceToHost,rt.stream));
        check(cudaStreamSynchronize(rt.stream));
        for(float nll:result.nll) if(!std::isfinite(nll)) throw std::runtime_error("nonfinite token NLL");
        return result;
    }
    Result post_update(const std::vector<pt::Micro>& batch,uint64_t step,float lr) {
        const auto& c=plan.c;
        if(batch.size()!=size_t(c.accum) || step==0 || step>c.steps || !std::isfinite(lr) || lr<0)
            throw std::invalid_argument("invalid post-training update");
        bool active=false;
        for(auto m:batch) {
            validate(m);
            if(bool(plan.projection)!=bool(m.projection_grad)) throw std::invalid_argument("incompatible projection gradient");
            if(plan.projection) {
                for(size_t j=0;j<size_t(plan.n)*plan.projection;++j) {
                    if(!std::isfinite(m.projection_grad[j])) throw std::invalid_argument("nonfinite projection gradient");
                    active |= m.projection_grad[j]!=0;
                }
            } else for(int j=0;j<plan.n;++j) active |= m.coefficient[j]!=0;
        }
        if(!active) throw std::invalid_argument("empty post-training gradient");
        rt.forwards=rt.backwards=0; double loss=0.;
        for(size_t i=0;i<batch.size();++i) {
            if(plan.projection) {projection_run(batch[i],true,i!=0); continue;}
            const auto e=post_run(batch[i],true,i!=0);
            for(int j=0;j<plan.n;++j) loss+=double(e.nll[j])*batch[i].coefficient[j];
        }
        return finish(float(loss),step,lr);
    }
    float run(const uint16_t* input,bool training,bool accumulate) {
        if(plan.post) throw std::logic_error("cannot run pretraining with a post-training plan");
        if(!input) throw std::invalid_argument("null input");
        for(int j=0;j<=plan.n;++j) if(input[j]>=plan.c.vocab) throw std::invalid_argument("token outside vocabulary");
        check(cudaMemcpyAsync(rt.views[plan.ids].data(),input,2*(plan.n+1),cudaMemcpyHostToDevice,rt.stream));
        rt.training=training; rt.accumulate=accumulate;
        size_t count=training?plan.code.size():plan.eval_end;
        for(size_t i=0;i<count;++i) plan.code[i](rt);
        float value;
        check(cudaMemcpyAsync(&value,rt.views[plan.scalar].data(),sizeof(value),cudaMemcpyDeviceToHost,rt.stream));
        check(cudaStreamSynchronize(rt.stream));
        if(!std::isfinite(value)) throw std::runtime_error("non-finite loss");
        return value/plan.n;
    }
    Result update(const uint16_t* input,uint64_t step,float lr) {
        auto& c=plan.c;
        if(!input || !step || step>c.steps || !std::isfinite(lr) || lr<0) throw std::invalid_argument("invalid update");
        rt.forwards=rt.backwards=0; float loss=0;
        for(int i=0;i<c.accum;++i) loss+=run(input+size_t(i)*plan.n,true,i>0)/c.accum;
        return finish(loss,step,lr);
    }
    Result finish(float loss,uint64_t step,float lr) {
        const auto& c=plan.c;
        if(rt.forwards!=c.accum*(2*c.layers-c.keep) || rt.backwards!=c.accum*c.layers)
            throw std::logic_error("unexpected attention execution count");
        auto tmp=rt.at<float>(plan.partials); size_t offset=0;
        for(size_t i=0;i<plan.params.size();++i) {
            if(!active.empty() && !active[i]) continue;
            const auto p=plan.params[i];
            math::square_sum(rt.at(p.grad),p.size(),tmp+offset,rt.stream);
            offset+=math::partials(p.size());
        }
        math::sum(tmp,int(offset),rt.at<float>(plan.scalar),rt.stream);
        float squared;
        check(cudaMemcpyAsync(&squared,rt.views[plan.scalar].data(),sizeof(float),cudaMemcpyDeviceToHost,rt.stream));
        check(cudaStreamSynchronize(rt.stream));
        float norm=std::sqrt(squared);
        if(!std::isfinite(norm) || !std::isfinite(loss)) throw std::runtime_error("non-finite gradient or loss");
        float scale=norm>c.clip?c.clip/norm:1.f;
        // Match the matrix-then-vector optimizer groups without reordering snapshots.
        size_t group=0;
        for(bool matrix:{true,false}) for(size_t i=0;i<plan.params.size();++i) {
            const auto p=plan.params[i];
            if((plan.adapter.rank || p.in>1)!=matrix) continue;
            if(!active.empty() && !active[i]) {++group; continue;} // keep original rounding stream
            wish::Opt opt{lr,c.beta,c.rho,matrix?c.decay:0.f,c.opt_eps,scale};
            wish::pem(rt.at(p.w),rt.at(p.grad),rt.at<unsigned short>(p.state),rt.at<signed char>(p.residual),
                      p.size(),opt,c.seed+group++,step,rt.stream);
        }
        check(cudaStreamSynchronize(rt.stream));
        return {loss,norm,scale,rt.forwards,rt.backwards};
    }
};

Decoder::Decoder(const Config& c):impl_(std::make_unique<Impl>(c)) {}
Decoder::Decoder(const Config& c,pt::Enabled opts):impl_(std::make_unique<Impl>(c,true,opts.projection,opts.adapter,opts.distill)) {}
std::vector<double> Decoder::project(pt::Micro m) {
    impl_->validate(m); return impl_->projection_run(m,false,false);
}
pt::Evaluation Decoder::score(pt::Micro m) {
    impl_->validate(m); return impl_->post_run(m,false,false);
}
Result Decoder::update(const std::vector<pt::Micro>& b,uint64_t step,float lr) {
    return impl_->post_update(b,step,lr);
}
void Decoder::trainable(const std::vector<uint8_t>& mask) {
    if(!impl_->plan.post) throw std::logic_error("invalid freezing plan");
    if(mask.size()!=impl_->plan.params.size() || std::find(mask.begin(),mask.end(),1)==mask.end() ||
       std::any_of(mask.begin(),mask.end(),[](uint8_t v){return v>1;}))
        throw std::invalid_argument("invalid trainable mask");
    impl_->active=mask;
}
Decoder::~Decoder()=default;
std::vector<Span> Decoder::base() {
    std::vector<Span> result;
    for(const auto& p:impl_->plan.frozen) {
        result.push_back(impl_->span(p.w));
        if(p.absmax!=none) result.push_back(impl_->span(p.absmax));
    }
    if(impl_->plan.book!=none) result.push_back(impl_->span(impl_->plan.book));
    return result;
}
void Decoder::validate_base() {
    auto& plan=impl_->plan;
    // A valid snapshot digest does not imply finite BF16 data. Check even
    // unreferenced embedding rows before rejecting/accepting the frozen base.
    constexpr size_t limit=1u<<18;
    std::vector<uint8_t> scratch(limit);
    for(const auto& p:plan.frozen) if(p.absmax==none) {
        const auto s=impl_->span(p.w);
        for(size_t offset=0;offset<s.bytes;offset+=limit) {
            const auto n=std::min(limit,s.bytes-offset);
            check(cudaMemcpyAsync(scratch.data(),static_cast<uint8_t*>(s.data)+offset,n,
                                  cudaMemcpyDeviceToHost,impl_->rt.stream));
            check(cudaStreamSynchronize(impl_->rt.stream));
            pt::check_base_bf(scratch.data(),n);
        }
    }
    if(!plan.adapter.nf4) return;
    auto copy=[&](Slot id,void* dst,size_t bytes){
        auto s=impl_->span(id);
        if(s.bytes!=bytes) throw std::logic_error("NF4 tensor length mismatch");
        check(cudaMemcpyAsync(dst,s.data,bytes,cudaMemcpyDeviceToHost,impl_->rt.stream));
        check(cudaStreamSynchronize(impl_->rt.stream));
    };
    std::array<float,16> book; copy(plan.book,book.data(),sizeof(book));
    if(std::memcmp(book.data(),pt::nf4_book.data(),sizeof(book))) throw std::invalid_argument("invalid NF4 codebook");
    for(const auto& p:plan.frozen) if(p.absmax!=none) {
        pt::Packed q(p.size());
        copy(p.w,q.codes.data(),q.codes.size());
        copy(p.absmax,q.scales.data(),q.scales.size()*sizeof(float));
        q.check(p.size());
    }
}
std::vector<Span> Decoder::weights() {
    std::vector<Span> s;
    for(auto p:impl_->plan.params) s.push_back(impl_->span(p.w));
    return s;
}
std::vector<Span> Decoder::state() {
    auto s=weights();
    for(auto p:impl_->plan.params) {s.push_back(impl_->span(p.state));s.push_back(impl_->span(p.residual));}
    return s;
}
std::vector<Span> Decoder::gradients() {
    std::vector<Span> s;
    for(auto p:impl_->plan.params) s.push_back(impl_->span(p.grad));
    return s;
}
Result Decoder::update(const uint16_t* input,uint64_t step,float lr) {return impl_->update(input,step,lr);}
float Decoder::evaluate(const uint16_t* input) {return impl_->run(input,false,false);}
size_t Decoder::planned_bytes(const Config& c,pt::Enabled x) {
    return Program(c,true,x.projection,x.adapter,x.distill).layout.bytes();
}
size_t Decoder::bytes() const {return impl_->plan.layout.bytes();}
} // namespace argo
