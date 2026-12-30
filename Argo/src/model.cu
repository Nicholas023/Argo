#include "model.hpp"
#include "layout.hpp"
#include "ops.cuh"
#include "attention.cuh"
#include "optim.cuh"
#include <algorithm>
#include <cmath>
#include <random>

namespace wish {
void Shape::validate() const {
    if (T<16 || T>512 || T%16 || C<64 || C>1024 || H<1 || H>32 || C%H ||
        (C/H!=32 && C/H!=64) || L<1 || L>32)
        throw std::invalid_argument("Invalid model dimensions");
}
void Settings::validate() const {
    shape.validate();
    if (accum<1 || accum>128 || !(lr>0 && lr<=0.1f && decay>=0 && decay<=1))
        throw std::invalid_argument("Invalid learning rate, decay or accumulation");
}
size_t Shape::bytes(bool adam) const {
    return size_t(parameters())*(adam ? 13 : 7) + size_t(tape()+scratch())*2
        + T+1 + size_t(T+blocks()+2)*4;
}

ByteLayout::ByteLayout(const Shape& s) {
    s.validate();
    argo::Layout t,r;
    const size_t n=s.hidden();
    auto add=[](argo::Layout& p,const std::string& name,size_t count) {
        p.add(name,count*sizeof(B),0,1,alignof(B));
    };
    for(int i=0;i<s.L;++i) {
        auto prefix=std::to_string(i)+".";
        add(t,prefix+"x",n); add(t,prefix+"norm",n); add(t,prefix+"qkv",3*n);
        add(t,prefix+"prob",s.scores()); add(t,prefix+"attn",n); add(t,prefix+"skip",n);
        add(t,prefix+"norm2",n); add(t,prefix+"fc",4*n); add(t,prefix+"act",4*n);
    }
    add(t,"x",n); add(t,"norm",n); add(t,"logits",s.T*256);
    add(r,"dy",n); add(r,"u",4*n); add(r,"v",4*n); add(r,"dp",s.scores()); add(r,"dlogits",s.T*256);
    t.plan(); r.plan();
    tape_count=t.bytes()/sizeof(B); scratch_count=r.bytes()/sizeof(B);
    if(tape_count!=s.tape() || scratch_count!=s.scratch()) throw std::logic_error("legacy layout mismatch");
    for(int i=0;i<s.L;++i) {
        auto off=[&](const char* key){return t.offset(std::to_string(i)+"."+key)/sizeof(B);};
        layers.push_back({off("x"),off("norm"),off("qkv"),off("prob"),off("attn"),off("skip"),
                          off("norm2"),off("fc"),off("act")});
    }
    final_x=t.offset("x")/sizeof(B); final_norm=t.offset("norm")/sizeof(B); logits=t.offset("logits")/sizeof(B);
    dy=r.offset("dy")/sizeof(B); u=r.offset("u")/sizeof(B); v=r.offset("v")/sizeof(B);
    dp=r.offset("dp")/sizeof(B); dlogits=r.offset("dlogits")/sizeof(B);
}

namespace {
Settings checked(Settings cfg) { cfg.validate(); return cfg; }
// A row-major affine-free projection Y = X W^T. cuBLAS sees transposed views.
struct Matrix { B* p; int rows, cols; };
struct Linear {
    cublasHandle_t h; Matrix w, dw;
    void forward(B* x, B* y, int t) const {
        const float one=1, zero=0; const int i=w.cols, o=w.rows;
        check(cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,o,t,i,&one,w.p,CUDA_R_16BF,i,
              x,CUDA_R_16BF,i,&zero,y,CUDA_R_16BF,o,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    }
    void backward(B* x, B* dy, B* dx, int t) const {
        const float one=1, zero=0; const int i=w.cols, o=w.rows;
        // dW += dY^T X; dX = dY W. Only parameter gradients persist across microbatches.
        check(cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_T,i,o,t,&one,x,CUDA_R_16BF,i,
              dy,CUDA_R_16BF,o,&one,dw.p,CUDA_R_16BF,i,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        check(cublasGemmEx(h,CUBLAS_OP_N,CUBLAS_OP_N,i,t,o,&one,w.p,CUDA_R_16BF,i,
              dy,CUDA_R_16BF,o,&zero,dx,CUDA_R_16BF,i,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    }
};
struct Stack {
    Shape s; cublasHandle_t h; B *w, *g, *tape; const ByteLayout& offsets;
    Linear linear(int off,int in,int out) const { return {h,{w+off,out,in},{g+off,out,in}}; }
    Linear head() const { return linear(s.parameters()-256*s.C,s.C,256); }
    B* at(int l) const { return tape+(l==s.L?offsets.final_x:offsets.layers[l].x); }
    struct Block {
        B *x,*norm,*qkv,*p,*a,*skip,*norm2,*fc,*act,*out;
        Linear qkv_proj, proj, up, down;
    };
    Block block(int l) const {
        const int c=s.C, f=c*c, off=(256+s.T)*c+12*l*f;
        const auto& a=offsets.layers[l];
        return {tape+a.x,tape+a.norm,tape+a.qkv,tape+a.prob,tape+a.attn,tape+a.skip,
            tape+a.norm2,tape+a.fc,tape+a.act,at(l+1),
            linear(off,c,3*c),linear(off+3*f,c,c),linear(off+4*f,c,4*c),linear(off+8*f,4*c,c)};
    }
};

// Fixed reduction order: no unordered global accumulation on gradient values.
__device__ float sum_block(float x) {
    __shared__ float v[256]; const int i=threadIdx.x;
    v[i]=x; __syncthreads();
    for(int d=128;d;d>>=1) { if(i<d) v[i]+=v[i+d]; __syncthreads(); }
    float result=v[0]; __syncthreads(); return result;
}
__global__ void squares(const B* g,int n,float* part) {
    float v=0;
    for(int i=blockIdx.x*1024+threadIdx.x; i<(blockIdx.x+1)*1024 && i<n; i+=256) {
        float a=__bfloat162float(g[i]); v+=a*a;
    }
    float a=sum_block(v); if(!threadIdx.x) part[blockIdx.x]=a;
}
__global__ void reduce(const float* x,int n,float* y,float scale) {
    float v=0; for(int i=threadIdx.x;i<n;i+=256) v+=x[i];
    v=sum_block(v); if(!threadIdx.x) *y+=scale*v;
}
} // namespace

Model::Model(const Settings& c) :
    offsets_(checked(c).shape), tape_(offsets_.tape_count), scratch_(offsets_.scratch_count), ids_(c.shape.T+1),
    losses_(c.shape.T), partial_(c.shape.blocks()), sum_(2), cfg(c),
    w(c.shape.parameters()), g(c.shape.parameters()),
    packed(c.adam?0:c.shape.parameters()), residual(c.shape.parameters()),
    first(c.adam?c.shape.parameters():0), second(c.adam?c.shape.parameters():0) {
    sum_.zero(); clear_grad();
}
std::vector<std::pair<void*, size_t>> Model::persistent() const {
    std::vector<std::pair<void*, size_t>> result{{w.data(),w.bytes()},{residual.data(),residual.bytes()}};
    if(cfg.adam) { result.emplace_back(first.data(),first.bytes()); result.emplace_back(second.data(),second.bytes()); }
    else result.emplace_back(packed.data(),packed.bytes());
    return result;
}

void Model::initialize() {
    const Shape s=cfg.shape; const int c=s.C;
    std::mt19937_64 rng(cfg.seed);
    std::vector<B> buf(1<<18);
    size_t cursor=0;
    auto fill=[&](int count,float stddev) {
        std::normal_distribution<float> dist(0,stddev);
        while(count) {
            int n=std::min(count,int(buf.size()));
            for(int i=0;i<n;i++) buf[i]=__float2bfloat16(dist(rng));
            check(cudaMemcpy(w.data()+cursor,buf.data(),n*sizeof(B),cudaMemcpyHostToDevice));
            count-=n; cursor+=n;
        }
    };
    fill((256+s.T)*c,0.02f);
    for(int l=0;l<s.L;l++) {
        fill(3*c*c,0.02f); fill(c*c,0.02f/std::sqrt(2.f*s.L));
        fill(4*c*c,0.02f); fill(4*c*c,0.02f/std::sqrt(2.f*s.L));
    }
    fill(c*256,0.02f);
    if(cursor!=s.parameters()) throw std::logic_error("Parameter layout mismatch");
    residual.zero(); packed.zero(); first.zero(); second.zero();
}

B* Model::forward() {
    const auto s=cfg.shape; const int t=s.T,c=s.C,n=s.hidden();
    const Stack stack{s,blas_.h,w.data(),g.data(),tape_.data(),offsets_};
    embedding(w.data(),w.data()+256*c,ids_.data(),stack.at(0),t,c);
    for(int l=0;l<s.L;l++) {
        auto b=stack.block(l);
        rms(b.x,b.norm,t,c);
        b.qkv_proj.forward(b.norm,b.qkv,t);
        attend(blas_.h,b.qkv,b.p,b.a,t,c,s.H);
        b.proj.forward(b.a,b.skip,t); add(b.skip,b.x,n);
        rms(b.skip,b.norm2,t,c);
        b.up.forward(b.norm2,b.fc,t); gelu(b.fc,b.act,4*n);
        b.down.forward(b.act,b.out,t); add(b.out,b.skip,n);
    }
    B* x=stack.at(s.L);
    auto norm=tape_.data()+offsets_.final_norm, logits=tape_.data()+offsets_.logits;
    rms(x,norm,t,c); stack.head().forward(norm,logits,t);
    check(cudaGetLastError()); return logits;
}

void Model::backward(B* dlogits) {
    const auto s=cfg.shape; const int t=s.T,c=s.C;
    const Stack stack{s,blas_.h,w.data(),g.data(),tape_.data(),offsets_};
    // dy is the residual highway. Reuse the 4C buffers once the MLP is done.
    B* ptr=scratch_.data(); B* dy=ptr+offsets_.dy; B* u=ptr+offsets_.u; B* v=ptr+offsets_.v; B* dp=ptr+offsets_.dp;
    B* x=stack.at(s.L);
    stack.head().backward(tape_.data()+offsets_.final_norm,dlogits,u,t); rms_backward(x,u,dy,t,c,false);
    for(int l=s.L-1;l>=0;l--) {
        auto b=stack.block(l);
        b.down.backward(b.act,dy,u,t); gelu_backward(b.fc,u,v,4*s.hidden());
        b.up.backward(b.norm2,v,u,t); rms_backward(b.skip,u,dy,t,c,true);
        b.proj.backward(b.a,dy,u,t);
        attend_backward(blas_.h,b.qkv,b.p,u,v,dp,t,c,s.H);
        b.qkv_proj.backward(b.norm,v,u,t); rms_backward(b.x,u,dy,t,c,true);
    }
    embedding_backward(dy,ids_.data(),g.data(),g.data()+256*c,t,c);
    check(cudaGetLastError());
}

void Model::accumulate(const Byte* tokens) {
    const auto s=cfg.shape;
    check(cudaMemcpy(ids_.data(),tokens,s.T+1,cudaMemcpyHostToDevice));
    B* dy=scratch_.data()+offsets_.dlogits;
    cross_entropy(forward(),ids_.data()+1,dy,losses_.data(),s.T,1.f/(s.T*cfg.accum));
    reduce<<<1,256>>>(losses_.data(),s.T,sum_.data(),1.f/(s.T*cfg.accum));
    backward(dy);
}

float Model::sequence(const Byte* tokens,bool train) {
    // Synchronous diagnostic for validation and gradient checks, separate from training sums.
    const auto s=cfg.shape;
    check(cudaMemcpy(ids_.data(),tokens,s.T+1,cudaMemcpyHostToDevice));
    B* dy=train?scratch_.data()+offsets_.dlogits:nullptr;
    cross_entropy(forward(),ids_.data()+1,dy,losses_.data(),s.T,1.f/(s.T*cfg.accum));
    if(train) backward(dy);
    std::vector<float> v(s.T); check(cudaMemcpy(v.data(),losses_.data(),losses_.bytes(),cudaMemcpyDeviceToHost));
    double total=0; for(auto item:v) total+=item; return float(total/s.T);
}

StepResult Model::update(U64 step) {
    int n=cfg.shape.parameters();
    squares<<<cfg.shape.blocks(),256>>>(g.data(),n,partial_.data());
    reduce<<<1,256>>>(partial_.data(),cfg.shape.blocks(),sum_.data()+1,1.f);
    float values[2]; check(cudaMemcpy(values,sum_.data(),sizeof(values),cudaMemcpyDeviceToHost));
    float norm=std::sqrt(values[1]);
    if(!std::isfinite(values[0]) || !std::isfinite(norm))
        throw std::runtime_error("Non-finite loss or gradient; skipped update. Reduce --lr.");
    const float scale=norm>1 ? 1.f/norm : 1.f;
    if(cfg.adam) adam(w.data(),g.data(),first.data(),second.data(),residual.data(),n,
        {cfg.lr,0.9f,0.98f,cfg.decay,1e-8f,scale},step);
    else pem(w.data(),g.data(),packed.data(),residual.data(),n,
        {cfg.lr,0.5f,0.98f,cfg.decay,1e-9f,scale},cfg.seed,step);
    check(cudaGetLastError()); sum_.zero(); clear_grad();
    return {values[0],norm};
}

std::vector<float> Model::predict(const Byte* context,int pos) {
    if(pos<0 || pos>=cfg.shape.T) throw std::out_of_range("Invalid position");
    check(cudaMemcpy(ids_.data(),context,cfg.shape.T,cudaMemcpyHostToDevice));
    B out[256]; check(cudaMemcpy(out,forward()+pos*256,sizeof(out),cudaMemcpyDeviceToHost));
    std::vector<float> result(256);
    for(int i=0;i<256;i++) result[i]=__bfloat162float(out[i]);
    return result;
}
} // namespace wish
