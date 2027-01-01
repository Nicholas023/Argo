#include "pt_cpu_ref.hpp"
#include "pt_vectors.hpp"
#include <iomanip>
#include <iostream>
#include <numeric>
#include <string>

using namespace argo;
using namespace argo::pt;
using Matrix=std::vector<Vec>;
namespace {
struct Errors {
    const char* label; double atol=1e-10,rtol=1e-9;
    size_t n=0,at=0,rt=0; double abs=0,rel=0;
    void check(double x,double y,size_t pos) {
        const double a=std::abs(x-y), r=a/std::max(std::abs(y),1e-300);
        if(!std::isfinite(x) || !std::isfinite(y) || a>atol+rtol*std::abs(y)) {
            std::cerr<<label<<" ["<<pos<<"] "<<x<<" vs "<<y<<" error "<<a<<"\n";
            throw std::runtime_error("mismatch");
        }
        ++n; if(a>abs) {abs=a; at=pos;} if(r>rel) {rel=r; rt=pos;}
    }
    void report() const {
        require(n!=0,"empty test");
        std::cout<<label<<" count="<<n<<" max_abs="<<abs<<" index="<<at
                 <<" max_rel="<<rel<<" index="<<rt<<"\n";
    }
};
// Alternate oracle: long-double exponentials and literal -log(probability).
// Bounded test inputs only. Not the production peak-subtracted CE.
double oracle(const Matrix& a,const Pool& g,const Embedding& e) {
    long double loss=0;
    auto scalar=[](const Vec& u,const Vec& v) {
        return std::inner_product(u.begin(),u.end(),v.begin(),0.L);
    };
    for(auto q:g.queries) {
        long double sum=0; std::vector<long double> hits;
        for(auto d:g.docs) {
            auto s=scalar(a[q],a[d]);
            if(e.l2) s/=std::sqrt(scalar(a[q],a[q])*scalar(a[d],a[d]));
            auto v=std::exp(s/e.temperature); sum+=v;
            if(g.rows[q]->candidate==g.rows[d]->candidate) hits.push_back(v);
        }
        for(auto hit:hits) loss-=std::log(hit/sum)/hits.size();
    }
    return double(loss/g.queries.size());
}
constexpr double h=1e-5;
void test_objective() {
    Row q1{1,7,1,1,{1,1}},q2{2,7,1,2,{1,2}},d1{3,8,1,1,{2,1}},d2{4,8,1,2,{2,2}},
        d3{5,8,1,1,{2,1}},hard{6,9,1,0,{2,3}};
    Pool g{1,{&q1,&q2,&d1,&d2,&d3,&hard}}; g.validate();
    Errors fwd{"infonce"}, grad{"both_sides",2e-6,2e-4};
    Matrix a{{1,0},{0,1},{1,0},{0,1},{1,0},{-1,0}};
    const double t=std::exp(1.);
    fwd.check(info_nce(g,Embedding("2:1:0"),a).loss,
              .5*(std::log(2*t+1+1/t)+std::log(t+3))-1.,0);
    for(auto spec:{"2:1:0","2:0.37:1","2:2:1"}) {
        Embedding e(spec); a={{.65,.4},{.1,-.67},{.12,.23},{.18,-.8},{.12,.23},{-.4,.1}};
        auto r=info_nce(g,e,a); fwd.check(r.loss,oracle(a,g,e),fwd.n);
        for(size_t i=0;i<a.size();++i) for(int j=0;j<2;++j) {
            auto b=a; b[i][j]+=h; double hi=oracle(b,g,e); b[i][j]-=2*h;
            grad.check(r.grads[i][j],(hi-oracle(b,g,e))/(2*h),grad.n);
        }
    }
    bool refused=false; try {normalize(a[0]=Vec(2),true);} catch(const std::invalid_argument&) {refused=true;}
    require(refused,"zero norm accepted"); fwd.report(); grad.report();
}

void test_project() {
    Config c=ptcpu_test::small_cfg(); c.batch=2; c.accum=2;
    Embedding e("4:0.8:1"); CpuDecoder d(c,Enabled{e.dim});
    Row q{1,7,1,1,{1,2},{0,0}},q2{2,7,1,2,{4,2,3},{0,0,0}},
        pos{3,8,1,1,{4,5},{0,0}},pos2{4,8,1,2,{7,3},{0,0}};
    Pool g{1,{&q,&q2,&pos,&pos2}}; g.validate();
    Batch b0(c,{&q,&q2}),b1(c,{&pos,&pos2});
    auto w=d.parameters(); auto before=w;
    auto independent=[&]() {
        Matrix rows; ptcpu_test::RefModel ref(c,w);
        for(auto* b:{&b0,&b1}) {
            Vec hidden; ref.nlls(b->input.data(),b->labels.data(),&hidden);
            for(size_t i=0;i<b->rows.size();++i) {
                size_t tok=i*c.seq+b->rows[i]->tokens.size()-1; Vec v(e.dim);
                for(int j=0;j<e.dim;++j) for(int k=0;k<c.width;++k)
                    v[j]+=hidden[tok*c.width+k]*w[w.size()-size_t(e.dim-j)*c.width+k];
                rows.push_back(v);
            }
        }
        return rows;
    };
    const auto reference=independent(); Matrix output; Errors diff{"projection"};
    for(auto* b:{&b0,&b1}) {
        auto raw=d.project(b->view()); auto changed=b->input;
        for(size_t i=0;i<b->rows.size();++i)
            for(size_t j=b->rows[i]->tokens.size();j<size_t(c.seq);++j) changed[i*c.seq+j]=6;
        auto v=b->view(); v.input=changed.data(); const auto pad=d.project(v);
        for(size_t i=0;i<b->rows.size();++i) {
            auto k=(i*c.seq+b->rows[i]->tokens.size()-1)*e.dim;
            for(int j=0;j<e.dim;++j) {
                require(raw[k+j]==pad[k+j],"padding leakage");
                diff.check(raw[k+j],reference[output.size()][j],diff.n);
            }
            output.emplace_back(raw.begin()+k,raw.begin()+k+e.dim);
        }
    }
    auto r=info_nce(g,e,output); diff.check(r.loss,oracle(reference,g,e),diff.n);
    std::vector<Micro> views{b0.view(),b1.view()};
    std::vector<std::vector<float>> dz(2,std::vector<float>(c.tokens()*e.dim));
    for(int i=0;i<4;++i) {
        auto k=(i%2*c.seq+g.rows[i]->tokens.size()-1)*e.dim;
        for(int j=0;j<e.dim;++j) dz[i/2][k+j]=float(r.grads[i][j]);
        views[i/2].projection_grad=dz[i/2].data();
    }
    d.update(views,1,c.lr); const auto updated=d.parameters();
    Errors bp{"backbone_head_diff",2e-6,2e-4}; size_t offset=0,blocks=0;
    for(auto& span:d.gradients()) {
        const size_t n=span.bytes/sizeof(double); const auto* grad=static_cast<const double*>(span.data);
        const size_t peak=std::max_element(grad,grad+n,[](double x,double y){return std::abs(x)<std::abs(y);})-grad;
        require(std::abs(grad[peak])>0,"disconnected gradient "+span.name);
        std::set<size_t> cols{0,n-1,peak};
        for(size_t i=1;i<=16;++i) cols.insert((i*1297+317)%n);
        for(auto j:cols) {
            const auto k=offset+j; w[k]=before[k]+h; auto hi=oracle(independent(),g,e);
            w[k]=before[k]-h; auto lo=oracle(independent(),g,e); w[k]=before[k];
            bp.check(grad[j],(hi-lo)/(2*h),k);
        }
        offset+=n; ++blocks;
    }
    require(offset==w.size() && blocks==11,"projection span layout");
    require(!std::equal(before.end()-256,before.end(),updated.end()-256),"head unchanged");
    diff.report(); bp.report();
}
}

int main() {
    try {
        std::cout<<std::setprecision(17); test_objective(); test_project();
        return 0;
    } catch(const std::exception& e) {std::cerr<<e.what()<<"\n"; return 1;}
}
