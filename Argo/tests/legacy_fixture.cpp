#include "model.hpp"
#include <fstream>
#include <iostream>
#include <filesystem>

int main(int argc,char** argv) try {
    if(argc!=2 || std::filesystem::exists(argv[1])) throw std::runtime_error("expected fresh output file");
    std::ofstream out(argv[1],std::ios::binary);
    out.exceptions(std::ios::badbit|std::ios::failbit);
    auto dump=[&](const void* p,size_t bytes) {
        std::vector<char> v(bytes); wish::check(cudaMemcpy(v.data(),p,bytes,cudaMemcpyDeviceToHost));
        out.write(v.data(),bytes);
    };
    for(bool adam:{false,true}) {
        wish::Settings c; c.adam=adam; c.shape={64,128,4,2};
        wish::Model m(c); m.initialize();
        std::vector<wish::Byte> data(c.shape.T+1);
        for(size_t i=0;i<data.size();++i) data[i]=wish::Byte(i*97+11);
        dump(m.w.data(),m.w.bytes());
        auto loss=m.sequence(data.data(),true); out.write(reinterpret_cast<char*>(&loss),sizeof(loss));
        dump(m.g.data(),m.g.bytes()); m.clear_grad();
        m.accumulate(data.data()); auto r=m.update(1);
        out.write(reinterpret_cast<char*>(&r.loss),sizeof(r.loss));
        out.write(reinterpret_cast<char*>(&r.norm),sizeof(r.norm));
        for(auto p:m.persistent()) dump(p.first,p.second);
    }
    out.close(); return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<"\n"; return 1;}
