#pragma once
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace argo {
// Dense outer rows with a contiguous inner axis. Higher rank kernels flatten
// the leading axes; the model, not the allocator, owns the head/sequence split.
enum class DType { bf16, fp32, u16, i8, i32, bytes };
inline size_t item_size(DType t) {
    switch(t) {
        case DType::bf16: case DType::u16: return 2;
        case DType::fp32: case DType::i32: return 4;
        case DType::i8: case DType::bytes: return 1;
    }
    throw std::invalid_argument("unknown tensor type");
}
struct Shape {
    size_t rows,cols; DType type;
    Shape(size_t count, DType t=DType::bf16):Shape(count,1,t) {}
    Shape(size_t r,size_t c,DType t=DType::bf16):rows(r),cols(c),type(t) {
        if(!r || !c) throw std::invalid_argument("empty tensor");
        if(r>(std::numeric_limits<size_t>::max)()/c/item_size(t))
            throw std::overflow_error("tensor byte count overflow");
    }
    size_t stride() const {return cols;}
    size_t elements() const {return rows*cols;}
    size_t bytes() const {return elements()*item_size(type);}
};

// Non-owning; storage is a stable slot number, offset is in arena bytes.
class TensorView {
    unsigned char* base_;
public:
    size_t storage,offset; Shape shape; int device;
    TensorView(void* base,size_t capacity,size_t id,size_t at,Shape s,int gpu):
        base_(static_cast<unsigned char*>(base)),storage(id),offset(at),shape(s),device(gpu) {
        if(!base || at>capacity || s.bytes()>capacity-at ||
           (reinterpret_cast<uintptr_t>(base)+at)%item_size(s.type))
            throw std::out_of_range("invalid tensor binding or alignment");
    }
    void* data() const {return base_+offset;}
    TensorView rows(size_t first,size_t count) const {
        if(first>shape.rows || count>shape.rows-first) throw std::out_of_range("slice exceeds tensor");
        size_t at=offset+first*shape.stride()*item_size(shape.type);
        return {base_,offset+shape.bytes(),storage,at,{count,shape.cols,shape.type},device};
    }
};
} // namespace argo
