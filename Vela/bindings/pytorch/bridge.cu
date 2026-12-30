#include <vela/attention.hpp>
#include <cstdio>
#include <exception>

using B = vela::BFloat16;

#if defined(_WIN32)
#define VELA_API __declspec(dllexport)
#else
#define VELA_API __attribute__((visibility("default")))
#endif

// Borrow all buffers and the current stream. Never let C++ exceptions cross the ABI.
extern "C" VELA_API int vela_run(int b, int t, int h, int g,
    const B* q, const B* k, const B* v, B* o, float* lse, const B* dy,
    B* dq, B* dk, B* dv, void* scratch, size_t bytes, cudaStream_t stream,
    char* error, size_t capacity) noexcept {
    try {
        vela::AttentionPlan plan({b,t,h,g,64});
        if (dy) {
            plan.backward({q,k,v,o,lse,dy,dq,dk,dv,scratch,bytes,stream});
        } else {
            plan.forward({q,k,v,o,lse,nullptr,0,stream});
        }
        return 0;
    } catch (const std::exception& e) {
        std::snprintf(error, capacity, "%s", e.what());
        return 1;
    } catch (...) {
        return 2;
    }
}
