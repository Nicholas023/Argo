"""CUDA-event ceilings, not model throughput or hardware performance counters."""
import os, statistics, json
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch


def measure(fn, count):
    for _ in range(8):
        fn()
    pairs = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(5)]
    for a,b in pairs:
        a.record()
        for _ in range(count):
            fn()
        b.record()
    torch.cuda.synchronize()
    return [a.elapsed_time(b)/count for a,b in pairs]


def linear(m,n,k,count):
    x = torch.randn(m,k,device="cuda",dtype=torch.bfloat16)
    w = torch.randn(n,k,device="cuda",dtype=torch.bfloat16)
    y = x.new_empty(m,n)
    ms = measure(lambda:torch.mm(x,w.T,out=y),count)
    return dict(mnk=[m,n,k], repeats=count, ms=ms, tflops=2*m*n*k/(statistics.median(ms)*1e9))


if __name__ == "__main__":
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(2026)
    data = [linear(*s) for s in [(4096,4096,4096,24), (24576,1280,768,50),
                                  (24576,4096,768,16), (512,36864,768,64)]]
    src = torch.randn(128*2**20, device="cuda",dtype=torch.bfloat16)
    dst = torch.empty_like(src)
    ms = measure(lambda:dst.copy_(src),32)
    print(json.dumps(dict(gemm=data, copy_ms=ms, copy_rw_gbs=2*dst.nbytes/(1e6*statistics.median(ms)))))
