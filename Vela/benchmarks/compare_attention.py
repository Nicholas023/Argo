"""Time native GQA vs forced SDPA backends, including layout and KV gradients."""
import os, sys, json, statistics as st
from pathlib import Path
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/pytorch"))
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as sdpa
import vela_torch as vt


def test(mode, xs, dy, count):
    q, k, v = xs
    native = mode.endswith("gqa")
    backend = SDPBackend.CUDNN_ATTENTION if mode.startswith("cudnn") else SDPBackend.EFFICIENT_ATTENTION
    def step(events):
        events[0].record()
        if mode == "vela":
            o = vt.causal(q, k, v)
        else:
            keys, values = (z.transpose(1,2) for z in (k,v))
            if not native:
                keys, values = (z.repeat_interleave(3,1) for z in (keys,values))
            o = sdpa(q.transpose(1,2), keys, values, is_causal=True, enable_gqa=native).transpose(1,2).contiguous()
        events[1].record()
        grad = torch.autograd.grad(o, xs, dy)
        events[2].record()
        return (o.detach(), *grad)
    with sdpa_kernel(backend):
        ev = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
        for _ in range(3):
            step(ev)
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        timings = []
        for _ in range(count):
            step(ev)
            ev[-1].synchronize()
            timings.append([ev[i].elapsed_time(ev[j]) for i,j in ((0,1),(1,2),(0,2))])
        peak = (torch.cuda.max_memory_allocated()-base)/2**20
        first, second = step(ev), step(ev)
        assert all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a,b in zip(first,second))
        assert all(torch.isfinite(a).all() for a in first)
        return dict(mode=mode, median_ms=list(map(st.median,zip(*timings))),
                    extra_mib=peak, repeats=count, bitwise=True), first


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(2026)
    torch.cuda.set_per_process_memory_fraction(.84)
    def rand(h):
        return torch.randn((3,8192,h,64), device="cuda", dtype=torch.bfloat16)
    q, k, v, dy = rand(12), rand(4), rand(4), rand(12)
    xs = tuple(a.requires_grad_() for a in (q,k,v))
    ref = None
    for mode in ("efficient", "vela", "cudnn-gqa", "cudnn-repeat"):
        try:
            stats, result = test(mode, xs, dy, 20)
        except RuntimeError as e:
            if not mode.startswith("cudnn"):
                raise
            print(json.dumps(dict(mode=mode, error=str(e)[:450])))
            continue
        if ref is None:
            ref = result
        else:
            stats["relative_l2"] = [float((a.float()-b.float()).norm()/b.float().norm()) for a,b in zip(result,ref)]
            assert max(stats["relative_l2"]) < .025
        print(json.dumps(stats))
        del result


if __name__ == "__main__":
    main()
