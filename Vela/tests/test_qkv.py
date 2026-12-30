"""Compare fused preparation and all trainable gradients to Nik eager."""
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/"benchmarks"), str(root.parent.parent/"Nik-120M")]
import nik, nik_fused as nf


def reference(x, qw, kw, c, s):
    b,t,_ = x.shape
    q,k,v = [p.view(b,t,-1,64) for p in x.split((768,256,256), dim=-1)]
    def rot(a,w):
        u = F.rms_norm(a.transpose(1,2), (64,), w, 1.e-6)
        return nik.rotate(u,c,s).transpose(1,2)
    return rot(q,qw),rot(k,kw),v


def case(b,t):
    def rand(*shape):
        return torch.randn(*shape, device="cuda",dtype=torch.bfloat16,requires_grad=True)
    phase = torch.randn(t,32,device="cuda")
    inputs = rand(b,t,1280), rand(64), rand(64), phase.cos().bfloat16(), phase.sin().bfloat16()
    gs = [torch.randn_like(rand(b,h,t,64)).transpose(1,2) for h in [12,4,4]]
    def run(f):
        out = f(*inputs)
        return (*[o.detach() for o in out], *torch.autograd.grad(out,inputs[:3],gs))
    ref = run(reference)
    fused = run(nf.qkv)
    assert all(torch.equal(x,y) for x,y in zip(fused,run(nf.qkv)))
    diffs = [((a.float()-b.float()).norm()/a.float().norm().clamp_min(1.e-9)).item()
             for a,b in zip(ref,fused)]
    print(t, "relative L2: q k v dx dwq dwk", diffs)
    assert all(e < .012 for e in diffs) and torch.equal(ref[2],fused[2])
    try:
        nf.qkv(*inputs[:-1], inputs[-1][:,:16])
    except ValueError:
        pass
    else:
        raise AssertionError("invalid table accepted")


torch.manual_seed(2026)
torch.use_deterministic_algorithms(True)
stream = torch.cuda.Stream()
with torch.cuda.stream(stream):
    for b,t in [(1,1),(2,17),(3,255),(3,8192)]:
        case(b,t)
stream.synchronize()
print("PASS")
