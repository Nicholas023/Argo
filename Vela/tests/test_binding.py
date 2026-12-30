import os, sys
from pathlib import Path
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bindings/pytorch"))
import torch
from torch.utils.checkpoint import checkpoint
import vela_torch as vt

torch.use_deterministic_algorithms(True)
torch.manual_seed(2026)
stream = torch.cuda.Stream()
calls = []
launch = vt._invoke

def count(*args):
    calls.append(len(args))
    launch(*args)

vt._invoke = count
with torch.cuda.stream(stream):
    for batch, length in ((2, 1), (2, 65), (2, 255), (4, 65), (9, 17)):
        xs = [torch.randn(batch, h, length, 64, device="cuda", dtype=torch.bfloat16).transpose(1,2).requires_grad_()
              for h in (12,4,4)]
        dy = torch.randn_like(xs[0])
        def case(fn):
            o = fn(*xs)
            return (o.detach(), *torch.autograd.grad(o, xs, dy))
        def ref(q, k, v):
            k, v = (x.float().repeat_interleave(3, 2).transpose(1,2) for x in (k,v))
            score = (q.float().transpose(1,2) @ k.mT) / 8
            mask = torch.ones_like(score, dtype=torch.bool).triu(1)
            return (score.masked_fill(mask, -torch.inf).softmax(-1) @ v).transpose(1,2).to(q.dtype)
        reference = case(ref)
        native = case(vt.causal)
        calls.clear()
        replay = case(lambda *args: checkpoint(vt.causal, *args, use_reentrant=False,
            preserve_rng_state=False, context_fn=vt.keep_attention))
        assert calls == [5,10], calls
        for a,b in zip(native,replay):
            assert torch.equal(a.view(torch.int16),b.view(torch.int16))
        rel = [float((x.float()-y.float()).norm()/y.float().norm().clamp_min(1e-6))
               for x,y in zip(native,reference)]
        print(length, "relative L2 O dQ dK dV", rel, "launches", calls)
        assert max(rel) < 0.015
    try:
        vt.causal(xs[0], xs[1], xs[2][:,:2])
    except ValueError:
        pass
    else:
        raise AssertionError("shape mismatch accepted")
stream.synchronize()
print("PASS")
