"""Check benchmark fusions against Nik eager math, including chunk tails."""
import os, sys
from pathlib import Path
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/"benchmarks"), str(ROOT.parent.parent/"Nik-120M")]
import torch
import nik_fused as nf
from nik_loss import chunked_loss


def rel(a,b):
    return ((a.float()-b.float()).norm()/b.float().norm().clamp_min(1e-8)).item()


def run():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(2026)
    def rand(*shape):
        return torch.randn(*shape,device="cuda",dtype=torch.bfloat16,requires_grad=True)
    x = rand(3,513,4096)
    a,b = x.chunk(2,dim=-1)
    native = nf.swiglu(x)
    eager = torch.nn.functional.silu(a)*b
    g = torch.randn_like(native)
    err = [rel(native,eager), rel(torch.autograd.grad(native,x,g)[0],torch.autograd.grad(eager,x,g)[0])]
    print("gate relL2 output,dx",err)
    assert max(err)<.001
    w = (rand(36864,768)*.02).detach().requires_grad_()
    for n,chunk in [(1,512),(519,512),(1025,1024)]:
        h = rand(1,n,768)
        ids = torch.randint(36864,(1,n),device="cuda")
        ids[0,0] = 36863
        ids[0,-1] = 0
        def pair(f):
            loss = f(h,w,ids,chunk)
            return loss, *torch.autograd.grad(loss,(h,w))
        test = pair(nf.head)
        ref = pair(chunked_loss)
        assert all(torch.equal(a,b) for a,b in zip(test,pair(nf.head)))
        err = [rel(a,b) for a,b in zip(test,ref)]
        print(n,"head relL2 loss,dx,dw",err)
        assert err[0]<1e-5 and max(err)<.001
    ids[0,0] = -1
    assert not torch.isfinite(nf.head(h,w,ids,1024)).item()


with torch.cuda.stream(torch.cuda.Stream()):
    run()
torch.cuda.synchronize()
print("PASS")
