"""Optional Nik-only speed experiments; never imported by the native Vela library."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import torch
from torch.autograd.function import once_differentiable


@lru_cache(None)
def lib():
    dll = ct.CDLL(str(Path(__file__).resolve().parents[1] / "build/nik_fused.dll"))
    ptr = ct.c_void_p
    dll.nik_gate.argtypes = [ct.c_int, ptr, ptr, ptr, ptr]
    dll.nik_nll.argtypes = [ct.c_int, ptr, ptr, ptr, ct.c_float, ptr]
    dll.nik_qkv.argtypes = [ct.c_int, ct.c_int] + [ptr]*13
    for fn in (dll.nik_gate, dll.nik_nll, dll.nik_qkv):
        fn.restype = ct.c_int
    return dll


def check(rc):
    if rc:
        raise RuntimeError(f"Nik experiment: CUDA launch error {rc}")


def bf(x):
    return x.is_cuda and x.dtype == torch.bfloat16 and x.is_contiguous() and not x.is_neg()


def _launch_qkv(inputs, outputs, grads):
    x = inputs[0]
    ptrs = [z.data_ptr() if z is not None else None for z in (*inputs,*outputs,*grads)]
    with torch.cuda.device(x.device):
        check(lib().nik_qkv(*x.shape[:2], *ptrs, torch.cuda.current_stream().cuda_stream))


class _QKV(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, wq, wk, cos, sin):
        if x.ndim != 3 or x.shape[-1] != 1280:
            raise ValueError("Expected [B,T,1280]")
        b,t,_ = x.shape
        inputs = x,wq,wk,cos,sin
        if (not (1 <= b <= 3 and 1 <= t <= 8192) or wq.shape != (64,) or wk.shape != (64,)
                or cos.shape != (t,32) or sin.shape != (t,32) or cos.requires_grad or sin.requires_grad
                or any(not bf(z) or z.device != x.device or z.data_ptr()%4 for z in inputs)):
            raise ValueError("Invalid Nik BF16 QKV inputs or fixed rotary tables")
        out = tuple(x.new_empty((b,t,h,64)) for h in (12,4,4))
        _launch_qkv(inputs, out, (None,)*4)
        ctx.save_for_backward(*inputs)
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dq, dk, dv):
        inputs = ctx.saved_tensors
        x,wq,wk = inputs[:3]
        dx,dwq,dwk = (torch.empty_like(z) for z in (x,wq,wk))
        scratch = x.new_empty(((x.size(0)*x.size(1)+15)//16,16,64), dtype=torch.float32)
        grads = tuple(z.resolve_neg().contiguous() if z.data_ptr()%4 == 0
                      else z.resolve_neg().clone(memory_format=torch.contiguous_format) for z in (dq,dk,dv))
        _launch_qkv(inputs, grads, (dx,dwq,dwk,scratch))
        return dx,dwq,dwk,None,None


qkv = _QKV.apply


class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if not bf(x) or x.ndim < 2 or x.size(-1) != 4096 or not 0 < x.numel() <= 24576*4096:
            raise ValueError("Expected contiguous BF16 CUDA [...,4096]")
        y = x.new_empty((*x.shape[:-1],2048))
        with torch.cuda.device(x.device):
            check(lib().nik_gate(x.numel()//4096, x.data_ptr(), None, y.data_ptr(),
                                 torch.cuda.current_stream().cuda_stream))
        ctx.save_for_backward(x)
        return y

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, = ctx.saved_tensors
        dy = dy.resolve_neg().contiguous()
        dx = torch.empty_like(x)
        with torch.cuda.device(x.device):
            check(lib().nik_gate(x.numel()//4096, x.data_ptr(), dy.data_ptr(), dx.data_ptr(),
                                 torch.cuda.current_stream().cuda_stream))
        return dx


swiglu = _Gate.apply


class _Head(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, ids, chunk):
        n = x.size(0)
        if (not bf(x) or not bf(w) or x.shape != (n,768) or w.shape != (36864,768)
                or not 1 <= n <= 24576 or not 1 <= chunk <= 2048 or ids.shape != (n,)
                or ids.dtype != torch.long or ids.is_neg() or not ids.is_contiguous()
                or not x.device == w.device == ids.device or torch.is_autocast_enabled("cuda")):
            raise ValueError("Expected Nik BF16 head and contiguous CUDA long targets")
        with torch.cuda.device(x.device):
            dx = torch.empty_like(x)
            dw = torch.zeros_like(w, dtype=torch.float32)
            losses = x.new_empty(n, dtype=torch.float32)
            stream = torch.cuda.current_stream().cuda_stream
            for i in range(0,n,chunk):
                s = slice(i,i+chunk)
                dz = torch.mm(x[s], w.T)
                check(lib().nik_nll(dz.size(0), dz.data_ptr(), ids[s].data_ptr(),
                                    losses[s].data_ptr(), 1/n, stream))
                torch.mm(dz, w, out=dx[s])
                torch.addmm(dw, dz.T, x[s], out_dtype=torch.float32, out=dw)
                del dz
            ctx.save_for_backward(dx, dw.to(w.dtype))
            return losses.mean()

    @staticmethod
    @once_differentiable
    def backward(ctx, scale):
        dx, dw = ctx.saved_tensors
        return dx*scale, dw*scale, None, None


def head(hidden, weight, ids, chunk):
    return _Head.apply(hidden.flatten(0,1), weight, ids.flatten(), chunk)
