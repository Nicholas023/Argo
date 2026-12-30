"""Optional first-order PyTorch binding for Vela. Public tensor layout: BTHD."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import sys

import torch
from torch import Tensor
from torch.autograd.function import once_differentiable
from torch.utils.checkpoint import create_selective_checkpoint_contexts


def _library_path():
    if sys.platform == "win32":
        name = "vela_ops.dll"
    elif sys.platform.startswith("linux"):
        name = "vela_ops.so"
    else:
        raise RuntimeError("Vela PyTorch binding supports Linux and Windows only")
    return Path(__file__).resolve().parents[2] / "build" / name


@lru_cache(None)
def library():
    path = _library_path()
    if not path.is_file():
        raise RuntimeError(
            f"Missing Vela binding at {path}; build with CMake -DARGO_BUILD_BINDINGS=ON "
            "(or build_binding.cmd on Windows)"
        )
    dll = ct.CDLL(str(path))
    dll.vela_run.argtypes = [ct.c_int]*4 + [ct.c_void_p]*10 + [
        ct.c_size_t, ct.c_void_p, ct.c_char_p, ct.c_size_t]
    dll.vela_run.restype = ct.c_int
    return dll


def _invoke(q, k, v, o, lse, dy=None, dq=None, dk=None, dv=None, scratch=None):
    b, t, h, _ = q.shape
    err = ct.create_string_buffer(512)
    args = (q, k, v, o, lse, dy, dq, dk, dv, scratch)
    with torch.cuda.device(q.device):
        ptrs = [a.data_ptr() if a is not None else None for a in args]
        result = library().vela_run(b, t, h, k.size(2), *ptrs,
            0 if scratch is None else scratch.nbytes,
            torch.cuda.current_stream().cuda_stream, err, len(err))
    if result:
        raise RuntimeError(err.value.decode(errors="replace") or "Vela launch failed")


def _validate(q, k, v):
    if any(x.dtype != torch.bfloat16 or not x.is_cuda or x.device != q.device or
           x.ndim != 4 or x.shape[-1] != 64 or not x.is_contiguous() or x.is_neg()
           for x in (q, k, v)):
        raise ValueError("Expected contiguous BF16 CUDA [B,T,H,64] on one device")
    b, t, h, _ = q.shape
    g = k.shape[2]
    if (k.shape != v.shape or q.shape[:2] != k.shape[:2] or b < 1
            or not 1 <= t <= 8192 or not 1 <= h <= 12 or not 1 <= g <= h or h % g):
        raise ValueError("Invalid Vela GQA shape")


# An opaque dispatcher op lets selective checkpointing cache O and LSE together.
@torch.library.custom_op("vela::causal_fwd", mutates_args=(), device_types="cuda")
def _fwd(q: Tensor, k: Tensor, v: Tensor) -> tuple[Tensor, Tensor]:
    _validate(q, k, v)
    o = torch.empty_like(q)
    lse = q.new_empty(q.shape[:-1], dtype=torch.float32)
    _invoke(q, k, v, o, lse)
    return o, lse


def _setup(ctx, inputs, output):
    ctx.mark_non_differentiable(output[1])
    ctx.save_for_backward(*inputs, *output)
    ctx.set_materialize_grads(False)


@once_differentiable
def _backward(ctx, dy, unused):
    q, k, v, o, lse = ctx.saved_tensors
    if dy is None:
        return None, None, None
    dq, dk, dv = (torch.empty_like(x) for x in (q, k, v))
    _invoke(q, k, v, o, lse, dy.resolve_neg().contiguous(), dq, dk, dv, torch.empty_like(lse))
    return dq, dk, dv


_fwd.register_autograd(_backward, setup_context=_setup)


def causal(q, k, v):
    return _fwd(q.contiguous(), k.contiguous(), v.contiguous())[0]


def keep_attention():
    return create_selective_checkpoint_contexts([torch.ops.vela.causal_fwd.default])
