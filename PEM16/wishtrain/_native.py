"""Private C ABI. Only pass validated contiguous device buffers here."""
import ctypes as C
from functools import lru_cache
from pathlib import Path
import sys

import torch


def _library_name():
    if sys.platform == "win32":
        return "_wish_cuda.dll"
    if sys.platform.startswith("linux"):
        return "_wish_cuda.so"
    raise RuntimeError("WishTrain CUDA bindings support Linux and Windows only")


@lru_cache(maxsize=1)
def library():
    name = _library_name()
    path = Path(__file__).resolve().with_name(name)
    if not path.is_file():
        raise RuntimeError(
            f"Missing {name}; build with CMake -DARGO_BUILD_BINDINGS=ON "
            "(or build_torch.cmd on Windows) or use the complete wheel"
        )
    lib = C.CDLL(str(path))
    lib.wish_abi.argtypes = []
    lib.wish_abi.restype = C.c_int
    if lib.wish_abi() != 1:
        raise RuntimeError("Incompatible WishTrain CUDA library; use a matching package")
    ptr, u64 = C.c_void_p, C.c_uint64
    lib.wish_step.argtypes = [ptr] * 5 + [C.c_int] + [C.c_float] * 6 + [u64, u64, ptr]
    lib.wish_step.restype = C.c_char_p
    lib.wish_hist.argtypes = [ptr, ptr, C.c_int, ptr, ptr]
    lib.wish_hist.restype = C.c_char_p
    return lib


def _check(error):
    if error:
        raise RuntimeError(error.decode("utf-8", errors="replace"))


def update(p, grad, state, options, scale, stream):
    first = state["packed"] if "packed" in state else state["exp_avg"]
    second = state.get("exp_avg_sq")
    residual = state["residual"]
    written = [p, first, residual]
    if second is not None:
        written.append(second)
    for tensor in (*written, grad):
        tensor.record_stream(stream)
    step = state["step"] + 1
    _check(library().wish_step(
        p.data_ptr(), grad.data_ptr(), first.data_ptr(),
        None if second is None else second.data_ptr(), residual.data_ptr(),
        p.numel(), *options, scale, state["seed"], step, stream.cuda_stream,
    ))
    # Autograd cannot otherwise see writes through external CUDA pointers.
    torch.autograd.graph.increment_version(written)
    state["step"] = step


def snapshot(states, device, pem):
    stream = torch.cuda.current_stream(device)
    bins = torch.zeros((3, 256), dtype=torch.int64, device=device)
    for state in states:
        residual = state["residual"]
        residual.record_stream(stream)
        if pem:
            state["packed"].record_stream(stream)
        _check(library().wish_hist(
            residual.data_ptr(), state["packed"].data_ptr() if pem else None,
            residual.numel(), bins.data_ptr(), stream.cuda_stream,
        ))
    residual, direction, scale = bins.tolist()
    n = sum(residual)
    result = {
        "count": n, "residual_hist": residual,
        "residual_zero_rate": residual[128] / n if n else 0.0,
        "residual_edge_rate": (residual[0] + residual[-1]) / n if n else 0.0,
    }
    if pem:
        result.update(
            direction_hist=direction, scale_hist=scale,
            direction_saturation_rate=(direction[1] + direction[-1]) / n if n else 0.0,
            scale_saturation_rate=scale[-1] / n if n else 0.0,
        )
    return result
