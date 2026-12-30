"""Eager-mode CUDA optimizers. Only the native implementation updates tensors."""
import ctypes
import math
from collections import defaultdict
from copy import deepcopy
from numbers import Real

import torch

from . import _native


_U64 = (1 << 64) - 1
_OPTIONS = ("lr", "beta", "rho", "weight_decay", "eps")


def _float32(name, x):
    if isinstance(x, torch.Tensor) and x.ndim == 0:
        x = x.item()
    if not isinstance(x, Real) or isinstance(x, bool):
        raise TypeError(f"{name} must be a real scalar")
    value = ctypes.c_float(x).value
    if not math.isfinite(value) or x < 0:
        raise ValueError(f"{name} must be finite and nonnegative in FP32")
    return value


def _counter(name, x):
    if type(x) is not int or not 0 <= x <= _U64:
        raise ValueError(f"{name} must be an unsigned 64-bit integer")
    return x


def _options(group, pem):
    lr, beta, rho, decay, eps = (_float32(k, group[k]) for k in _OPTIONS)
    if beta >= 1 or rho >= 1 or eps == 0 or (pem and not beta < rho):
        raise ValueError("Require 0 <= beta,rho < 1, eps > 0 and beta < rho for PEM16")
    if pem and eps > 3.75:
        raise ValueError("PEM16 eps exceeds the maximum representable scale")
    return lr, beta, rho, decay, eps


def _buffer(x, p, dtype, name, *, loading=False):
    if (not isinstance(x, torch.Tensor) or x.layout != torch.strided
            or x.dtype != dtype or x.shape != p.shape or not x.is_contiguous()
            or x.is_neg() or x.is_conj() or x.is_meta or x.is_inference()
            or (not loading and x.device != p.device)):
        raise ValueError(f"{name}: expected contiguous {dtype} with shape {tuple(p.shape)}"
                         f" on {p.device}" + (" or checkpoint device" if loading else ""))


def _parameter(p, device):
    if not p.is_cuda or (device is not None and p.device != device):
        raise ValueError("WishTrain requires parameters on a single CUDA device")
    _buffer(p, p, torch.bfloat16, "weight")
    if not 0 < p.numel() < 2**31:
        raise ValueError("Tensor element count must be in [1, 2**31)")


def _disjoint(writers, readers):
    # Distinct Parameter objects may still be views of the same CUDA storage.
    intervals = []
    for tensors, write in ((writers, True), (readers, False)):
        for x in tensors:
            start = x.data_ptr()
            intervals.append((start, start + x.numel() * x.element_size(), write))
    last_write = last_any = 0
    for start, end, write in sorted(intervals):
        if start < (last_any if write else last_write):
            raise ValueError("Overlapping weight, optimizer state or gradient buffers")
        last_any = max(last_any, end)
        if write:
            last_write = end


class _WishOptimizer(torch.optim.Optimizer):
    _pem = False

    def __init__(self, params, lr, beta, rho, weight_decay, eps, seed):
        self.seed = _counter("seed", seed)
        self.last_grad_norm = self.last_clip_scale = None
        self._device = None
        self._types = {"residual": torch.int8}
        if self._pem:
            self._types["packed"] = torch.int16  # opaque uint16 bits, never cast
        else:
            self._types.update(exp_avg=torch.float32, exp_avg_sq=torch.float32)
        super().__init__(params, dict(lr=lr, beta=beta, rho=rho, weight_decay=weight_decay, eps=eps))
        if self._device is None:
            raise ValueError("No parameters")
        if torch.cuda.get_device_capability(self._device) < (8, 6):
            raise RuntimeError("This build requires compute capability 8.6 or newer")
        _native.library()
        self.register_state_dict_post_hook(_save_metadata)

    def add_param_group(self, param_group):
        super().add_param_group(param_group)
        try:
            group = self.param_groups[-1]
            _options(group, self._pem)
            device = self._device
            for p in group["params"]:
                _parameter(p, device)
                device = p.device
            _disjoint([p for g in self.param_groups for p in g["params"]], [])
            self._device = device
        except Exception:
            self.param_groups.pop()
            raise

    def _validate_state(self, p, state, index, *, loading=False, seed=None):
        if set(state) != {*self._types, "seed", "step"} or not _counter("step", state["step"]):
            raise ValueError("Incomplete or invalid WishTrain optimizer state")
        base = self.seed if seed is None else seed
        if _counter("seed", state["seed"]) != ((base + index) & _U64):
            raise ValueError("Tensor seed mismatch: preserve parameter order")
        for name, dtype in self._types.items():
            _buffer(state[name], p, dtype, name, loading=loading)

    @torch.no_grad()
    def step(self, closure=None, *, clip_scale=None):
        """Clip globally to L2=1, or apply an external coefficient exactly once."""
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        if clip_scale is not None:
            clip_scale = _float32("clip_scale", clip_scale)
            if clip_scale > 1:
                raise ValueError("clip_scale must be in [0, 1]")

        work, writers, grads = [], [], []
        index = 0
        for group in self.param_groups:
            options = _options(group, self._pem)
            for p in group["params"]:
                _parameter(p, self._device)
                writers.append(p)
                grad = p.grad
                state = self.state.get(p)
                if state:
                    self._validate_state(p, state, index)
                    writers.extend(state[k] for k in self._types)
                if grad is not None:
                    _buffer(grad, p, torch.bfloat16, "gradient")
                    if state and state["step"] == _U64:
                        raise OverflowError("WishTrain step counter exhausted")
                    grads.append(grad)
                    work.append((p, grad, options, index, state))
                index += 1
        self.last_grad_norm = self.last_clip_scale = None
        if not work:
            return loss
        _disjoint(writers, grads)

        with torch.cuda.device(self._device):
            stream = torch.cuda.current_stream(self._device)
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("WishTrain v0.1 requires eager mode, not CUDA graph capture")
            # One host scalar synchronization. No gradient-sized FP32 tensor.
            norms = [torch.linalg.vector_norm(g, dtype=torch.float32) for g in grads]
            norm = torch.linalg.vector_norm(torch.stack(norms)).item()
            self.last_grad_norm = norm
            if not math.isfinite(norm):
                raise FloatingPointError("Non-finite gradient norm; no update was applied")
            if clip_scale is None:
                clip_scale = _float32("clip_scale", 1 / norm if norm > 1 else 1.0)
            elif norm * clip_scale > 1.0001:
                raise ValueError("External clip_scale must keep the global L2 norm <= 1")
            self.last_clip_scale = clip_scale

            # Allocate every missing state before launching the first in-place update.
            ready = []
            for p, grad, options, index, state in work:
                if not state:
                    state = {k: torch.zeros_like(p, dtype=t) for k, t in self._types.items()}
                    state.update(seed=(self.seed + index) & _U64, step=0)
                ready.append((p, grad, state, options))
            for p, grad, state, options in ready:
                _native.update(p, grad, state, options, clip_scale, stream)
                self.state[p] = state
        return loss

    @torch.no_grad()
    def stats(self):
        """Synchronizing on-demand snapshot over initialized states, including skipped tensors."""
        states = []
        for index, p in enumerate(p for g in self.param_groups for p in g["params"]):
            state = self.state.get(p)
            if state:
                _parameter(p, self._device)
                self._validate_state(p, state, index)
                states.append(state)
        with torch.cuda.device(self._device):
            return _native.snapshot(states, self._device, self._pem)

    def load_state_dict(self, state_dict):
        """Preserve integer codes and FP32 moments; the base loader casts both to BF16."""
        data = state_dict.copy()
        for hook in self._optimizer_load_state_dict_pre_hooks.values():
            result = hook(self, data)
            if result is not None:
                data = result
        meta = data.get("wishtrain", {})
        if meta.get("format") != 1 or meta.get("optimizer") != type(self).__name__:
            raise ValueError("Wrong WishTrain checkpoint format or optimizer")
        seed = _counter("seed", meta["seed"])
        groups = deepcopy(data["param_groups"])
        saved = data["state"]
        if len(groups) != len(self.param_groups) or sorted(saved) != meta["initialized"]:
            raise ValueError("Missing or extra parameter groups or state entries")
        restored = defaultdict(dict)
        index = 0
        for group, current in zip(groups, self.param_groups):
            params = current["params"]
            if (group.get("param_names") != current.get("param_names")
                    or group["params"] != list(range(index, index + len(params)))):
                raise ValueError("Parameter groups, names or order changed")
            _options(group, self._pem)
            group["params"] = params
            for p in params:
                _parameter(p, self._device)
                if index in saved:
                    state = saved[index]
                    self._validate_state(p, state, index, loading=True, seed=seed)
                    restored[p] = dict(state)
                    for name in self._types:
                        restored[p][name] = state[name].detach().to(device=p.device, copy=True)
                index += 1
        if len(restored) != len(saved):
            raise ValueError("Unknown parameter in optimizer checkpoint")
        # Commit only after all groups, shapes, types and counters have passed.
        self.__setstate__(dict(state=restored, param_groups=groups, seed=seed))
        self.last_grad_norm = self.last_clip_scale = None
        for hook in self._optimizer_load_state_dict_post_hooks.values():
            hook(self)


def _save_metadata(optimizer, data):
    # Reading optimizer.state[p] creates an empty defaultdict entry before the first step.
    data["state"] = {i: s for i, s in data["state"].items() if s}
    data["wishtrain"] = dict(format=1, optimizer=type(optimizer).__name__,
                             seed=optimizer.seed, initialized=sorted(data["state"]))


class PEM16(_WishOptimizer):
    """Native packed direction/scale plus signed BF16 weight compensation."""
    _pem = True

    def __init__(self, params, lr=1e-4, *, beta=0.5, rho=0.98, weight_decay=0.01,
                 eps=1e-9, seed=0):
        super().__init__(params, lr, beta, rho, weight_decay, eps, seed)


class NativeAdamW(_WishOptimizer):
    """Native bias-corrected AdamW; beta and rho are beta1 and beta2."""

    def __init__(self, params, lr=1e-4, *, beta=0.9, rho=0.98, weight_decay=0.01,
                 eps=1e-8, seed=0):
        super().__init__(params, lr, beta, rho, weight_decay, eps, seed)
