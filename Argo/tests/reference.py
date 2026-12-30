"""Independent PyTorch check for an Argo native training fixture.

Usage: python tests/reference.py <fixture-directory>

The directory must contain five files and is never modified:
  weights.bin  initial weights, raw CPU BF16, one shared embedding
  grads.bin    raw pre-clip gradients in the same order, raw CPU BF16
  after.bin    weights after one PEM16 update, raw CPU BF16
  ids.bin      batch*seq+1 uint16 tokens (one-token-overlap batching)
  stats.txt    three floats: loss, pre-clip global L2 norm, clip scale

The reference runs on CPU in FP32 using PyTorch autograd. BF16 weights and
the BF16 RoPE tables are converted exactly; chunk=47 is used for the tied
vocabulary head. The native update is checked with an independent derivation
of the PEM16 step=1 kernel (beta=0.5, rho=0.98, opt_eps=1e-9, lr=1e-4).
"""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F


# Fixed native test configuration.
VOCAB = 256
LAYERS = 2
WIDTH = 128
HEADS = 2
KV_HEADS = 1
HEAD_DIM = 64
FFN = 320
EPS = 1e-6
THETA = 10000.0
BATCH = 2
SEQ = 65
CHUNK = 47
KEEP = 1
ACCUM = 1
CLIP = 1.0

# PEM16 / training defaults pinned by Nik-120M/train.py and the native config.
LR = 1e-4
DECAY = 0.01
BETA = 0.5
RHO = 0.98
OPT_EPS = 1e-9
SEED = 2026
STEP = 1

# Strict BF16-aware limits. The fixture has independent random weights, so
# relative L2 error is accumulated over every element of each tensor.
LOSS_ABS_TOL = 2e-3
LOSS_REL_TOL = 5e-4
GRAD_REL_TOL = 0.025
GRAD_COSINE_TOL = 0.9995
GRAD_NORM_RATIO_TOL = 0.03
NORM_REL_TOL = 0.015
NORM_ARITH_REL_TOL = 1e-4
SCALE_TOL = 1e-5
UPDATE_MAX_ULP = 1
UPDATE_EXACT_MIN = 0.99
END_TO_END_REL_L2_TOL = 0.002
END_TO_END_MAX_ABS_TOL = 1e-3
END_TO_END_WRONG_FRACTION_TOL = 0.01
END_TO_END_EXACT_MIN = 0.985

TOKENS = BATCH * SEQ + 1


@dataclass(frozen=True)
class ParameterSpec:
    name: str
    shape: tuple[int, ...]
    decay: float

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


def _make_specs() -> tuple[ParameterSpec, ...]:
    specs = [ParameterSpec("embedding", (VOCAB, WIDTH), DECAY)]
    for layer in range(LAYERS):
        prefix = f"layer.{layer}."
        specs.extend((
            ParameterSpec(prefix + "attn_norm", (WIDTH,), 0.0),
            ParameterSpec(prefix + "qkv", ((HEADS + 2 * KV_HEADS) * HEAD_DIM, WIDTH), DECAY),
            ParameterSpec(prefix + "q_norm", (HEAD_DIM,), 0.0),
            ParameterSpec(prefix + "k_norm", (HEAD_DIM,), 0.0),
            ParameterSpec(prefix + "out", (WIDTH, WIDTH), DECAY),
            ParameterSpec(prefix + "ffn_norm", (WIDTH,), 0.0),
            ParameterSpec(prefix + "gate_up", (2 * FFN, WIDTH), DECAY),
            ParameterSpec(prefix + "down", (WIDTH, FFN), DECAY),
        ))
    specs.append(ParameterSpec("norm", (WIDTH,), 0.0))
    return tuple(specs)


SPECS = _make_specs()
PARAMETERS = sum(spec.numel for spec in SPECS)
if PARAMETERS != 377_728:
    raise RuntimeError(f"unexpected fixture parameter count: {PARAMETERS}")

_OFFSETS: list[tuple[int, int]] = []
_offset = 0
for _spec in SPECS:
    _OFFSETS.append((_offset, _offset + _spec.numel))
    _offset += _spec.numel
OFFSETS = tuple(_OFFSETS)
DECAY_MASK = torch.cat([
    torch.full((spec.numel,), spec.decay, dtype=torch.float32) for spec in SPECS
])


class RMSNorm(torch.nn.Module):
    def __init__(self, width: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.ones(width, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + EPS)
        return x * scale * self.weight


class Linear(torch.nn.Module):
    def __init__(self, out_features: int, in_features: int):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.empty(out_features, in_features, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight)


def _rope_tables() -> tuple[torch.Tensor, torch.Tensor]:
    inverse = THETA ** (-torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM)
    phase = torch.outer(torch.arange(SEQ, dtype=torch.float32), inverse)
    return phase.cos().to(torch.bfloat16).float(), phase.sin().to(torch.bfloat16).float()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, odd * cos + even * sin), dim=-1).flatten(-2)


def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    length = q.shape[-2]
    scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(q.shape[-1])
    causal = torch.triu(torch.ones(length, length, dtype=torch.bool), diagonal=1)
    probs = torch.softmax(scores.masked_fill(causal, float("-inf")), dim=-1)
    return torch.matmul(probs, v)


class ReferenceBlock(torch.nn.Module):
    def __init__(self):
        super().__init__()
        kv = KV_HEADS * HEAD_DIM
        self.attn_norm = RMSNorm(WIDTH)
        self.qkv = Linear(WIDTH + 2 * kv, WIDTH)
        self.q_norm = RMSNorm(HEAD_DIM)
        self.k_norm = RMSNorm(HEAD_DIM)
        self.out = Linear(WIDTH, WIDTH)
        self.ffn_norm = RMSNorm(WIDTH)
        self.gate_up = Linear(2 * FFN, WIDTH)
        self.down = Linear(WIDTH, FFN)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, length, width = x.shape
        kv = KV_HEADS * HEAD_DIM
        q, k, v = self.qkv(self.attn_norm(x)).split((width, kv, kv), dim=-1)
        q = q.view(batch, length, HEADS, HEAD_DIM).transpose(1, 2)
        k = k.view(batch, length, KV_HEADS, HEAD_DIM).transpose(1, 2)
        v = v.view(batch, length, KV_HEADS, HEAD_DIM).transpose(1, 2)
        q = _rotate(self.q_norm(q), cos, sin)
        k = _rotate(self.k_norm(k), cos, sin)
        repeat = HEADS // KV_HEADS
        k = k.repeat_interleave(repeat, dim=1)
        v = v.repeat_interleave(repeat, dim=1)
        z = _attention(q, k, v).transpose(1, 2).reshape(batch, length, width)
        x = x + self.out(z)
        gate, up = self.gate_up(self.ffn_norm(x)).chunk(2, dim=-1)
        return x + self.down(F.silu(gate) * up)


class ReferenceNik(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Parameter(torch.empty(VOCAB, WIDTH, dtype=torch.float32))
        self.layer = torch.nn.ModuleList(ReferenceBlock() for _ in range(LAYERS))
        self.norm = RMSNorm(WIDTH)
        cos, sin = _rope_tables()
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)

    def load_flat(self, weights: torch.Tensor) -> None:
        if not weights.dtype == torch.bfloat16 or weights.numel() != PARAMETERS:
            raise ValueError("expected one contiguous BF16 vector of weights")
        params = list(self.named_parameters())
        actual = [name[:-7] if name.endswith(".weight") else name for name, _ in params]
        expected = [spec.name for spec in SPECS]
        if actual != expected:
            raise RuntimeError(f"reference parameter order mismatch: {actual} != {expected}")
        with torch.no_grad():
            for (name, param), spec, (start, end) in zip(params, SPECS, OFFSETS):
                if tuple(param.shape) != spec.shape:
                    raise RuntimeError(f"shape mismatch for {name}")
                param.copy_(weights[start:end].reshape(spec.shape).float())

    def forward(self, tokens: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if tuple(tokens.shape) != (BATCH, SEQ) or tuple(targets.shape) != (BATCH, SEQ):
            raise ValueError("unexpected token batch shape")
        x = F.embedding(tokens, self.embedding)
        cos = self.cos[:SEQ]
        sin = self.sin[:SEQ]
        for block in self.layer:
            x = block(x, cos, sin)
        hidden = self.norm(x).reshape(-1, WIDTH)
        labels = targets.reshape(-1)
        total = hidden.new_zeros((), dtype=torch.float32)
        for start in range(0, labels.numel(), CHUNK):
            end = start + CHUNK
            logits = F.linear(hidden[start:end], self.embedding)
            total = total + F.cross_entropy(logits, labels[start:end], reduction="sum") / labels.numel()
        return total


@dataclass(frozen=True)
class Fixture:
    weights: torch.Tensor
    grads: torch.Tensor
    after: torch.Tensor
    ids: torch.Tensor
    loss: float
    norm: float
    scale: float


def _read_bytes(path: Path, size: int) -> bytes:
    if not path.is_file():
        raise FileNotFoundError(f"missing fixture file: {path}")
    data = path.read_bytes()
    if len(data) != size:
        raise ValueError(f"{path.name}: expected {size} bytes, got {len(data)}")
    return data


def _read_bf16(path: Path, count: int) -> torch.Tensor:
    data = _read_bytes(path, count * 2)
    values = torch.frombuffer(bytearray(data), dtype=torch.uint16).view(torch.bfloat16).clone()
    if not bool(torch.isfinite(values.float()).all()):
        raise ValueError(f"{path.name}: non-finite BF16 value")
    return values


def load_fixture(directory: str | Path) -> Fixture:
    root = Path(directory)
    if not root.is_dir():
        raise NotADirectoryError(f"fixture directory not found: {root}")
    weights = _read_bf16(root / "weights.bin", PARAMETERS)
    grads = _read_bf16(root / "grads.bin", PARAMETERS)
    after = _read_bf16(root / "after.bin", PARAMETERS)
    ids_raw = _read_bytes(root / "ids.bin", TOKENS * 2)
    ids = torch.frombuffer(bytearray(ids_raw), dtype=torch.uint16).to(torch.int64)
    if bool((ids >= VOCAB).any()) or int(ids.min()) < 0:
        raise ValueError("ids.bin: token outside the fixed vocabulary")
    stats_path = root / "stats.txt"
    if not stats_path.is_file():
        raise FileNotFoundError(f"missing fixture file: {stats_path}")
    parts = stats_path.read_text(encoding="utf-8").split()
    if len(parts) != 3:
        raise ValueError(f"stats.txt: expected 3 floats (loss norm scale), got {len(parts)}")
    loss, norm, scale = (float(part) for part in parts)
    if not all(math.isfinite(value) for value in (loss, norm, scale)):
        raise ValueError("stats.txt: non-finite metric")
    if loss < 0 or norm < 0 or scale < 0:
        raise ValueError("stats.txt: negative loss, norm or scale")
    return Fixture(weights, grads, after, ids, loss, norm, scale)


def reference_loss_grads(weights: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    model = ReferenceNik()
    model.load_flat(weights)
    tokens = ids[:-1].view(BATCH, SEQ)
    targets = ids[1:].view(BATCH, SEQ)
    with torch.enable_grad():
        loss = model(tokens, targets)
        loss.backward()
    grads = []
    for name, param in model.named_parameters():
        if param.grad is None or not bool(torch.isfinite(param.grad).all()):
            raise RuntimeError(f"invalid reference gradient for {name}")
        grads.append(param.grad.detach().reshape(-1))
    return loss.detach(), torch.cat(grads)


def bf16_ulp_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Elementwise distance in BF16 representable steps (signed-magnitude order)."""
    if a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or a.shape != b.shape:
        raise ValueError("ULP distance requires same-shape BF16 tensors")
    ra = a.contiguous().view(torch.uint16).to(torch.int32)
    rb = b.contiguous().view(torch.uint16).to(torch.int32)
    ka = torch.where((ra & 0x8000) != 0, -(ra & 0x7FFF), ra & 0x7FFF)
    kb = torch.where((rb & 0x8000) != 0, -(rb & 0x7FFF), rb & 0x7FFF)
    return (ka - kb).abs()


def pem16_first_step(weights: torch.Tensor, grads: torch.Tensor, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Independent FP32 derivation of wish::pem with zero state and step=1."""
    if weights.dtype != torch.bfloat16 or grads.dtype != torch.bfloat16:
        raise ValueError("PEM16 expects BF16 weights and raw gradients")
    x = weights.float()
    scale32 = torch.tensor(scale, dtype=torch.float32)
    clipped = (grads.float() * scale32).to(torch.bfloat16).float()
    # old_m = old_s = 0, first = true in optim.cu.
    delta = (1.0 - BETA) * clipped
    momentum = delta
    denom = torch.maximum(torch.full_like(delta, OPT_EPS), torch.abs(delta))
    direction = torch.clamp(momentum / denom, -1.0, 1.0)
    updated = x - LR * (DECAY_MASK * x + direction)
    return updated, direction


def _gradient_metrics(native: torch.Tensor, reference: torch.Tensor) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for spec, (start, end) in zip(SPECS, OFFSETS):
        a = native[start:end].float()
        b = reference[start:end]
        norm_a = torch.linalg.vector_norm(a).item()
        norm_b = torch.linalg.vector_norm(b).item()
        if norm_b == 0 or norm_a == 0:
            raise ValueError(f"{spec.name}: zero reference or native gradient norm")
        rel = torch.linalg.vector_norm(a - b).item() / norm_b
        cosine = torch.dot(a, b).item() / (norm_a * norm_b)
        rows.append({
            "name": spec.name,
            "shape": spec.shape,
            "relative_l2": rel,
            "cosine": cosine,
            "norm_ratio": norm_a / norm_b,
        })
    return rows


def _update_metrics(weights: torch.Tensor, after: torch.Tensor, predicted: torch.Tensor) -> dict[str, object]:
    predicted_bf16 = predicted.to(torch.bfloat16)
    ulp = bf16_ulp_distance(after, predicted_bf16)
    before = weights.float()
    actual_delta = after.float() - before
    predicted_delta = predicted - before
    opposite = ((actual_delta > 0) & (predicted_delta < 0)) | ((actual_delta < 0) & (predicted_delta > 0))
    delta = after.float() - predicted
    relative_l2 = (torch.linalg.vector_norm(delta.double()).item()
                   / torch.linalg.vector_norm(predicted.double()).item())
    wrong = int(opposite.sum().item())
    return {
        "max_ulp": int(ulp.max().item()),
        "exact_fraction": float((ulp == 0).float().mean().item()),
        "relative_l2": relative_l2,
        "wrong_direction": wrong,
        "wrong_fraction": wrong / after.numel(),
        "max_abs_delta": float(delta.abs().max().item()),
    }


def evaluate_fixture(directory: str | Path) -> tuple[dict[str, object], list[str]]:
    fixture = load_fixture(directory)
    failures: list[str] = []

    def check(condition: bool, message: str) -> None:
        if not condition:
            failures.append(message)

    ref_loss, ref_grads = reference_loss_grads(fixture.weights, fixture.ids)
    native_loss = fixture.loss
    reference_loss = float(ref_loss.item())
    loss_abs = abs(reference_loss - native_loss)
    loss_rel = loss_abs / max(abs(native_loss), 1e-12)
    check(loss_abs <= LOSS_ABS_TOL, f"loss absolute error {loss_abs:.6g} > {LOSS_ABS_TOL}")
    check(loss_rel <= LOSS_REL_TOL, f"loss relative error {loss_rel:.6g} > {LOSS_REL_TOL}")

    fixture_norm = torch.linalg.vector_norm(fixture.grads.double()).item()
    reference_norm = torch.linalg.vector_norm(ref_grads.double()).item()
    norm_arith_rel = abs(fixture_norm - fixture.norm) / max(fixture.norm, 1e-12)
    check(
        norm_arith_rel <= NORM_ARITH_REL_TOL,
        f"stats norm differs from pre-clip raw grads.bin by {norm_arith_rel:.6g}; "
        "grads.bin must be raw pre-clip gradients",
    )
    expected_scale = CLIP / fixture.norm if fixture.norm > CLIP else 1.0
    scale_diff = abs(fixture.scale - expected_scale)
    check(scale_diff <= SCALE_TOL * max(1.0, abs(expected_scale)),
          f"clip scale {fixture.scale:.9g} != min(1, {CLIP}/norm) {expected_scale:.9g}")
    check(fixture.scale <= 1.0 + SCALE_TOL, f"clip scale exceeds 1: {fixture.scale}")
    norm_rel = abs(reference_norm - fixture_norm) / max(fixture_norm, 1e-12)
    check(norm_rel <= NORM_REL_TOL, f"global grad norm relative error {norm_rel:.6g} > {NORM_REL_TOL}")
    ref_scale = CLIP / reference_norm if reference_norm > CLIP else 1.0

    grad_rows = _gradient_metrics(fixture.grads, ref_grads)
    for row in grad_rows:
        name = row["name"]
        rel = row["relative_l2"]
        cosine = row["cosine"]
        ratio = row["norm_ratio"]
        check(rel <= GRAD_REL_TOL, f"{name}: relative L2 {rel:.6g} > {GRAD_REL_TOL}")
        check(cosine >= GRAD_COSINE_TOL, f"{name}: cosine {cosine:.8g} < {GRAD_COSINE_TOL}")
        check(abs(ratio - 1.0) <= GRAD_NORM_RATIO_TOL, f"{name}: norm ratio {ratio:.6g} outside tolerance")

    predicted, _ = pem16_first_step(fixture.weights, fixture.grads, fixture.scale)
    update = _update_metrics(fixture.weights, fixture.after, predicted)
    check(update["max_ulp"] <= UPDATE_MAX_ULP,
          f"PEM16 update max BF16 ULP error {update['max_ulp']} > {UPDATE_MAX_ULP}")
    check(update["exact_fraction"] >= UPDATE_EXACT_MIN,
          f"PEM16 update exact BF16 fraction {update['exact_fraction']:.6g} < {UPDATE_EXACT_MIN}")
    check(update["wrong_direction"] == 0,
          f"PEM16 update moved opposite to the expected direction in {update['wrong_direction']} elements")

    ref_as_bf16 = ref_grads.to(torch.bfloat16)
    predicted_ref, _ = pem16_first_step(fixture.weights, ref_as_bf16, ref_scale)
    end_to_end = _update_metrics(fixture.weights, fixture.after, predicted_ref)
    check(end_to_end["relative_l2"] <= END_TO_END_REL_L2_TOL,
          f"end-to-end update relative L2 error {end_to_end['relative_l2']:.6g} > {END_TO_END_REL_L2_TOL}")
    check(end_to_end["max_abs_delta"] <= END_TO_END_MAX_ABS_TOL,
          f"end-to-end update max absolute error {end_to_end['max_abs_delta']:.6g} > {END_TO_END_MAX_ABS_TOL}")
    check(end_to_end["wrong_fraction"] <= END_TO_END_WRONG_FRACTION_TOL,
          f"end-to-end direction mismatch fraction {end_to_end['wrong_fraction']:.6g} > {END_TO_END_WRONG_FRACTION_TOL}")
    check(end_to_end["exact_fraction"] >= END_TO_END_EXACT_MIN,
          f"end-to-end update exact BF16 fraction {end_to_end['exact_fraction']:.6g} < {END_TO_END_EXACT_MIN}")

    report: dict[str, object] = {
        "loss": {"native": native_loss, "reference": reference_loss, "abs_error": loss_abs, "rel_error": loss_rel},
        "norm": {
            "stats": fixture.norm,
            "from_native_grads": fixture_norm,
            "reference": reference_norm,
            "stats_rel_error": norm_arith_rel,
            "reference_rel_error": norm_rel,
        },
        "scale": {"native": fixture.scale, "expected": expected_scale, "reference": ref_scale, "abs_error": scale_diff},
        "gradients": grad_rows,
        "update": update,
        "end_to_end": end_to_end,
    }
    return report, failures


def verify(directory: str | Path) -> dict[str, object]:
    report, failures = evaluate_fixture(directory)
    if failures:
        raise ValueError("reference verification failed:\n  - " + "\n  - ".join(failures))
    return report


def print_report(report: dict[str, object]) -> None:
    loss = report["loss"]
    norm = report["norm"]
    scale = report["scale"]
    print(f"loss: native={loss['native']:.7g} reference={loss['reference']:.7g} "
          f"abs={loss['abs_error']:.3g} rel={loss['rel_error']:.3g}")
    print(f"grad norm: stats={norm['stats']:.9g} from_grads={norm['from_native_grads']:.9g} "
          f"reference={norm['reference']:.9g} rel={norm['reference_rel_error']:.3g}")
    print(f"clip scale: native={scale['native']:.9g} expected={scale['expected']:.9g} "
          f"reference={scale['reference']:.9g}")
    print("gradient groups (raw pre-clip BF16 vs FP32 autograd):")
    print(f"  {'name':24s} {'shape':16s} {'rel_L2':>10s} {'cosine':>11s} {'norm_ratio':>11s}")
    for row in report["gradients"]:
        shape = "x".join(str(value) for value in row["shape"])
        print(f"  {row['name']:24s} {shape:16s} {row['relative_l2']:10.5f} "
              f"{row['cosine']:11.7f} {row['norm_ratio']:11.6f}")
    update = report["update"]
    print(f"PEM16 first step (native raw grads): max_ulp={update['max_ulp']} "
          f"exact={update['exact_fraction']:.3%} wrong_direction={update['wrong_direction']}")
    end_to_end = report["end_to_end"]
    print(f"end-to-end reference update: rel_L2={end_to_end['relative_l2']:.6f} "
          f"max_abs={end_to_end['max_abs_delta']:.3g} "
          f"wrong_direction={end_to_end['wrong_direction']} ({end_to_end['wrong_fraction']:.3%}) "
          f"exact={end_to_end['exact_fraction']:.3%}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Compare an Argo native fixture against independent PyTorch.")
    parser.add_argument("directory", type=Path, help="directory containing weights/grads/after/ids/stats")
    args = parser.parse_args(argv)
    report, failures = evaluate_fixture(args.directory)
    print_report(report)
    if failures:
        raise ValueError("reference verification failed:\n  - " + "\n  - ".join(failures))
    print("[OK] Argo native fixture matches independent PyTorch FP32 + PEM16 first step")


if __name__ == "__main__":
    main()
