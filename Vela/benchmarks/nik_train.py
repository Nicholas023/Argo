"""Nik-120M, one fresh process per variant. Read training tokens; never touch runs."""
import argparse, hashlib, json, math, os, random, statistics, sys, time
from pathlib import Path
from types import MethodType

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "bindings/pytorch"), str(ROOT.parent.parent / "Nik-120M"),
                str(ROOT / "benchmarks")]
import torch
import torch.nn.functional as F
import train as core
import nik
from gpu_meter import Telemetry
import vela_torch as vt

TOKENS = 3 * 8192
MIB = 2**20


def vela_block(self, x, cos, sin):
    b, t, w = x.shape
    projected = self.qkv(self.attn_norm(x))
    if self.fused_qkv:
        q, k, v = self.fused_qkv(projected, self.q_norm.weight, self.k_norm.weight, cos, sin)
    else:
        qkv = projected.split(self.splits, dim=-1)
        q, k, v = (z.view(b, t, -1, self.head_dim) for z in qkv)
        q = nik.rotate(self.q_norm(q.transpose(1, 2)), cos, sin).transpose(1, 2)
        k = nik.rotate(self.k_norm(k.transpose(1, 2)), cos, sin).transpose(1, 2)
    del projected
    o = vt.causal(q, k, v)
    x = x + self.out(o.view(b, t, w))
    gu = self.gate_up(self.ffn_norm(x))
    if self.fused_gate:
        return x + self.down(self.fused_gate(gu))
    gate, up = gu.chunk(2, dim=-1)
    return x + self.down(F.silu(gate) * up)


def trace_stats(p):
    intervals = []
    times = {}
    for e in p.profiler.kineto_results.events():
        if e.device_type().name != "CUDA" or e.is_user_annotation():
            continue
        t, dt = e.start_ns(), e.duration_ns()
        intervals.append((t,t+dt))
        name = e.name()[:120]
        stat = times.setdefault(name, [0,0.0])
        stat[0] += 1
        stat[1] += dt / 1e6
    if not intervals:
        raise RuntimeError("CUDA activity data unavailable")
    intervals.sort()
    first = last = intervals[0][0]
    active = 0
    for start,end in intervals:
        active += max(0, end - max(start,last))
        last = max(last,end)
    return dict(span_ms=(last-first)/1e6, active_ms=active/1e6, entries=len(intervals),
                top=sorted(times.items(), key=lambda x:-x[1][1])[:20])


def partial_cache(model, keep):
    def hidden(self, tokens, *, recompute, keep_attention, retain_blocks):
        assert recompute and keep_attention and retain_blocks == 0
        x = self.embed(tokens)
        cos, sin = self.cos[:tokens.size(1)], self.sin[:tokens.size(1)]
        for i,block in enumerate(self.blocks):
            opts = {"context_fn": vt.keep_attention} if i < keep else {}
            x = nik.checkpoint(block, x, cos, sin, preserve_rng_state=False, use_reentrant=False, **opts)
        return self.norm(x)
    model.hidden = MethodType(hidden, model)


@torch.no_grad()
def evaluate(model):
    # Always evaluate with the original Nik implementation, even for fused runs.
    from nik_loss import chunked_loss
    model.eval()
    dev = torch.from_file(str(core.ROOT / "r1_data/part00/dev.bin"), shared=False,
                          size=4*TOKENS+1, dtype=torch.uint16)
    values = []
    for i in range(4):
        x,y = core.batch(dev, i*TOKENS, 3, 8192)
        h = model.embed(x)
        for block in model.blocks:
            h = nik.Block.forward(block, h, model.cos[:8192], model.sin[:8192])
        values.append(chunked_loss(model.norm(h), model.embed.weight, y, 512).item())
    digest = hashlib.sha256()
    for p in model.parameters():
        digest.update(p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return dict(loss=statistics.mean(values), batches=values, weights_sha256=digest.hexdigest(),
                tokens_sha256=hashlib.sha256(dev.numpy().tobytes()).hexdigest())


def train(a, meter):
    args = core.parse_args(["--optimizer", "pem16", "--out", "unused", "--low-memory",
        "--keep-attention", "--steps", "97656", "--warmup", "1000", "--lr", "0.0001",
        "--batch", "3", "--seq", "8192", "--accum", "1", "--loss-chunk", str(a.chunk)])
    torch.cuda.set_per_process_memory_fraction(.84)
    torch.use_deterministic_algorithms(True)
    if a.no_prefill:
        # Isolated process only. Keep deterministic algorithms; skip debug poison writes.
        torch.utils.deterministic.fill_uninitialized_memory = False
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    wish = core.load()
    model = nik.Nik()
    if sum(p.numel() for p in model.parameters()) != 129002240:
        raise RuntimeError("Unexpected Nik model")
    counts = [0,0]
    if a.mode == "vela":
        import nik_fused
        if a.fuse in ("head", "both"):
            core.chunked_loss = nik_fused.head
        nik._keep_attention = vt.keep_attention
        for block in model.blocks:
            block.forward = MethodType(vela_block, block)
            block.fused_qkv = nik_fused.qkv if a.qkv else None
            block.fused_gate = nik_fused.swiglu if a.fuse in ("gate", "both") else None
        if a.keep < 16:
            partial_cache(model, a.keep)
        invoke = vt._invoke
        def counted(*args):
            counts[int(len(args) > 5)] += 1
            invoke(*args)
        vt._invoke = counted
    opt, sched = core.build(model, wish.PEM16, args)
    n = a.steps + a.warmup
    path = core.ROOT / "r1_data/part00/train.bin"
    data = torch.from_file(str(path), shared=False, size=n*TOKENS+1, dtype=torch.uint16)
    if data.int().max().item() >= model.cfg.vocab:
        raise ValueError("Invalid training token")
    token_hash = hashlib.sha256(data.numpy().tobytes()).hexdigest()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(6)]
    marks = dict(zip(("data", "forward", "loss"), events))
    def mark(name):
        marks[name].record()
        if name == "loss":
            peaks.append(torch.cuda.max_memory_allocated()/MIB)
    rows = []
    torch.cuda.synchronize()
    for i in range(n):
        if meter.error or any(s["temp_c"] >= 85 for s in meter.rows):
            raise RuntimeError("Thermal guard or meter error")
        counts[:] = [0,0]
        if i == a.warmup:
            begin = time.perf_counter()
        peaks = []
        if a.trace and i == n-1:
            prof = torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                      torch.profiler.ProfilerActivity.CUDA])
            prof.start()
        tic = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        loss = core.loss_at(model, data, i * TOKENS, args, mark)
        events[3].record()
        peaks.append(torch.cuda.max_memory_allocated()/MIB)
        loss.backward()
        events[4].record()
        peaks.append(torch.cuda.max_memory_allocated()/MIB)
        value = loss.detach().item()
        if not math.isfinite(value):
            raise FloatingPointError("Nonfinite loss")
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        events[5].record()
        torch.cuda.synchronize()
        end = time.perf_counter()
        if a.trace and i == n-1:
            prof.stop()
        if a.mode == "vela" and counts != [32-a.keep,16]:
            raise RuntimeError(f"Unexpected launches: {counts}")
        rows.append(dict(step=i+1, wall_ms=1000*(end-tic), loss=value, norm=float(opt.last_grad_norm),
            cumulative_peaks=peaks, attention_calls=list(counts) if a.mode == "vela" else None,
            peak=torch.cuda.max_memory_allocated()/MIB, reserved=torch.cuda.max_memory_reserved()/MIB,
            ms=[x.elapsed_time(y) for x,y in zip(events,events[1:])]))
    samples = [r for r in meter.rows if begin <= r["t"] <= end]
    measured = rows[a.warmup:]
    result = dict(options=vars(a), seed=args.seed, data_sha256=token_hash, torch=str(torch.__version__),
        tokens_per_s=TOKENS*a.steps/(end-begin), steps=rows,
        mean_ms=list(map(statistics.mean,zip(*(r["ms"] for r in measured)))),
        peak=max(r["peak"] for r in measured), reserved=max(r["reserved"] for r in measured),
        samples=len(samples), temp_max=max(r["temp_c"] for r in meter.rows),
        telemetry={k:statistics.mean(r[k] for r in samples) for k in samples[0] if k!="t"} if samples else {})
    if a.trace:
        result = dict(options=vars(a), trace=trace_stats(prof), step=rows[-1])
    elif a.evaluate:
        if meter.error or any(s["temp_c"] >= 85 for s in meter.rows):
            raise RuntimeError("Thermal guard or meter error")
        result["reference"] = evaluate(model)
    print(json.dumps(result, allow_nan=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["efficient", "vela"])
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--steps", type=int, default=6)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--trace", action="store_true", help="Profile final update; do not use for timing")
    p.add_argument("--keep", type=int, choices=range(17), default=16)
    p.add_argument("--fuse", choices=("none", "gate", "head", "both"), default="none")
    p.add_argument("--qkv", action="store_true", help="Fuse QK normalization, RoPE and packing")
    p.add_argument("--no-prefill", action="store_true", help="Skip torch.empty debug fills in this process")
    p.add_argument("--evaluate", action="store_true", help="Run four untimed original Nik dev batches")
    args = p.parse_args()
    if args.trace and args.evaluate:
        p.error("Profile separately from validation")
    if (args.qkv or args.no_prefill) and args.mode != "vela":
        p.error("QKV and prefill experiments require Vela")
    if args.fuse != "none" and args.mode != "vela":
        p.error("Fusions are for the Vela experiment only")
    if args.keep < 16 and args.mode != "vela":
        p.error("Partial cache requires Vela")
    if not (1 <= args.steps <= 32 and 1 <= args.warmup <= 6 and 1 <= args.chunk <= 2048):
        p.error("Out of bounds")
    meter = Telemetry()
    try:
        if meter.read()["temp_c"] >= 82:
            raise RuntimeError("Wait for GPU cooldown")
        meter.thread.start()
        with core.efficient_training():
            train(args, meter)
    finally:
        meter.close()
