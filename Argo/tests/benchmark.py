"""Fresh Nik comparison only. No official run, control or checkpoint paths."""
import argparse
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import struct
import subprocess
import sys
import tempfile
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
EXE = ROOT / "build" / ("argo.exe" if sys.platform == "win32" else "linux/argo")
NIK = Path(os.environ.get("ARGO_NIK", ROOT.parents[1] / "Nik-120M")).resolve()
DATA = NIK / "r1_data/part00"
sys.path.insert(0, str(NIK))
HEADER = struct.Struct("<8sIIIIQQQII")
BLOCK = struct.Struct("<IIQ")
DEV = 4


def mapped(model):
    for name, p in model.named_parameters():
        key = name.removesuffix(".weight").replace("blocks.", "layer.")
        yield ("embedding" if key == "embed" else key).encode("ascii"), p


def initial(path, model, torch):
    params = list(mapped(model))
    tag = b"argo.weights.v1"
    sha, weights = hashlib.sha256(), hashlib.sha256()
    total = sum(p.nbytes for _, p in params)
    with path.open("xb") as f:
        def write(blob):
            f.write(blob)
            sha.update(blob)
        write(HEADER.pack(b"ARGOSNP1", 1, HEADER.size + len(tag), 0, 0, 0, 0, total, len(params), len(tag)))
        write(tag)
        for name, p in params:
            blob = p.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()
            weights.update(blob)
            write(BLOCK.pack(len(name), 0, len(blob)))
            write(name)
            write(blob)
        f.write(sha.digest())
    return dict(weight_bytes=total, weights_sha256=weights.hexdigest(), groups=len(params))


def reference(path, model, torch, core):
    digest, weights = hashlib.sha256(), hashlib.sha256()
    with path.open("rb") as f, torch.no_grad():
        def read(n):
            b = f.read(n)
            if len(b) != n:
                raise ValueError("short snapshot")
            digest.update(b)
            return b
        h = HEADER.unpack(read(HEADER.size))
        assert h[:2] == (b"ARGOSNP1", 1) and h[3:5] == (0, 0) and h[6] == h[5] * MICRO
        assert h[2] == HEADER.size + h[-1] and h[-2] == 3 * len(list(model.parameters()))
        read(h[-1])
        for name, p in mapped(model):
            assert BLOCK.unpack(read(BLOCK.size)) == (len(name), 0, p.nbytes)
            assert read(len(name)) == name
            data = bytearray(read(p.nbytes))
            weights.update(data)
            p.copy_(torch.frombuffer(data, dtype=p.dtype).view_as(p))
        remaining = path.stat().st_size - f.tell() - 32
        assert remaining > 0
        while remaining:
            size = min(remaining, 4 << 20)
            read(size)
            remaining -= size
        assert digest.digest() == f.read(32) and not f.read(1)
        dev = torch.from_file(str(DATA / "dev.bin"), shared=False, size=DEV*MICRO+1, dtype=torch.uint16)
        losses = []
        model.eval()
        for i in range(DEV):
            x, y = core.batch(dev, i*MICRO, B, T)
            losses.append(core.chunked_loss(model.hidden(x), model.embed.weight, y, 512).item())
    return dict(step=h[5], batches=losses, loss=statistics.mean(losses), weights_sha256=weights.hexdigest(),
                snapshot_digest=digest.hexdigest(), tokens_sha256=hashlib.sha256(dev.numpy().tobytes()).hexdigest())


def torch_job(task, path):
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    import train as core
    import nik
    import torch
    torch.cuda.set_per_process_memory_fraction(.84)
    torch.use_deterministic_algorithms(True)
    torch.utils.deterministic.fill_uninitialized_memory = False
    random.seed(SEED)
    torch.manual_seed(SEED)
    core.load()
    model = nik.Nik()
    if task == "initial":
        return dict(torch=str(torch.__version__), device=torch.cuda.get_device_name(), **initial(path, model, torch))
    return reference(path, model, torch, core)


def child(task, path):
    cmd = [sys.executable, "-B", "-s", "-X", "utf8", __file__, "--config", CFG.name, "--child", task, str(path)]
    return json.loads(subprocess.check_output(cmd, cwd=ROOT, timeout=90))


def benchmark(work, warmup, steps):
    from gpu_meter import Telemetry
    init, dest, stop = work / "init.argo", work / "snapshot", work / "thermal.request"
    fresh = child("initial", init)  # Stop the Torch CUDA process before starting Argo.
    count = warmup + steps
    with (DATA / "train.bin").open("rb") as data:
        train_hash = hashlib.sha256(data.read((count * MICRO + 1) * 2)).hexdigest()
    args = [EXE, "train", "--config", CFG, "--train", DATA / "train.bin",
            "--dev", DATA / "dev.bin", "--init", init, "--out", dest, "--stop-file", stop,
            "--updates", count, "--warmup-steps", warmup, "--eval-every", count, "--eval-batches", DEV]

    class Meter(Telemetry):
        def read(self):
            row = super().read()
            mem = (c.c_ulonglong * 3)()  # nvmlMemory_t: total, free, used
            self.call("nvmlDeviceGetMemoryInfo", self.gpu, c.byref(mem))
            if row["temp_c"] >= 85:
                stop.touch()
            return dict(row, used_mib=mem[2] / 2**20)

    meter, events, times = Meter(), [], {}
    try:
        meter.thread.start()
        with subprocess.Popen(list(map(str, args)), cwd=ROOT, stdout=subprocess.PIPE) as proc:
            for line in proc.stdout:
                t = perf_counter()
                if meter.error:
                    stop.touch()
                event = json.loads(line)
                if event["event"] == "step":
                    times[event["step"]] = t
                if event["event"] != "save":
                    events.append(event)
            if proc.wait():
                raise RuntimeError("native training failed")
    finally:
        meter.close()
    if stop.exists():
        raise RuntimeError("thermal or telemetry guard")
    rows = [e for e in events if e["event"] == "step"]
    summary = events[-1]
    assert len(rows) == count and summary["timed_tokens"] == steps * MICRO
    assert all((e["forwards"], e["backwards"]) == (2*L-K, L) for e in rows)
    start, end = times[warmup], times[count]
    samples = [s for s in meter.rows if start <= s["t"] <= end]
    assert samples and summary["event"] == "summary"
    telemetry = {k: statistics.mean(s[k] for s in samples) for k in samples[0] if k != "t"}
    measured = rows[warmup:]
    tail = measured[-8:]
    watts = telemetry["power_w"]
    wall_speed = MICRO * steps / (end-start)
    native_eval, = (e for e in events if e["event"] == "eval")
    reference_eval = child("reference", dest / f"step-{count}.argo")
    assert reference_eval["step"] == count and native_eval["tokens"] == DEV*MICRO
    return dict(config=SPEC, initial=fresh, data_sha256=train_hash, summary=summary,
                telemetry=telemetry, samples=len(samples), wall_tokens_per_s=wall_speed,
                energy_mj_per_token=1000*watts/wall_speed, wall_seconds=end-start,
                temp_max=max(s["temp_c"] for s in meter.rows),
                idle_mib=meter.rows[0]["used_mib"], peak_mib=max(s["used_mib"] for s in samples),
                max_run_mib=max(s["used_mib"] for s in meter.rows),
                tail_tokens_per_s=1000*MICRO*len(tail)/sum(e["elapsed_ms"] for e in tail),
                native_eval=native_eval, reference=reference_eval, steps=rows)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--child", nargs=2, help=argparse.SUPPRESS)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--config", choices=("nik120m.cfg", "nik120m-b4.cfg"), default="nik120m.cfg")
    opts = parser.parse_args()
    CFG = ROOT / opts.config
    SPEC = dict(line.split("=", 1) for line in CFG.read_text().splitlines() if "=" in line and not line.startswith("#"))
    B, T, L, K, SEED = (int(SPEC[k]) for k in ("batch", "seq", "layers", "keep", "seed"))
    MICRO = B * T
    if opts.child:
        result = torch_job(opts.child[0], Path(opts.child[1]))
    else:
        if min(opts.steps, opts.warmup) < 1 or int(SPEC["accum"]) != 1:
            parser.error("requires positive warmup and measured steps, single microbatch")
        with tempfile.TemporaryDirectory(dir=ROOT / "build") as scratch:
            result = benchmark(Path(scratch), opts.warmup, opts.steps)
    print(json.dumps(result, allow_nan=False))
