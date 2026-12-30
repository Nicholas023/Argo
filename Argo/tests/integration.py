"""Isolated CLI regression. All writable paths are under a fresh test directory."""
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "build" / ("argo.exe" if sys.platform == "win32" else "linux/argo")
EXE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else DEFAULT


def cli(*args, error=None):
    r = subprocess.run([EXE, *map(str, args)], capture_output=True, encoding="utf-8",
                       errors="replace", cwd=ROOT, timeout=45)
    if error is not None:
        assert r.returncode == 1 and error in r.stderr, (args, r.stderr, r.stdout[-400:])
        return
    assert r.returncode == 0, (args, r.stderr, r.stdout[-400:])
    if args[0] in ("plan", "manifest"):
        return r.stdout
    events = [json.loads(line) for line in r.stdout.splitlines()]
    assert events[-1]["event"] == "summary"
    return events


def main(work):
    cfg = work / "配置.cfg"
    spec = (ROOT / "compact.cfg").read_text(encoding="utf-8")
    cfg.write_text(spec, encoding="utf-8")
    synth = [(i * 17 + i // 11) % 512 for i in range(410)]
    a, b, dev = (work / s for s in ("卷一.bin", "卷二.bin", "验证.bin"))
    def write(path, values):
        path.write_bytes(struct.pack(f"<{len(values)}H", *values))
    write(a, synth[:98])
    write(b, synth[97:])
    write(dev, synth[3:106])
    base = ["train", "--config", cfg, "--train", a, "--train", b, "--dev", dev]
    listing = work / "数据清单.txt"
    rows = cli("manifest", *base[1:]).splitlines()
    assert rows == ["argo-data-v1 vocab=512", *[
        f"{split} {i} {path.stat().st_size} {hashlib.sha256(path.read_bytes()).hexdigest()}"
        for split, i, path in [("train", 0, a), ("train", 1, b), ("dev", 0, dev)]]]
    data = "\r\n".join(rows) + "\r\n"
    for bad, message in [(data.replace("vocab=512", "vocab=256"), "mismatch"),
                         (data.replace("train 0 196", "train 0 194"), "mismatch"),
                         (data.split("dev ")[0], "truncated"), (data+"extra", "contains extra")]:
        listing.write_bytes(bad.encode())
        cli(*base, "--manifest", listing, error="manifest " + message)
    listing.write_bytes(data.encode("utf-8-sig"))
    write(a, [411, *synth[1:98]])
    cli(*base, "--manifest", listing, error="manifest mismatch at line 2")
    write(a, synth[:98])
    print("[OK] ordered manifest, SHA-256, sizes, vocabulary and modified shard rejection")
    run = [*base, "--manifest", listing, "--eval-every", 2, "--eval-batches", 2]
    d1, d2, log = work / "原始", work / "恢复", work / "性能.jsonl"
    full = cli(*run, "--updates", 4, "--warmup-steps", 1, "--perf", log,
               "--out", d1, "--save-every", 2)
    assert full[-1]["timed_tokens"] == 3 * 66 and full[-1]["evaluations"] == 2
    assert [r["step"] for r in full if r["event"] == "eval" and r["tokens"] == 66] == [2, 4]
    logged = log.read_bytes()
    assert [json.loads(line)["step"] for line in logged.splitlines()] == [1, 2, 3, 4]
    mid = d1 / "step-2.argo"
    raw = mid.read_bytes()
    assert hashlib.sha256(raw[:-32]).digest() == raw[-32:]
    assert struct.unpack_from("<QQ", raw, 24) == (2, 132)
    # Disable evaluation after the split: dev identity stays fixed.
    tail = cli(*base, "--resume", mid, "--updates", 2, "--out", d2)
    def metrics(rows):
        return [tuple(r[k] for k in ("step", "loss", "lr", "scale", "norm"))
                for r in rows if r["event"] == "step"]
    assert metrics(full)[2:] == metrics(tail)
    end = (d1 / "step-4.argo").read_bytes()
    assert end == (d2 / "step-4.argo").read_bytes()
    print("[OK] shard boundary, Chinese paths, eval, perf and byte-identical resume:",
          hashlib.sha256(end).hexdigest())
    stop = work / "stop.request"
    stop.write_bytes(b"preserve")
    saved = work / "stop-run"
    stopped = cli(*base, "--out", saved, "--stop-file", stop)
    assert stopped[-1]["stopped"] and stopped[-1]["step"] == 0 and stop.read_bytes() == b"preserve"
    fresh = cli(*base, "--resume", saved / "step-0.argo", "--updates", 50)
    assert fresh[-1]["step"] == 5 and fresh[-1]["reason"] == "target"
    assert metrics(full) == metrics(fresh)[:4]
    short = cli("train", "--config", cfg, "--train", a, "--updates", 50)[-1]
    assert short["step"] == 1 and short["exhausted"] and short["remaining_targets"] == 31
    cli(*base, "--out", d1, error="already exists")
    cli(*base, "--perf", log, error="performance record")
    assert log.read_bytes() == logged and mid.read_bytes() == raw
    cli(*base, "--init", mid, "--resume", mid, error="exclusive")
    cli(*base, "--init", mid, error="signature")
    bad = work / "bad.argo"
    def corrupt(blob, message):
        bad.write_bytes(blob)
        cli(*base, "--resume", bad, error=message)
    corrupt(raw[:52], "truncated")
    corrupt(raw + b"extra", "size mismatch")
    corrupt(raw[:-1] + bytes([raw[-1] ^ 1]), "digest mismatch")
    corrupt(raw[:8] + struct.pack("<I", 88) + raw[12:], "version")
    for step, cursor, message in [(2, 131, "cursor"), (6, 396, "schedule")]:
        payload = raw[:24] + struct.pack("<QQ", step, cursor) + raw[40:-32]
        corrupt(payload + hashlib.sha256(payload).digest(), message)
    write(dev, synth[4:107])
    cli(*base, "--resume", mid, error="signature")
    write(dev, synth[3:106])
    write(a, [411, *synth[1:98]])
    cli(*base, "--resume", mid, error="signature")
    write(a, synth[:98])
    cfg.write_text(spec.replace("seed=37", "seed=38"), encoding="utf-8")
    cli(*base, "--resume", mid, error="signature")
    print("[OK] progress cap, exhaustion, stop at boundary, integrity, identity and no replacement")
    for change, message in [("budget=16", "budget"), ("unknown_field=3", "unknown"),
                            ("seq=2", "duplicate"), ("lr=nan", "invalid")]:
        cfg.write_text(spec + "\n" + change + "\n", encoding="utf-8")
        cli("plan", "--config", cfg, error=message)
    for old, new in [("kv_heads=3", "kv_heads=2"), ("vocab=512", "vocab=65544"),
                     ("chunk=17", "chunk=34"), ("seq=33", "seq=8193"),
                     ("accum=2", "accum=2147483647"), ("heads=3", "heads=0")]:
        cfg.write_text(spec.replace(old, new, 1), encoding="utf-8")
        cli("plan", "--config", cfg, error="argo:")
    print("[OK] malformed configs, arithmetic limits, budget, backend capability checks")

    # Large logical plans must not allocate device memory.
    nik = (ROOT / "nik120m-b4.cfg").read_text(encoding="utf-8")
    assert "batch=4;seq=8192;" in cli("plan", "--config", ROOT / "nik120m-b4.cfg")
    for batch, error in [(8, "budget"), (63, None), (64, "training dimensions"),
                         (342, "Vela"), (2147483647, "Vela")]:
        trial = nik.replace("batch=4", f"batch={batch}")
        if batch != 8:
            trial = trial.replace("budget=3221225472", "budget=0")
        cfg.write_text(trial, encoding="utf-8")
        cli("plan", "--config", cfg, error=error)
    # Small model, odd row count, one real update across the 65535-row grid boundary.
    n = 257 * 257
    cfg.write_text("vocab=64\nlayers=1\nwidth=64\nheads=1\nkv_heads=1\nffn=128\n"
                   "batch=257\nseq=257\nchunk=2048\nkeep=1\nsteps=2\n", encoding="utf-8")
    data = work / "large-batch.bin"
    write(data, [(i * 11 + i // 17) % 64 for i in range(n+1)])
    events = cli("train", "--config", cfg, "--train", data, "--updates", 1)
    step, = (r for r in events if r["event"] == "step")
    assert step["tokens"] == n and step["norm"] > 0 and 0 < step["loss"] < 20
    assert events[-1]["updates"] == 1 and events[-1]["tokens"] == n
    print("[OK] batch and budget limits, full update at 257 x 257")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("tests require assertions")
    with tempfile.TemporaryDirectory(dir=EXE.parent) as scratch:
        main(Path(scratch))
