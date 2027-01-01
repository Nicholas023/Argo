#!/usr/bin/env python3
"""CPU-only tests for the standalone argo_export command.

Run from the repository root with Python in -B mode:
  <python> -B Argo/tests/pt_export_test.py
The tests create only temporary synthetic configs and token shards; they never
query a GPU, run the CUDA runner, use real data, or modify the legacy format.
"""
import hashlib
import json
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

DEV = pathlib.Path(__file__).resolve().parents[2]
EXE = DEV / "build" / ("pt-host/argo_export.exe" if sys.platform == "win32" else "pt-linux/argo_export")
if len(sys.argv) >= 3 and sys.argv[1] == "--exe":
    EXE = pathlib.Path(sys.argv[2]).resolve()
    del sys.argv[1:3]
MAGIC = b"ARGOSNP1"
PRIME = 1099511628211


def parse_snapshot(blob):
    if len(blob) < 56 + 32:
        raise ValueError("truncated")
    if blob[:8] != MAGIC:
        raise ValueError("bad magic")
    (version, header_bytes, flags, reserved, step, cursor, state_bytes,
     nblocks, sigbytes) = struct.unpack_from("<IIIIQQQII", blob, 8)
    if version != 1 or flags != 0 or reserved != 0:
        raise ValueError("header flags/version")
    if header_bytes != 56 + sigbytes or not (1 <= sigbytes <= 4096):
        raise ValueError("header size")
    if not (1 <= nblocks <= 65535):
        raise ValueError("block count")
    sig = blob[56:56 + sigbytes]
    pos = 56 + sigbytes
    blocks = []
    for _ in range(nblocks):
        if pos + 16 > len(blob):
            raise ValueError("truncated block header")
        name_len, block_reserved, data_bytes = struct.unpack_from("<IIQ", blob, pos)
        pos += 16
        if block_reserved != 0 or not (1 <= name_len <= 255):
            raise ValueError("block header")
        if pos + name_len + data_bytes > len(blob):
            raise ValueError("truncated block")
        name = blob[pos:pos + name_len].decode("ascii")
        pos += name_len
        data = blob[pos:pos + data_bytes]
        pos += data_bytes
        blocks.append((name, data))
    if state_bytes != sum(len(d) for _, d in blocks):
        raise ValueError("state bytes")
    if pos + 32 != len(blob):
        raise ValueError("size")
    if hashlib.sha256(blob[:-32]).digest() != blob[-32:]:
        raise ValueError("digest")
    return {
        "version": version, "header_bytes": header_bytes, "flags": flags,
        "reserved": reserved, "step": step, "cursor": cursor,
        "state_bytes": state_bytes, "blocks": blocks,
        "signature": sig.decode("ascii"), "signature_bytes": sig,
    }


def build_snapshot(signature, step, cursor, blocks, version=1, flags=0, reserved=0):
    sig = signature.encode("ascii") if isinstance(signature, str) else signature
    out = bytearray(struct.pack(
        "<8sIIIIQQQII", MAGIC, version, 56 + len(sig), flags, reserved, step,
        cursor, sum(len(d) for _, d in blocks), len(blocks), len(sig)))
    out += sig
    for name, data in blocks:
        nb = name.encode("ascii")
        out += struct.pack("<IIQ", len(nb), 0, len(data)) + nb + data
    out += hashlib.sha256(out).digest()
    return bytes(out)


def read_blocks(path):
    p = parse_snapshot(pathlib.Path(path).read_bytes())
    return p["blocks"]


def layout(c):
    w = c["width"]
    f = c["ffn"]
    d = w // c["heads"]
    kv = d * c["kv_heads"]
    params = [("embedding", c["vocab"] * w)]
    for i in range(c["layers"]):
        prefix = "layer.%d." % i
        params += [
            (prefix + "attn_norm", w),
            (prefix + "qkv", (w + 2 * kv) * w),
            (prefix + "q_norm", d),
            (prefix + "k_norm", d),
            (prefix + "out", w * w),
            (prefix + "ffn_norm", w),
            (prefix + "gate_up", (2 * f) * w),
            (prefix + "down", w * f),
        ]
    params.append(("norm", w))
    return params


def supply_signature(files):
    h = 14695981039346656037

    def mix_bytes(data):
        nonlocal h
        for b in data:
            h = ((h ^ b) * PRIME) & 0xffffffffffffffff

    def mix_u64(v):
        nonlocal h
        for _ in range(8):
            h = ((h ^ (v & 0xff)) * PRIME) & 0xffffffffffffffff
            v >>= 8

    mix_bytes(b"argo-supply-v1")
    mix_u64(len(files))
    for p in files:
        data = pathlib.Path(p).read_bytes()
        mix_u64(len(data))
        mix_bytes(data)
    return "argo-supply-v1:%016x" % h


CONFIG = {
    "vocab": 8, "layers": 1, "width": 64, "heads": 1, "kv_heads": 1, "ffn": 8,
    "batch": 1, "seq": 2, "chunk": 2, "keep": 0, "accum": 1, "full": 0,
    "steps": 1, "warmup": 0,
}


def config_text(c):
    return "".join("%s=%s\n" % (k, c[k]) for k in [
        "vocab", "layers", "width", "heads", "kv_heads", "ffn", "batch",
        "seq", "chunk", "keep", "accum", "full", "steps", "warmup"])


class ExportTest(unittest.TestCase):
    def setUp(self):
        self.tmp = pathlib.Path(tempfile.mkdtemp(prefix="pt_export_test_", dir=EXE.parent))
        self.cfg = CONFIG.copy()
        self.cfg_path = self.tmp / "decoder.cfg"
        self.cfg_path.write_text(config_text(self.cfg), encoding="ascii")
        self.train = self.tmp / "train.u16"
        self.train.write_bytes(struct.pack("<3H", 1, 2, 3))
        self.train2 = self.tmp / "train2.u16"
        self.train2.write_bytes(struct.pack("<3H", 1, 2, 4))
        self.dev = self.tmp / "dev.u16"
        self.dev.write_bytes(struct.pack("<3H", 1, 2, 3))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_tool(self, args, expect=0):
        p = subprocess.run([str(EXE)] + [str(a) for a in args], cwd=str(DEV),
                           text=True, capture_output=True)
        if expect == 0 and p.returncode != 0:
            self.fail("command failed (%d): %s\nstdout=%s\nstderr=%s" % (
                p.returncode, args, p.stdout, p.stderr))
        if expect != 0 and p.returncode == 0:
            self.fail("command unexpectedly succeeded: %s\nstdout=%s" % (args, p.stdout))
        return p

    def run_json(self, args):
        p = self.run_tool(args)
        lines = [x for x in p.stdout.splitlines() if x.strip()]
        self.assertEqual(len(lines), 1, p.stdout)
        return json.loads(lines[0]), p

    def make_old(self, name="old.argo", kind="weights", extra=()):
        out = self.tmp / name
        args = ["make-old", "--config", self.cfg_path, "--out", out, "--kind", kind]
        args += list(extra)
        j, _ = self.run_json(args)
        return out, j

    def export(self, source, prefix="out", extra=()):
        out1 = self.tmp / (prefix + "1.argo")
        out2 = self.tmp / (prefix + "2.argo")
        args = ["export", "--config", self.cfg_path, "--source", source,
                "--out", out1, "--again", out2]
        args += list(extra)
        j, _ = self.run_json(args)
        return out1, out2, j

    def test_weights_make_old_export_identity_idempotent(self):
        old, mj = self.make_old(kind="weights")
        p = parse_snapshot(old.read_bytes())
        self.assertEqual(p["signature"], "argo.weights.v1")
        self.assertEqual((p["step"], p["cursor"]), (0, 0))
        self.assertEqual(len(p["blocks"]), len(layout(self.cfg)))
        expected = [(n, e * 2) for n, e in layout(self.cfg)]
        self.assertEqual([(n, len(d)) for n, d in p["blocks"]], expected)
        self.assertEqual(mj["file_sha256"], hashlib.sha256(old.read_bytes()).hexdigest())
        self.assertEqual(mj["fresh_equal"], True)
        self.assertEqual(mj["identity"], mj["fresh_identity"])

        out1, out2, j = self.export(old)
        self.assertEqual(j["source_mode"], "weights")
        self.assertEqual(j["output_signature"], "argo.weights.v1")
        self.assertEqual((j["output_step"], j["output_cursor"]), (0, 0))
        self.assertEqual(j["fresh_equal"], True)
        self.assertEqual(j["identity"], mj["identity"])
        self.assertEqual(j["identity"], j["fresh_identity"])
        self.assertEqual(j["file_equal"], True)
        self.assertEqual(j["weight_blocks"], len(layout(self.cfg)))
        self.assertEqual(j["output_blocks"], len(layout(self.cfg)))
        self.assertEqual(j["out_sha256"], hashlib.sha256(out1.read_bytes()).hexdigest())
        self.assertEqual(j["again_sha256"], hashlib.sha256(out2.read_bytes()).hexdigest())
        self.assertEqual(out1.read_bytes(), out2.read_bytes())
        o1 = parse_snapshot(out1.read_bytes())
        self.assertEqual(o1["signature"], "argo.weights.v1")
        self.assertEqual((o1["step"], o1["cursor"]), (0, 0))
        self.assertEqual(o1["blocks"], p["blocks"])
        self.assertEqual(list(self.tmp.glob("out*.partial*")), [])

        idj, _ = self.run_json(["identity", "--config", self.cfg_path, "--snapshot", out1])
        self.assertEqual(idj["fresh_equal"], True)
        self.assertEqual(idj["identity"], mj["identity"])
        self.assertEqual(idj["file_sha256"], hashlib.sha256(out1.read_bytes()).hexdigest())
        idf, _ = self.run_json(["identity", "--config", self.cfg_path])
        self.assertEqual(idf["identity"], mj["identity"])
        self.assertEqual(idf["fresh_equal"], True)

        # Re-export an already exported file; output must be byte-identical.
        out3, out4, j2 = self.export(out1, prefix="re")
        self.assertEqual(out3.read_bytes(), out1.read_bytes())
        self.assertEqual(out4.read_bytes(), out1.read_bytes())
        self.assertEqual(j2["identity"], mj["identity"])
        self.assertEqual(j2["fresh_equal"], True)

    def test_runner_state_exports_weights_only(self):
        old, mj = self.make_old(kind="state", extra=["--train", self.train, "--step", "1"])
        self.assertTrue(mj["signature"].startswith("argo-runner-1|config="))
        self.assertEqual(mj["step"], 1)
        self.assertEqual(mj["cursor"], 2)
        self.assertEqual(mj["blocks"], 3 * len(layout(self.cfg)))
        cfg_sig = mj["config_signature"]
        train_sig = supply_signature([self.train])
        expected_sig = "argo-runner-1|config=%d:%s|train=%d:%s|dev=%d:none" % (
            len(cfg_sig), cfg_sig, len(train_sig), train_sig, len("none"))
        self.assertEqual(mj["signature"], expected_sig)
        p = parse_snapshot(old.read_bytes())
        self.assertEqual(p["signature"], expected_sig)
        weights = [(n, d) for n, d in p["blocks"] if not n.endswith(".pem") and not n.endswith(".residual")]
        self.assertEqual(len(weights), len(layout(self.cfg)))
        self.assertTrue(any(any(d) for n, d in p["blocks"] if n.endswith(".pem")))
        self.assertTrue(any(any(d) for n, d in p["blocks"] if n.endswith(".residual")))

        out1, out2, j = self.export(old, extra=["--train", self.train])
        self.assertEqual(j["source_mode"], "runner-state")
        self.assertEqual((j["source_step"], j["source_cursor"]), (1, 2))
        self.assertEqual(j["fresh_equal"], True)
        self.assertEqual(j["identity"], mj["identity"])
        self.assertEqual(parse_snapshot(out1.read_bytes())["blocks"], weights)
        self.assertEqual(out1.read_bytes(), out2.read_bytes())
        self.assertEqual(j["weight_blocks"], len(layout(self.cfg)))
        self.assertEqual(j["file_equal"], True)
        self.assertEqual(list(self.tmp.glob("*.partial*")), [])

    def test_runner_signature_cases(self):
        old, _ = self.make_old(kind="state", extra=["--train", self.train, "--step", "1"])
        for extra, needle in [
            ([], "pass --train"),
            (["--train", self.train2], "does not match"),
            (["--train", self.train, "--dev", self.dev], "does not match"),
        ]:
            out1 = self.tmp / "sig1.argo"
            out2 = self.tmp / "sig2.argo"
            p = self.run_tool(["export", "--config", self.cfg_path, "--source", old,
                               "--out", out1, "--again", out2] + extra, expect=1)
            self.assertIn(needle, p.stderr)
            self.assertFalse(out1.exists())
            self.assertFalse(out2.exists())

        # A dev snapshot only verifies when the same --dev is supplied.
        oldd, mjd = self.make_old("dev.argo", kind="state",
                                  extra=["--train", self.train, "--dev", self.dev])
        out1, out2, jd = self.export(oldd, prefix="dev", extra=["--train", self.train, "--dev", self.dev])
        self.assertEqual(jd["identity"], mjd["identity"])
        p = self.run_tool(["export", "--config", self.cfg_path, "--source", oldd,
                           "--out", self.tmp / "x1", "--again", self.tmp / "x2",
                           "--train", self.train], expect=1)
        self.assertIn("does not match", p.stderr)
        self.assertFalse((self.tmp / "x1").exists())

    def test_bad_signature_and_progress(self):
        good, _ = self.make_old(kind="weights")
        p = parse_snapshot(good.read_bytes())
        blocks = p["blocks"]
        cases = [
            build_snapshot("argo.weights.v2", 0, 0, blocks),
            build_snapshot("argo.weights.v1", 1, 0, blocks),
            build_snapshot("argo.weights.v1", 0, 2, blocks),
        ]
        for i, blob in enumerate(cases):
            src = self.tmp / ("sigbad%d.argo" % i)
            src.write_bytes(blob)
            out1 = self.tmp / ("sb%d1.argo" % i)
            out2 = self.tmp / ("sb%d2.argo" % i)
            q = self.run_tool(["export", "--config", self.cfg_path, "--source", src,
                               "--out", out1, "--again", out2], expect=1)
            self.assertTrue("signature" in q.stderr or "step=0" in q.stderr, q.stderr)
            self.assertFalse(out1.exists())
            self.assertFalse(out2.exists())

    def test_corruption_and_layout_errors(self):
        old, _ = self.make_old(kind="weights")
        blob = old.read_bytes()
        p = parse_snapshot(blob)
        blocks = p["blocks"]
        variants = {}
        variants["flip_digest"] = blob[:-1] + bytes([blob[-1] ^ 1])
        variants["truncate"] = blob[:-5]
        variants["append"] = blob + b"\x00"
        mid = 56 + p["signature_bytes"].__len__() + 16 + len(p["blocks"][0][0]) + 3
        variants["flip_data"] = blob[:mid] + bytes([blob[mid] ^ 1]) + blob[mid + 1:]
        variants["swap_names"] = build_snapshot(
            "argo.weights.v1", 0, 0, [(blocks[1][0], blocks[0][1]), (blocks[0][0], blocks[1][1])] + blocks[2:])
        variants["extra_block"] = build_snapshot("argo.weights.v1", 0, 0, blocks + [("extra", b"\x01")])
        variants["wrong_length"] = build_snapshot(
            "argo.weights.v1", 0, 0, [(blocks[0][0], blocks[0][1] + b"\x00")] + blocks[1:])
        variants["bad_version"] = build_snapshot("argo.weights.v1", 0, 0, blocks, version=2)
        variants["bad_flags"] = build_snapshot("argo.weights.v1", 0, 0, blocks, flags=1)
        variants["bad_reserved"] = build_snapshot("argo.weights.v1", 0, 0, blocks, reserved=1)
        variants["bad_magic"] = b"ARGOSNP2" + blob[8:]
        for i, (name, data) in enumerate(variants.items()):
            src = self.tmp / ("bad_%s.argo" % name)
            src.write_bytes(data)
            out1 = self.tmp / ("bad%sa.argo" % i)
            out2 = self.tmp / ("bad%sb.argo" % i)
            q = self.run_tool(["export", "--config", self.cfg_path, "--source", src,
                               "--out", out1, "--again", out2], expect=1)
            self.assertTrue(q.stderr.startswith("argo_export: "), (name, q.stderr))
            self.assertFalse(out1.exists(), name)
            self.assertFalse(out2.exists(), name)

    def test_runner_progress_validation(self):
        base, _ = self.make_old("base.argo", kind="state", extra=["--train", self.train])
        p = parse_snapshot(base.read_bytes())
        sig = p["signature_bytes"]
        blocks = p["blocks"]

        def craft(name, step, cursor, cfg_path=None):
            src = self.tmp / name
            src.write_bytes(build_snapshot(sig, step, cursor, blocks))
            out1 = self.tmp / (name + "1")
            out2 = self.tmp / (name + "2")
            q = self.run_tool(["export", "--config", cfg_path or self.cfg_path,
                               "--source", src, "--out", out1, "--again", out2,
                               "--train", self.train], expect=1)
            self.assertFalse(out1.exists())
            self.assertFalse(out2.exists())
            return q

        q = craft("wrong_cursor.argo", 1, 1)
        self.assertIn("does not match step", q.stderr)
        q = craft("wrong_cursor2.argo", 0, 2)
        self.assertIn("does not match step", q.stderr)
        q = craft("too_many_steps.argo", 2, 4)
        self.assertIn("exceeds configured schedule", q.stderr)

        cfg5 = self.tmp / "cfg5.cfg"
        c5 = self.cfg.copy()
        c5["steps"] = 5
        cfg5.write_text(config_text(c5), encoding="ascii")
        base5, _ = self.run_json(["make-old", "--config", cfg5, "--out", self.tmp / "base5.argo",
                                  "--kind", "state", "--train", self.train])
        p5 = parse_snapshot((self.tmp / "base5.argo").read_bytes())
        src5 = self.tmp / "beyond_train.argo"
        src5.write_bytes(build_snapshot(p5["signature_bytes"], 2, 4, p5["blocks"]))
        out1 = self.tmp / "beyond1"
        out2 = self.tmp / "beyond2"
        q = self.run_tool(["export", "--config", cfg5, "--source", src5,
                           "--out", out1, "--again", out2, "--train", self.train], expect=1)
        self.assertIn("exceeds available training targets", q.stderr)
        self.assertFalse(out1.exists())
        self.assertFalse(out2.exists())

    def test_path_conflicts_leave_files_untouched(self):
        old, _ = self.make_old(kind="weights")
        out1 = self.tmp / "a.argo"
        out2 = self.tmp / "b.argo"
        out1.write_bytes(b"keep-a")
        q = self.run_tool(["export", "--config", self.cfg_path, "--source", old,
                           "--out", out1, "--again", out2], expect=1)
        self.assertIn("already exists", q.stderr)
        self.assertEqual(out1.read_bytes(), b"keep-a")
        self.assertFalse(out2.exists())
        out1.unlink()

        out2.write_bytes(b"keep-b")
        q = self.run_tool(["export", "--config", self.cfg_path, "--source", old,
                           "--out", out1, "--again", out2], expect=1)
        self.assertIn("already exists", q.stderr)
        self.assertFalse(out1.exists())
        self.assertEqual(out2.read_bytes(), b"keep-b")
        out2.unlink()

        q = self.run_tool(["export", "--config", self.cfg_path, "--source", old,
                           "--out", out1, "--again", out1], expect=1)
        self.assertIn("different paths", q.stderr)
        self.assertFalse(out1.exists())

        q = self.run_tool(["export", "--config", self.cfg_path, "--source", old,
                           "--out", old, "--again", out2], expect=1)
        self.assertIn("conflicts with --source", q.stderr)
        self.assertEqual(old.read_bytes(), old.read_bytes())

        q = self.run_tool(["export", "--config", self.cfg_path, "--source", old,
                           "--out", out1, "--again", self.tmp / "a.argo" / "nested.argo"], expect=1)
        self.assertIn("contain one another", q.stderr)
        self.assertFalse(out1.exists())

        out1.mkdir()
        q = self.run_tool(["export", "--config", self.cfg_path, "--source", old,
                           "--out", out1, "--again", out2], expect=1)
        self.assertIn("already exists", q.stderr)
        out1.rmdir()
        self.assertFalse(out2.exists())

        # make-old also refuses to replace an existing file.
        existing = self.tmp / "existing.argo"
        existing.write_bytes(b"keep")
        q = self.run_tool(["make-old", "--config", self.cfg_path, "--out", existing,
                           "--kind", "weights"], expect=1)
        self.assertIn("already exists", q.stderr)
        self.assertEqual(existing.read_bytes(), b"keep")

    def test_make_old_reproducible_and_runner_checks(self):
        a, ja = self.make_old("a.argo", kind="weights")
        b, jb = self.make_old("b.argo", kind="weights")
        self.assertEqual(a.read_bytes(), b.read_bytes())
        self.assertEqual(ja["file_sha256"], jb["file_sha256"])
        s1, js1 = self.make_old("s1.argo", kind="state", extra=["--train", self.train, "--step", "1"])
        s2, js2 = self.make_old("s2.argo", kind="state", extra=["--train", self.train, "--step", "1"])
        self.assertEqual(s1.read_bytes(), s2.read_bytes())
        self.assertEqual(js1["identity"], ja["identity"])
        self.assertEqual(js2["identity"], ja["identity"])
        p = parse_snapshot(s1.read_bytes())
        names = [n for n, _ in p["blocks"]]
        self.assertEqual(names[:len(layout(self.cfg))], [n for n, _ in layout(self.cfg)])
        self.assertEqual(names[len(layout(self.cfg))::2], [n + ".pem" for n, _ in layout(self.cfg)])
        self.assertEqual(names[len(layout(self.cfg)) + 1::2], [n + ".residual" for n, _ in layout(self.cfg)])
        for name, data in p["blocks"]:
            expected_sizes = dict((n, e * 2) for n, e in layout(self.cfg))
            if name.endswith(".residual"):
                self.assertEqual(len(data), expected_sizes[name[:-len(".residual")]] // 2)
            else:
                self.assertEqual(len(data), expected_sizes[name[:-len(".pem")]] if name.endswith(".pem") else expected_sizes[name])

        q = self.run_tool(["make-old", "--config", self.cfg_path, "--out", self.tmp / "bad.argo",
                           "--kind", "state"], expect=1)
        self.assertIn("requires at least one --train", q.stderr)
        self.assertFalse((self.tmp / "bad.argo").exists())
        q = self.run_tool(["make-old", "--config", self.cfg_path, "--out", self.tmp / "bad.argo",
                           "--kind", "weights", "--step", "1"], expect=1)
        self.assertIn("requires --step 0", q.stderr)
        q = self.run_tool(["make-old", "--config", self.cfg_path, "--out", self.tmp / "bad.argo",
                           "--kind", "state", "--train", self.train, "--step", "1", "--cursor", "1"], expect=1)
        self.assertIn("--cursor must equal", q.stderr)
        q = self.run_tool(["make-old", "--config", self.cfg_path, "--out", self.tmp / "bad.argo",
                           "--kind", "state", "--train", self.train, "--step", "2"], expect=1)
        self.assertIn("exceeds configured steps", q.stderr)
        q = self.run_tool(["make-old", "--config", self.cfg_path, "--out", self.tmp / "bad.argo",
                           "--kind", "state", "--train", self.train, "--step", "0", "--cursor", "2"], expect=1)
        self.assertIn("--cursor must equal", q.stderr)
        self.assertFalse((self.tmp / "bad.argo").exists())

    def test_usage_and_cli_errors(self):
        cases = [
            ([], "missing command"),
            (["bogus"], "unknown command"),
            (["--help"], None),
            (["export", "--config", self.cfg_path], "missing --source"),
            (["export", "--config", self.cfg_path, "--source", self.tmp / "none",
              "--out", self.tmp / "o1", "--again", self.tmp / "o2"], "cannot open old snapshot"),
            (["make-old", "--config", self.cfg_path, "--out", self.tmp / "o", "--kind", "bogus"],
             "--kind must be state or weights"),
            (["make-old", "--config", self.cfg_path, "--out", self.tmp / "o", "--step", "x"],
             "invalid non-negative integer"),
            (["identity", "--config", self.cfg_path, "--snapshot", self.tmp / "missing"], "cannot open snapshot"),
            (["identity", "--config", self.cfg_path, "--out", self.tmp / "o"], "unknown option"),
            (["export"], "missing --config"),
        ]
        for args, needle in cases:
            p = self.run_tool(args, expect=0 if needle is None else 1)
            if needle is None:
                self.assertEqual(p.returncode, 0)
                self.assertIn("usage:", p.stdout)
            else:
                self.assertIn(needle, p.stderr)
                self.assertTrue(p.stderr.startswith("argo_export: "))


if __name__ == "__main__":
    if not EXE.exists():
        sys.stderr.write("missing %s; build argo_export and pass --exe (see TRAINING.md)\n" % EXE)
        sys.exit(2)
    unittest.main(verbosity=2)
