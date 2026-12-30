"""Local synthetic GPU tests only. Build the independent reference before running."""
import copy
import io
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
if "--installed" in sys.argv:
    sys.argv.remove("--installed")
else:
    sys.path.insert(0, str(ROOT))

import wishtrain
from wishtrain import PEM16, NativeAdamW


def param(values):
    return torch.nn.Parameter(torch.as_tensor(values, dtype=torch.bfloat16, device="cuda"))


def raw(tensor):
    return bytes(tensor.detach().contiguous().view(-1).view(torch.uint8).cpu().tolist())


def grad(p, t):
    i = torch.arange(p.numel(), device=p.device)
    p.grad = ((((i * 7 + t * 3) % 23) - 11) / 256).reshape_as(p).to(p.dtype)


def step_bytes(p, opt):
    s = opt.state[p]
    keys = ["packed"] if isinstance(opt, PEM16) else ["exp_avg", "exp_avg_sq"]
    return b"".join(raw(x) for x in (p, s["residual"], *(s[k] for k in keys)))


class Contract(unittest.TestCase):
    def test_native_reference(self):
        exe = ROOT / "build" / "torch" / "torch_reference.exe"
        lines = subprocess.check_output([str(exe)], text=True).splitlines()
        self.assertEqual(len(lines), 12)
        for offset, cls in enumerate((PEM16, NativeAdamW)):
            p = param((torch.arange(259) % 31 - 15) / 16)
            opt = cls([p])
            for t, scale in enumerate([0.25, 0.5, 1, 0, 1, 0.25], 1):
                grad(p, t)
                opt.param_groups[0]["lr"] = 0 if t == 3 else torch.tensor(0.001) * t
                opt.step(clip_scale=scale)
                expected = bytes.fromhex(lines[offset * 6 + t - 1])
                self.assertTrue(expected == step_bytes(p, opt), (cls.__name__, t))

    def test_global_clip_and_groups(self):
        for cls in (PEM16, NativeAdamW):
            def run(scale):
                a, b = param([1]), param([1])
                a.grad, b.grad = param([3]).detach(), param([4]).detach()
                opt = cls([dict(params=[a], weight_decay=0), dict(params=[b], lr=0)], lr=0.125)
                opt.step(clip_scale=scale)
                self.assertEqual(opt.last_grad_norm, 5.0)
                self.assertAlmostEqual(opt.last_clip_scale, 0.2)
                self.assertEqual((a.item(), b.item()), (0.875, 1.0))
                self.assertEqual((a.grad.item(), b.grad.item()), (3, 4))
                return step_bytes(a, opt), step_bytes(b, opt)
            self.assertEqual(run(None), run(torch.tensor(0.2, device="cuda")))

    def test_resume(self):
        # Include one tensor skipped until after reload. Its seed must still match.
        for cls in (PEM16, NativeAdamW):
            def make(ps, seed):
                opt = cls([dict(params=[("A", ps[0]), ("B", ps[1])]),
                           dict(params=[("C", ps[2])], weight_decay=0)], lr=0.003, seed=seed)
                return opt, torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.8)
            def advance(ps, opt, scheduler, t):
                opt.zero_grad(set_to_none=True)
                for j, p in enumerate(ps):
                    if (j == 1 and t <= 3) or (j == 2 and t % 2 == 0):
                        continue
                    grad(p, t)
                opt.step()
                scheduler.step()
            ps = [param(torch.linspace(-1, 1, 321)) for _ in range(3)]
            opt, sched = make(ps, (1 << 64) - 1)
            for t in range(1, 4):
                advance(ps, opt, sched, t)
            self.assertNotIn(ps[1], opt.state)
            buf = io.BytesIO()
            torch.save(([p.detach() for p in ps], opt.state_dict(), sched.state_dict()), buf)
            buf.seek(0)
            model, state, plan = torch.load(buf, map_location="cpu", weights_only=True)
            qs = [param(p) for p in model]
            other, sched2 = make(qs, 42)
            sched2.load_state_dict(plan)
            other.load_state_dict(state)
            self.assertEqual(other.seed, opt.seed)
            for t in range(4, 10):
                advance(ps, opt, sched, t)
                advance(qs, other, sched2, t)
                self.assertEqual(opt.param_groups[0]["lr"], other.param_groups[0]["lr"])
                for p, q in zip(ps, qs):
                    self.assertTrue(step_bytes(p, opt) == step_bytes(q, other), t)
                    self.assertEqual(opt.state[p]["step"], other.state[q]["step"])
                    self.assertEqual(opt.state[p]["seed"], other.state[q]["seed"])
            self.assertEqual(other.state[qs[1]]["seed"], 0)
            self.assertEqual(other.state[qs[2]]["step"], 5)

    def test_empty_state_and_late_group(self):
        p, q = param([1]), param([2])
        opt = PEM16([p], seed=2026)
        self.assertEqual(opt.state[p], {})
        data = opt.state_dict()
        self.assertFalse(data["state"])
        opt.load_state_dict(data)
        opt.add_param_group(dict(params=[q], lr=0.01))
        grad(q, 1); opt.step()
        self.assertEqual(opt.state[q]["seed"], 2027)
        self.assertNotIn(p, opt.state)
        grad(p, 1); opt.step()
        self.assertEqual(opt.state[p]["seed"], 2026)
        self.assertEqual(opt.state[q]["step"], 2)

    def test_invalid_checkpoint(self):
        a, b = param([0.1]), param([0.2])
        opt = PEM16([("A", a), ("B", b)])
        grad(a, 1); grad(b, 2); opt.step()
        before = step_bytes(a, opt), step_bytes(b, opt)
        cases = [lambda d: d["state"][1].update(packed=torch.ones(1)),
                 lambda d: d["state"][0].update(seed=123),
                 lambda d: d["state"].pop(1),
                 lambda d: d["param_groups"][0]["param_names"].reverse(),
                 lambda d: d["param_groups"][0]["params"].reverse(),
                 lambda d: d["wishtrain"].update(optimizer="NativeAdamW")]
        for corrupt in cases:
            data = copy.deepcopy(opt.state_dict())
            corrupt(data)
            with self.assertRaises(ValueError):
                opt.load_state_dict(data)
            self.assertEqual(before, (step_bytes(a, opt), step_bytes(b, opt)))

    def test_reject_before_update(self):
        with self.assertRaises(ValueError):
            PEM16([torch.zeros(1)])
        with self.assertRaises(ValueError):
            PEM16([torch.zeros(1, device="cuda")])
        with self.assertRaises(ValueError):
            PEM16([param([[1, 2], [3, 4]]).t().detach()])
        for cls in (PEM16, NativeAdamW):
            a, b = param([1.0]), param([2.0])
            opt = cls([dict(params=[a]), dict(params=[b])])
            opt.step()
            self.assertFalse(opt.state)
            grad(a, 1)
            for v in (float("nan"), float("inf")):
                b.grad = torch.full_like(b, v)
                with self.assertRaises(FloatingPointError):
                    opt.step()
            b.grad = a.detach()
            with self.assertRaises(ValueError):
                opt.step()
            b.grad = torch.full_like(b, 4)
            for scale in (-0.01, 2, float("nan"), 1):
                with self.assertRaises(ValueError):
                    opt.step(clip_scale=scale)
            opt.param_groups[1]["lr"] = float("inf")
            with self.assertRaises(ValueError):
                opt.step()
            self.assertEqual(a.item(), 1)
            self.assertFalse(opt.state)

    def test_stream_and_autograd(self):
        for cls in (PEM16, NativeAdamW):
            p = param([1])
            opt = cls([p], lr=0.125, weight_decay=0)
            sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(i, 1))
            def closure():
                opt.zero_grad(set_to_none=True)
                loss = p.float().square().sum()
                loss.backward()
                return loss
            version = p._version
            self.assertEqual(opt.step(closure).item(), 1.0)
            self.assertEqual(p.item(), 1.0)
            self.assertEqual(p._version, version + 1)
            sched.step()
            pending = p.square().sum()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.default_stream())
            # A launch on the default stream instead would miss the following clone.
            torch.cuda._sleep(50_000_000)
            with torch.cuda.stream(stream):
                opt.step()
                copy_on_stream = p.detach().clone()
                snapshot = opt.stats()
            stream.synchronize()
            self.assertEqual(copy_on_stream.item(), 0.875)
            self.assertEqual(snapshot["count"], 1)
            with self.assertRaisesRegex(RuntimeError, "inplace|modified"):
                pending.backward()
            opt.zero_grad(set_to_none=True)
            self.assertIsNone(p.grad)

    def test_histograms(self):
        for cls in (PEM16, NativeAdamW):
            ps = [param(torch.zeros(n)) for n in (257, 513)]
            opt = cls(ps, seed=99)
            self.assertEqual(opt.stats()["count"], 0)
            with patch("wishtrain._native.snapshot", side_effect=AssertionError):
                for t in (1, 2, 3):
                    for p in ps:
                        grad(p, t)
                    opt.step()
            snap = opt.stats()
            self.assertEqual(snap["count"], 770)
            def hist(xs):
                return torch.bincount(xs.cpu().long(), minlength=256).tolist()
            r = torch.cat([opt.state[p]["residual"] for p in ps]).int()
            self.assertEqual(snap["residual_hist"], hist(r + 128))
            if cls is PEM16:
                q = torch.cat([opt.state[p]["packed"] for p in ps]).int()
                self.assertEqual(snap["direction_hist"], hist((q & 255) ^ 128))
                self.assertEqual(snap["scale_hist"], hist((q >> 8) & 255))
                d = snap["direction_hist"]
                self.assertEqual(snap["direction_saturation_rate"], (d[1]+d[-1])/770)
            else:
                self.assertNotIn("scale_hist", snap)

    def test_storage(self):
        for cls, expected in ((PEM16, 7), (NativeAdamW, 13)):
            n = 2**21
            p = param(torch.ones(n, device="cuda"))
            p.grad = torch.ones_like(p)
            opt = cls([p])
            opt.step()
            tensors = [p, p.grad] + [s for s in opt.state[p].values() if torch.is_tensor(s)]
            self.assertTrue(all(s.device == p.device for s in tensors))
            total = sum(s.untyped_storage().nbytes() for s in tensors)
            self.assertEqual(total, expected * n)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = torch.cuda.memory_allocated()
            opt.step()
            torch.cuda.synchronize()
            temp = torch.cuda.max_memory_allocated() - start
            print(f"{cls.__name__}: {total // n} B/param; extra allocated peak {temp} B", flush=True)
            self.assertLess(temp, n)


if __name__ == "__main__":
    print(wishtrain.__file__, wishtrain.__version__, torch.__version__, torch.cuda.get_device_name())
    unittest.main(verbosity=2)
