"""PT20: independent rule checks, real updates, state identity and failure isolation."""
import json
import struct
import sys

from pt_fixture import BACKEND, CFG, RUNNER, Experiment, blocks, digest, put, sha


x = Experiment("pt20-rlvr")
py = [sys.executable, "-B", "-X", "utf8"]
x.run(*py, "Argo/guide_data.py", "rlvr", x.out)
data, key = x.out / "quiz.pt", x.out / "quiz.rlvr"
rows = [json.loads(s) for s in (x.out / "quiz.jsonl").read_text(encoding="utf-8").splitlines()]
x.report["inputs"].update(prompts=sha(data), answers=sha(key))


def pack(label, records, mode="fixed", limit=1, eos=2, fail=None):
    src = put(x.out / (label + ".jsonl"), b"".join(json.dumps(r).encode() + b"\n" for r in records))
    pt, answers = x.out / (label + ".pt"), x.out / (label + ".rlvr")
    x.run(*py, "Argo/pack_pt.py", src, pt, "--rlvr", answers, "--termination", mode,
          "--limit", limit, "--eos", eos, "--vocab", 64, "--seq", 12,
          "--tokenizer-id", "demo-tokenizer-v1", "--template-id", "parity-v1", fail=fail)
    if fail:
        assert not pt.exists() and not answers.exists()
    return pt, answers


def events(log, name):
    return [r for r in log if r["event"] == name]


def core(log):
    return [r for r in log if r["event"] not in ("online", "saved", "timing")]


def play(label, method="grpo", rounds=1, state=None, prompts=data, answers=key,
         limit=1, eos=2, group=4, extra=(), fail=None):
    out, weights = x.out / (label + ".state"), x.out / (label + ".weights")
    source = [] if answers is None else ["--rlvr", answers]
    log = x.run(RUNNER, method, CFG, prompts, *x.init(state), *source, "--seed", 2026,
                "--rounds", rounds, "--epochs", 2, "--group", group, "--limit", limit,
                "--eos", eos, "--out", out, "--export", weights, *extra, fail=fail)
    if fail:
        assert not out.exists() and not weights.exists()
        return
    header = log[0]
    assert header["backend"] == BACKEND and header["reward_sha256"] == ""
    assert header["rlvr_sha256"] == digest(answers.read_bytes()[:-32]).hex()
    assert header["data_sha256"] == digest(prompts.read_bytes()[:-32]).hex()
    assert log[-1]["event"] == "saved" and len(events(log, "round")) == rounds
    return log, out, weights


# Same prompt bytes and same first draw, but opposite labels.
opposite = [[sid, q, [[t] for t in range(64) if t != 2 and [t] not in choices]]
            for sid, q, choices in rows]
other_data, other = pack("opposite", opposite)
assert sha(data) == sha(other_data) and sha(key) != sha(other)
for method in ("grpo", "ppo"):
    extra = ("--kl", 0.1, "--reference", x.base) if method == "ppo" else ()
    log, full, weights = play(method, method, 4, extra=extra)
    first, mid, _ = play(method + "-first", method, 2, extra=extra)
    frozen = sha(mid)
    play(method + "-wrong", method, state=mid, answers=other, extra=extra, fail="signature")
    assert frozen == sha(mid)
    last, end, exported = play(method + "-last", method, 2, mid, extra=extra)
    assert core(log) == core(first) + core(last)
    assert sha(full) == sha(end) and sha(weights) == sha(exported)
    assert blocks(weights) != blocks(x.base)
    assert log[0]["termination"] == "fixed"
    assert log[0]["reference_sha256"] == (sha(x.base) if extra else "")
    trace, rounds = events(log, "trajectory"), events(log, "round")
    assert len(trace) == 16 and rounds[-1]["step"] > 0
    assert {s["reward"] for s in trace} == {0, 1}
    for i, summary in enumerate(rounds):
        sid, prompt, _ = rows[i]
        group = trace[4*i:4*i+4]
        assert [s["member"] for s in group] == list(range(4))
        count = 0
        for s in group:
            assert s["sample_id"] == sid and s["prompt"] == prompt and len(s["actions"]) == 1
            a = s["actions"][0]
            correct = a["id"] != 2 and a["id"] % 2 == prompt[-1] % 2
            assert s["reward"] == int(correct)
            count += correct
            if method == "ppo":
                assert s["bootstrap"] == 0
                x.close("terminal_return", i, a["return"], int(correct))
                assert "reference" in a
        assert summary["correct"] == count and summary["attempts"] == 4
        assert summary["mean_reward"] == count / 4
        if method == "grpo":
            mean = count / 4
            for s in group:
                expected = (s["reward"] - mean) / ((mean * (1 - mean)) ** 0.5 + 1e-6)
                x.close("relative", i, s["actions"][0]["advantage"], expected)
        else:
            assert summary["critic_step"] > 0
    x.report["results"][method] = dict(split_equal=True, state=sha(full), weights=sha(weights),
                                      steps=rounds[-1]["step"], correct=[r["correct"] for r in rounds],
                                      model_bytes=log[0]["model_bytes"])
    print(method, x.report["results"][method])
    if method == "grpo":
        baseline = trace[:4]


def ids(s):
    return [a["id"] for a in s["actions"]]


swapped = events(play("swap", answers=other)[0], "trajectory")
for a, b in zip(baseline, swapped):
    assert a["prompt"] == b["prompt"] and a["rng_stream"] == b["rng_stream"] and ids(a) == ids(b)
    assert a["reward"] + b["reward"] == int(ids(a) != [2])
assert any(a["reward"] != b["reward"] for a, b in zip(baseline, swapped))

# Choose a valid, unsampled target: all rewards zero must leave the actor untouched.
miss = next(t for t in range(64) if t != 2 and all(ids(s) != [t] for s in baseline))
_, flat_key = pack("wrong", [[sid, p, [[miss]]] for sid, p, _ in rows])
flat, _, unchanged = play("flat", answers=flat_key)
assert blocks(unchanged) == blocks(x.base)
assert events(flat, "round")[0]["flat_fraction"] == 1
assert all(not r["active"] and r["step"] == 0 for r in events(flat, "epoch"))


# Force an EOS case without altering on-policy sampling: use an observed second
# token as the stop ID, then repeat the same sample with a matching key.
probe = x.run(RUNNER, "generate", CFG, data, "--init", x.base, "--seed", 2026,
              "--eos", 2, "--limit", 2)
draws = events(probe, "trajectory")
sample = next(s for s in draws if len(set(ids(s))) == 2)
first_token, stop = ids(sample)
one_row = [[sample["sample_id"], sample["prompt"], [[first_token]]]]
ept, ekey = pack("terminated", one_row, "eos", 2, stop)
eos_trace = events(play("right-eos", prompts=ept, answers=ekey, limit=2, eos=stop)[0], "trajectory")
assert ids(eos_trace[0]) == [first_token, stop] and eos_trace[0]["reward"] == 1
other_stop = next(t for t in range(64) if t not in (first_token, stop))
tpt, tkey = pack("timeout", one_row, "eos", 2, other_stop)
timeout = events(play("missing-eos", prompts=tpt, answers=tkey, limit=2, eos=other_stop)[0], "trajectory")[0]
assert ids(timeout) == [first_token, stop] and timeout["stop"] == "length" and timeout["reward"] == 0
empt, emkey = pack("empty", [[one_row[0][0], sample["prompt"], [[stop]]]], "eos", 2, first_token)
empty = events(play("empty-eos", prompts=empt, answers=emkey, limit=2, eos=first_token)[0], "trajectory")[0]
assert ids(empty) == [first_token] and empty["reward"] == 0

# Bad input and rejected resumes must not leave training outputs.
play("no-source", answers=None, fail="exactly one")
play("two-sources", extra=("--rm", x.base), fail="exactly one")
play("bad-limit", limit=2, fail="--limit mismatch")
play("bad-bound", extra=("--max-reward", 0.5), fail="--max-reward")
play("wrong-prompts", prompts=ept, fail="count mismatch")
changed, _ = pack("changed", rows[::-1])
play("reordered", prompts=changed, fail="prompt digest mismatch")
bad = bytearray(key.read_bytes()[:-32])
bad[56] ^= 1
play("checksum", answers=put(x.out / "corrupt.rlvr", bad + key.read_bytes()[-32:]), fail="SHA-256")
play("wrong-id", answers=put(x.out / "id.rlvr", bad + digest(bad)), fail="sample id mismatch")
bad = bytearray(key.read_bytes()[:-32])
struct.pack_into("<I", bad, 60, 0)
play("missing", answers=put(x.out / "missing.rlvr", bad + digest(bad)), fail="answer count")
for i, (choices, why) in enumerate([([], "1..256"), ([[]], "empty"), ([[2]], "token"),
                                     ([[64]], "token"), ([[5], [5]], "duplicate"),
                                     ([[3, 4]], "unreachable"), ([[True]], "token")]):
    pack("bad-" + str(i), [[101, [1], choices]], fail=why)
pack("duplicate", rows + rows[:1], fail="duplicate sample id")
pack("no-room", [[101, [1] * 11, [[4]]]], "eos", 2, fail="unreachable")
assert x.report["base"] == sha(x.base) and x.report["inputs"]["answers"] == sha(key)
x.finish()
