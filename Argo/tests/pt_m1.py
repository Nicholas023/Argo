#!/usr/bin/env python3
"""Synthetic M1 integration. Default: CPU only. No real model/data inputs."""
import hashlib, json, math, os, struct, subprocess, sys, tempfile
from pathlib import Path
import pt_ime as ime
from pt_export_test import parse_snapshot

if not __debug__:
    raise RuntimeError("test requires assertions; do not run python -O")
DEV = Path(__file__).resolve().parents[2]
if not DEV.samefile(Path.cwd()):
    raise RuntimeError("run from the repository root")
if sys.argv[1:] not in ([],["--cuda"]):
    raise ValueError('no external inputs accepted')
from pt_fixture import BIN, RUNNER, BACKEND, CUDA, EXPORT
CFG = Path("Argo/pt-ime.cfg")
T = Path("Argo/tests")
OUT = Path(tempfile.mkdtemp(prefix="m1-", dir=str(BIN))).resolve().relative_to(DEV)
DATA = OUT / "data"
print("synthetic artifacts:", OUT, flush=True)
bad = []
calls = []
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    return json.loads(p.read_text(encoding="utf-8"))
def lines(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
def save(p, obj):
    with p.open("x", encoding="utf-8") as out:
        json.dump(obj, out, ensure_ascii=False, allow_nan=False, indent=2)
def put(p, blob):
    with p.open("xb") as out:
        out.write(blob)
    return p
def run(*args, fail=None):
    cmd = [str(x) for x in args]
    proc = subprocess.run(cmd, capture_output=True, timeout=120)
    msg = proc.stderr.decode("utf-8", "replace").strip()
    calls.append(dict(cmd=cmd, status=proc.returncode, error=msg))
    if fail is not None:
        assert proc.returncode in (1, 2) and msg and fail in msg, (cmd, proc.returncode, msg)
        bad.append(msg)
    else:
        assert proc.returncode == 0, (cmd, proc.returncode, msg, proc.stdout[-512:])
    return proc.stdout
def gen(*args, **kw):
    return run(sys.executable, "-B", "-X", "utf8", T / "pt_ime.py", *args, **kw)
def invoke(*args, **kw):
    return [json.loads(x) for x in run(RUNNER, *args, **kw).splitlines()]
def rows(p):
    # Independent binary reader. Sample mask at token j supervises prediction j-1.
    data = p.read_bytes()
    assert hashlib.sha256(data[:-32]).digest() == data[-32:]
    magic, order, vocab, seq, size = struct.unpack_from("<8s4I", data)
    assert (magic, order, vocab, seq) == (b"ARGOPT01", 0x1020304, 512, 128)
    offset = 88
    result = []
    for _ in range(size):
        sid, task, group, ci, n = struct.unpack_from("<5I", data, offset)
        offset += 20
        ids = struct.unpack_from(f"<{n}H", data, offset)
        w = struct.unpack_from(f"<{n}f", data, offset + 2*n)
        offset += 6*n
        assert 2 <= n <= seq and max(ids) < vocab and w[0] == 0
        result.append((sid, task, group, ci, ids, w))
    assert offset == len(data)-32
    return result
def corpus(name, samples, header=None):
    b = bytearray((DATA/"train.pt").read_bytes()[:88] if header is None else header)
    struct.pack_into("<I", b, 20, len(samples))
    for sid, task, group, ci, tokens, mask in samples:
        n = len(tokens)
        b += struct.pack(f"<5I{n}H{n}f", sid, task, group, ci, n, *tokens, *mask)
    return put(OUT/name, b + hashlib.sha256(b).digest())
def decode(tokens):
    return bytes(x-8 for x in tokens).decode("utf-8")
def unpack(ids):
    assert ids[0] == 1 and ids[-1] == 2
    a, b, c = map(ids.index, (3, 4, 5))
    assert 0 < a < b < c < len(ids)-2 and (a == 1 or ids[1] == 6)
    return decode(ids[a+1:b]), decode(ids[2:a]), decode(ids[b+1:c]), decode(ids[c+1:-1])
def masks(ids, weights):
    assert tuple(weights) == tuple(float(i > ids.index(5)) for i in range(len(ids)))
def behavior():
    known = ["公司", "公式", "共识", "接口", "方案", "反感", None]
    examples = lines(T/"pt_ime_behavior.jsonl")
    assert len(examples) == len(known)
    prefixes = set()
    for r, answer in zip(examples, known):
        assert r["split"] == "selftest"
        if answer is None:
            assert r["teacher"] == {"action":"ABSTAIN"} and not r["left"] and not r["right"]
            continue
        t = r["teacher"]
        assert answer == r["candidates"][0 if t["action"] == "KEEP" else t["preferred"][0]]
        x = (r["left"], r["pinyin"], r["right"], answer)
        ids, weights, meta = ime.build_fim_row(*x, True, 128)
        masks(ids, weights)
        assert unpack(ids) == x
        prefixes.add(tuple(ids[:ids.index(5)+1]))
    assert len(prefixes) == 6
    for left, pinyin, right in [("", "", ""), ("<fim>\x00龘", "", "#"), ("中"*100, "zy", "☃"*5)]:
        ids, weights, meta = ime.build_fim_row(left,pinyin,right,"看",True,26)
        masks(ids, weights)
        assert len(ids) <= 26 and unpack(ids) == (meta["restored_left"], meta["restored_pinyin"], meta["restored_right"], "看")
        assert left.endswith(unpack(ids)[0]) and right.endswith(unpack(ids)[2])
    for target in ("", "字"*90):
        try: ime.build_fim_row("","","",target,True,128)
        except ime.ImeError: pass
        else: raise AssertionError("empty/too long target accepted")
    stats = []
    for i in range(100):
        best = int(i < 2 or 90 <= i < 94)
        g = dict(evaluation_kind="unique", original_top1=0, acceptable_indices=[int(i>=90)], candidates=["a","b"])
        stats.append(dict(group=g, scored=True, best=best, delta=float(best), ranked=[best,1-best]))
    m, _ = ime.compute_metrics(stats, 0.5)
    assert [m[k] for k in ("new_top1_rate", "correction_rate_F_over_W", "miscorrection_rate_H_over_C", "net_gain")] == [.92,.4,2/90,.02]
    assert ime.compute_metrics([], 0)[0]["net_gain"] is None
    return prefixes

def validate_data():
    self_prefix = behavior()
    report = read(DATA/"teacher_import_report.json")
    reasons = {r["reason"] for r in report["quarantined"] + report["dropped"]}
    assert {"CONFLICTING_TEACHER_LABEL", "DUPLICATE_LEAKAGE", "DUPLICATE_SAME_FAMILY", "ANSWER_NOT_IN_CANDIDATES", "NO_RECALL", "DUPLICATE_CANDIDATE"} <= reasons
    records = {r["id"]:r for p in [T/"pt_ime_fixtures.jsonl", T/"pt_ime_fim_fixtures.jsonl"] for r in lines(p)}
    seen = {}
    for split, label in [("train","train"), ("dev","dev"), ("score","holdout"), ("score_dev","dev")]:
        manifest = read(DATA/(split+"_manifest.json"))
        groups = {g["group_id"]:g for g in manifest["groups"]}
        for sid, task, gid, ci, ids, w in rows(DATA/(split+".pt")):
            masks(ids, w)
            prefix = ids[:ids.index(5)+1]
            assert prefix not in self_prefix and seen.setdefault(prefix, label) == label
            r = records[groups[gid]["record_id"]]
            assert r["split"] == label
            if task == 3:
                assert decode(ids[len(prefix):]) == r["candidates"][ci]
                continue
            left, pinyin, right, y = unpack(ids)
            assert r["left"].endswith(left) and r.get("right", "").endswith(right) and r.get("pinyin", "").endswith(pinyin)
            if task == 2: assert y == r["middle"]
            else:
                t = r["teacher"]
                assert y in [r["candidates"][i] for i in t.get("preferred", [r["original_top1"]])]
    return sorted(reasons)

def score(dataset, source, serial=False, output=None):
    raw = run(RUNNER, "score", CFG, dataset, *source, *(["--serial"] if serial else []))
    if output: put(output, raw)
    results = [json.loads(r) for r in raw.splitlines()]
    records = rows(dataset)
    assert len(results) == len(records)
    for result, (sid, _, gid, ci, ids, w) in zip(results, records):
        lp = result["logp"]
        assert result["backend"] == BACKEND
        assert (result["sample_id"], result["group_id"], result["candidate_index"]) == (sid, gid, ci)
        assert result["count"] == len(lp) == sum(w) and all(math.isfinite(x) and x <= 0 for x in lp)
        assert result["sum"] == math.fsum(lp) and result["mean"] == result["sum"]/len(lp)
        assert result["model_sha256"] == sha(source[1])
        assert result["data_sha256"] == dataset.read_bytes()[-32:].hex()
    return [r["logp"] for r in results]
def evaluate(tag, weights):
    paths = [OUT/(tag+name+".jsonl") for name in ("-candidate", "-right", "-dev")]
    source = ["--init", weights]
    old = sha(weights)
    for name, path in zip(("score.pt", "score_right.pt", "score_dev.pt"), paths):
        lp = score(DATA/name, source, output=path)
        if name == "score.pt":
            assert lp == score(DATA/name, source, serial=True)
            candidates = lp
    assert old == sha(weights)
    args = ["evaluate", "--manifest", DATA/"score_manifest.json", "--scores", paths[0], "--right-scores", paths[1],
            "--dev-manifest", DATA/"score_dev_manifest.json", "--dev-scores", paths[2], "--device", BACKEND, "--version", tag]
    gen(*args, "--out", OUT/tag)
    report = read(OUT/tag/"evaluation.json")
    m = report["metrics"]
    assert report["calibration"]["holdout_used"] is False and m["verification"]["passed"]
    assert m["miscorrected"] == len(lines(OUT/tag/"miscorrections.jsonl"))
    assert m["ties"]["groups"] and m["insufficient"]["groups"] and m["candidate_recall"]["missing_ids"]
    other = lines(OUT/tag/"other_incidents.jsonl")
    assert sum(r["evaluation_kind"] == "insufficient" for r in other) == m["insufficient"]["over_intervened"]
    assert all(r["left"] or r["right"] or not r["intervened"] for r in lines(OUT/tag/"interventions.jsonl"))
    if tag == "after":
        swap = args.copy()
        swap[swap.index(paths[2])] = OUT/"before-dev.jsonl"
        gen(*swap, "--out", OUT/"bad-dev", fail="MISMATCH")
    return candidates, {k:v for k,v in m.items() if k != "per_category"}
def make_base():
    shard = put(OUT/"raw.u16", struct.pack("<1025H", *[i%512 for i in range(1025)]))
    old = OUT/"old.state"
    run(EXPORT,"make-old","--config",CFG,"--kind","state","--train",shard,"--step",1,"--cursor",512,"--out",old)
    before = sha(old)
    run(EXPORT,"export","--config",CFG,"--train",shard,"--source",old,"--out",base,"--again",OUT/"second.weights")
    assert before == sha(old) and base.read_bytes() == (OUT/"second.weights").read_bytes()
    snap = parse_snapshot(base.read_bytes())
    assert snap["signature"] == "argo.weights.v1" and snap["step"] == snap["cursor"] == 0
    return sha(base)
def train(path, source, updates, output, *extra, **kw):
    return invoke("train", CFG, path, *source, "--updates", updates, "--out", output, *extra, **kw)
def resume(state):
    return ["--resume", state, "--base-sha", identity]
def updates(log):
    return [u for u in log if u["event"] == "update"]
def normalize(samples):
    return [(i, 3, 0, i, tok, tuple(float(v>0) for v in w)) for i, (_,_,_,_,tok,w) in enumerate(samples) if any(w)]
def weighted_reference(samples, source, name):
    use = [s for s in samples if any(s[-1])]
    lp = score(corpus(name,normalize(use)),source)
    w = [a for s in use for a in s[-1] if a]
    flat = [-x for r in lp for x in r]
    assert len(w) == len(flat)
    return math.fsum(x*y for x,y in zip(flat,w))/math.fsum(w), math.fsum(w), len(w)
def check_loss(event, ref):
    target, mass, count = ref
    assert event["mass"] == mass and event.get("count", event.get("targets")) == count
    err = abs(event["loss"]-target)
    assert err <= 3e-5+2e-5*abs(target), (event,target)
    return err
def train_compare():
    learned = OUT/"final.weights"
    full = OUT/"four.state"
    first = OUT/"two.state"
    last = OUT/"resumed.state"
    data = rows(training)
    assert {s[1] for s in data[:4]} == {1,2}
    reference = weighted_reference(data[:4],init,"first-check.pt")
    a = train(training,init,4,full,"--export",learned,"--dev",validation)
    assert a[0]["base_sha256"] == identity and a[0]["step"] == a[0]["samples"] == 0
    train_err = check_loss(updates(a)[0],reference)
    val_err = check_loss(a[-2],weighted_reference(rows(validation),["--init",learned],"dev-check.pt"))
    b = train(training,init,2,first)
    saved = sha(first)
    restored_lp = score(DATA/"score.pt",resume(first)+["--train-data",training])
    c = train(training,resume(first),2,last)
    assert saved == sha(first) and updates(a) == updates(b)+updates(c) and full.read_bytes() == last.read_bytes()
    for k in ("targets","step","physical","samples"): assert c[0][k] == updates(b)[-1][k]
    for i, u in enumerate(updates(a),1):
        assert (u["step"],u["samples"],u["physical"],u["next_sample_id"]) == (i,4*i,512*i,data[4*i%len(data)][0])
        assert u["targets"] == sum(sum(x>0 for x in s[-1]) for s in data[:i*4])
    after, metrics = evaluate("after",learned)
    assert after == score(DATA/"score.pt",resume(full)+["--train-data",training])
    assert after != before and restored_lp not in (before, after)
    orig = dict(parse_snapshot(base.read_bytes())["blocks"])
    final = dict(parse_snapshot(learned.read_bytes())["blocks"])
    state = parse_snapshot(full.read_bytes())
    state_map = dict(state["blocks"])
    assert state["step"] == 4 and state["cursor"] == 16 and orig.keys() == final.keys()
    assert all(state_map[k] == v for k,v in final.items())
    changed = [k for k in orig if final[k] != orig[k]]
    assert len(changed) >= 3 and next(iter(orig)) in changed and len(state_map)>len(orig)
    save(OUT/"training.json",dict(full=a,first=b,resumed=c))
    return dict(after=metrics,state=sha(full),weights=sha(learned),changed=changed,train_error=train_err,dev_error=val_err)

def edges():
    state = OUT/"two.state"
    original = (sha(state),sha(training),sha(base))
    samples = rows(training)
    t = samples[0][-2]
    def row(sid, n, value):
        return (sid,1,0,sid,t,(0.,)*(len(t)-n)+(value,)*n)
    groups = [[row(0,0,0),row(1,0,0),row(2,1,.25),row(3,3,.5)],
              [row(0,1,.25),row(1,3,.5),row(2,0,0),row(3,0,0)]]
    for i, group in enumerate(groups):
        a = train(corpus(f"mixed{i}.pt",group),init,1,OUT/f"mixed{i}.state","--export",OUT/f"mixed{i}.weights")
        check_loss(updates(a)[0],weighted_reference(group,init,f"mixed{i}-check.pt"))
    assert sha(OUT/"mixed0.weights") == sha(OUT/"mixed1.weights")
    neg = OUT/"must-not-exist"
    train(corpus("zero.pt",[row(0,0,0)]),init,1,neg,fail="zero or invalid update")
    for i,v in enumerate([-1.,math.nan,math.inf]):
        train(corpus(f"bad{i}.pt",[row(0,1,v)]),init,1,neg,fail="nonfinite supervision")
    train(training,init,1,state,fail="already exists")
    train(training,init+resume(state),1,neg,fail="exactly one")
    train(training,resume(state),32,neg,fail="exceed remaining")
    train(training,["--resume",state,"--base-sha","f"*64],1,neg,fail="signature")
    train(training,["--init",state],1,neg,fail="signature")
    train(training,resume(base),1,neg,fail="signature")
    train(put(OUT/"broken.pt", training.read_bytes()[:-1]),init,1,neg,fail="SHA-256")
    for i,offset in enumerate((24,56,0)):
        hdr = bytearray(training.read_bytes()[:88]); hdr[offset] ^= 1
        train(corpus(f"header{i}.pt",samples,hdr),resume(state),1,neg,fail="signature" if offset else "schema")
    train(corpus("changed.pt",samples[::-1]),resume(state),1,neg,fail="signature")
    assert not neg.exists() and (sha(state),sha(training),sha(base)) == original
    def query(sid, prefix, tgt):
        return (sid,3,0,sid,prefix+tgt,(0.,)*len(prefix)+(1.,)*len(tgt))
    a,b,c = query(0,(1,73,81),(2,4)),query(1,(1,73,82),(2,4)),query(2,(1,73,81),(2,4))
    forward = score(corpus("dup.pt",[a,b,c]),init)
    assert forward[0] == forward[2] and forward[1] != forward[0]
    assert score(corpus("perm.pt",[b,c,a]),init) == [forward[1],forward[2],forward[0]]
    for i,(records,msg) in enumerate([([a,a],"duplicate sample"), ([query(0,(1,2),())],"nonempty"),
                                      ([query(0,(1,),(512,))],"vocabulary"),([samples[0]],"task id")]):
        invoke("score",CFG,corpus(f"invalid{i}.pt",records),*init,fail=msg)
    # A different discrete teacher label at exactly one target, fixed prefix, no postprocessor.
    for kind in (1,2):
        example = next(r for r in samples if r[1]==kind)
        for i in (0,1):
            ids = list(example[4]); ids[-2] += i
            alt = (*example[:4],ids,example[5])
            train(corpus(f"label{kind}-{i}.pt",[alt]),init,1,OUT/f"label{kind}-{i}.state","--export",OUT/f"label{kind}-{i}.weights")
        assert sha(OUT/f"label{kind}-0.weights") != sha(OUT/f"label{kind}-1.weights")
    train(training,resume(state),2,OUT/"after-rejections.state")
    assert sha(OUT/"after-rejections.state") == sha(OUT/"four.state")

gen("prepare", DATA)
gen("verify", DATA)
reject_reasons = validate_data()
base = OUT/"base.weights"
training,validation = DATA/"train.pt",DATA/"dev.pt"
identity = make_base()
init = ["--init",base]
before, base_metrics = evaluate("before",base)
result = train_compare()
edges()
assert sha(base) == identity
result.update(schema="argo.pt.m1.cuda.v1" if CUDA else "argo.pt.m1.cpu.v1", base=identity, before=base_metrics, synthetic=True, seed=2026,
              backend=BACKEND, rejections=bad, import_reasons=reject_reasons, resume_equal=True,
              commands=calls, config_sha=sha(CFG), exe_sha=sha(RUNNER), generator_sha=sha(T/"pt_ime.py"))
save(OUT/"result.json",result)
print(json.dumps({k:result[k] for k in ("state", "train_error", "dev_error", "changed", "resume_equal")}))
print(BACKEND,"M1 integration OK:",len(calls),"calls,",len(bad),"expected rejections;",OUT/"result.json")
