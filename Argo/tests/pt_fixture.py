"""Deterministic compiler and independent test utilities for synthetic PT fixtures."""
import hashlib, json, math, os, platform, struct, subprocess, sys, tempfile
from pathlib import Path
from pt_export_test import parse_snapshot

if not __debug__:
    raise RuntimeError("tests require assertions")
ROOT = Path(__file__).resolve().parents[2]
def build_dir(key, fallback):
    name = os.environ.get(key, fallback)
    if not name.startswith("build/") or not name[6:].isascii() or not name[6:].replace("-", "").replace("_", "").isalnum():
        raise ValueError("test build output must be a named subdirectory of build/")
    directory = Path(name)
    if directory.resolve().parent != (ROOT / "build").resolve() or directory.is_symlink():
        raise ValueError("invalid build directory")
    return directory
BIN = build_dir("ARGO_PT_HOST_DIR", "build/pt-host" if os.name=="nt" else "build/pt-linux")
DEVICE_BIN = build_dir("ARGO_PT_GPU_DIR", "build/pt-cuda") if "ARGO_PT_GPU_DIR" in os.environ or os.name!="nt" else Path("Argo/build")
EXT = ".exe" if os.name == "nt" else ""
CUDA = sys.argv[1:]==["--cuda"]
BACKEND = "cuda-bf16-v1" if CUDA else "cpu-f64-v1"
RUNNER = (DEVICE_BIN / ("argo_pt"+EXT)) if CUDA else BIN / ("argo_pt_cpu" + EXT)
GRAD_BYTES = 2 if CUDA else 8
EXPORT = BIN / ("argo_export" + EXT)
CFG = Path("Argo/pt-micro.cfg")
def digest(data):
    return hashlib.sha256(data).digest()
def sha(p):
    return digest(p.read_bytes()).hex()
def put(p, data):
    with p.open("xb") as fp:
        fp.write(data)
    return p
def save(p, obj):
    return put(p, (json.dumps(obj, indent=2, allow_nan=False, ensure_ascii=False)+"\n").encode())
def blocks(p):
    return dict(parse_snapshot(p.read_bytes())["blocks"])
def compile_rows(rows, template="suffix-no-eos.v1", vocab=64, seq=12):
    """Rows: [id, task, group, original index, tokens, target weights]."""
    header = struct.pack("<8s4I", b"ARGOPT01", 0x01020304, vocab, seq, len(rows))
    blob = bytearray(header + digest(b"argo.pt.synthetic-id.v1") + digest(template.encode()))
    for sid, task, gid, ci, tokens, weights in rows:
        n = len(tokens)
        if len(weights) != n or not all(math.isfinite(x) for x in weights):
            raise ValueError("unaligned or nonfinite mask")
        blob.extend(struct.pack(f"<5I{n}H{n}f", sid, task, gid, ci, n, *tokens, *weights))
    return blob + digest(blob)

class Experiment:
    def __init__(self, stage, config=CFG):
        if not ROOT.samefile(Path.cwd()) or sys.argv[1:] not in ([],["--cuda"]):
            raise ValueError("run from the repository root with optional --cuda")
        self.out = Path(tempfile.mkdtemp(prefix=stage+"-", dir=BIN)).resolve().relative_to(ROOT)
        print("synthetic experiment:", BACKEND, self.out, flush=True)
        self.cfg, self.base = config, self.out/"base.weights"
        self.report = dict(stage=stage, backend=BACKEND, platform=platform.platform(),
                           python=platform.python_version(), command=sys.argv, seed=2026,
                           runner_sha256=sha(RUNNER), exporter=sha(EXPORT), config=sha(config), inputs={},
                           calls=[], results={}, error={}, tolerances=dict(f64=[1e-10,1e-9],
                                       f32=[3e-5,2e-5], diff=[2e-6,2e-4]))
        self.run(EXPORT,"make-old","--config",config,"--kind","weights","--out",self.base)
        self.report["base"]=sha(self.base)
    def run(self,*args,fail=None):
        cmd = list(map(str,args))
        p = subprocess.run(cmd,capture_output=True,timeout=120)
        msg = p.stderr.decode("utf-8","replace").strip()
        self.report["calls"].append(dict(command=cmd,exit=p.returncode,error=msg,expected_error=fail))
        if fail is not None:
            assert p.returncode in (1,2) and msg and fail in msg, (cmd,p.returncode,msg)
            return []
        assert p.returncode==0, (cmd,p.returncode,msg,p.stdout[-300:])
        return [json.loads(x) for x in p.stdout.splitlines() if x.startswith((b"{",b"["))]
    def corpus(self, name, rows, **kw):
        path = put(self.out/(name+".pt"),compile_rows(rows,**kw))
        save(path.with_suffix(".json"), dict(version=1, rows=rows, options=kw, sha256=sha(path)))
        self.report["inputs"][name]=sha(path)
        return path
    def init(self,state=None):
        return ["--init",self.base] if state is None else ["--resume",state,"--base-sha",sha(self.base)]
    def train(self,name,data,opts,steps=1,state=None,dev=None,fail=None):
        out, weights = self.out/(name+".state"), self.out/(name+".weights")
        cmd = [RUNNER,"train",self.cfg,data,*self.init(state),*opts,"--updates",steps,"--out",out,"--export",weights]
        if dev: cmd += ["--dev",dev]
        log = self.run(*cmd,fail=fail)
        if fail:
            assert not out.exists() and not weights.exists()
        else:
            assert log[0]["backend"]==BACKEND and log[0]["event"]=="start" and log[-1]["event"]=="saved"
            save(self.out/(name+".log.json"),log)
        return log,out,weights
    def split(self,name,data,opts,other,dev=None):
        full,fstate,fw = self.train(name,data,opts,4,dev=dev)
        half,state,_ = self.train(name+"-2",data,opts,2)
        identity = sha(state)
        mismatched = self.corpus(name+"-replaced", [[8,4,1,0,[1,8],[0,1]],[9,5,1,1,[1,2],[0,1]]]) if name=="list" else data
        self.train(name+"-wrong",mismatched,other,state=state,fail="signature")
        assert sha(state)==identity
        tail,tstate,tw = self.train(name+"-resume",data,opts,2,state,dev)
        assert sha(fstate)==sha(tstate) and sha(fw)==sha(tw) and sha(fw)!=sha(self.base)
        assert full[1:-1]==half[1:-1]+tail[1:-1], (name,full,half,tail)
        previous = [x for x in half if x["event"]=="update"][-1]
        for key in ("samples","targets","physical","step"):
            assert previous[key]==tail[0][key]
        changed = [k for k,v in blocks(fw).items() if v!=blocks(self.base)[k]]
        assert "embedding" in changed and len(changed)>2, changed
        self.report["results"][name]=dict(state=sha(fstate),weights=sha(fw),changed=changed,split_equal=True)
        return full,fw
    def close(self,label,index,a,b,kind="f64"):
        atol,rtol=self.report["tolerances"][kind]
        diff=abs(a-b); rel=diff/max(abs(b),1e-300)
        assert math.isfinite(a) and math.isfinite(b) and diff<=atol+rtol*abs(b),(label,index,a,b,diff,kind)
        record=self.report["error"].setdefault(label,dict(kind=kind,count=0,absolute=-1,relative=-1))
        record["count"]+=1
        for field,value in (("absolute",diff),("relative",rel)):
            if value>record[field]:
                record[field]=value; record[field+"_index"]=index
    def finish(self):
        result=save(self.out/"result.json",self.report)
        calls=self.report["calls"]
        print(json.dumps(self.report["error"]))
        print(BACKEND,"OK:",len(calls),"calls,",sum(x["exit"]!=0 for x in calls),"expected rejections;",result)
