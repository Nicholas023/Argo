#!/usr/bin/env python3
"""Two-process synthetic IME tutorial. CPU only; all training and scoring use native executables."""
import argparse, json, re, subprocess, sys
from pathlib import Path
from pt_fixture import ROOT, BIN, EXT, EXPORT, put, save, sha

CFG=Path("Argo/pt-ime.cfg")
RUN=BIN/("argo_pt_cpu"+EXT)
IME=[sys.executable,"-B","-X","utf8","Argo/tests/pt_ime.py"]

def run(*args):
    cmd=list(map(str,args))
    print(subprocess.list2cmdline(cmd),flush=True)
    return subprocess.run(cmd,stdout=subprocess.PIPE,check=True,timeout=120).stdout

def demo():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("start","resume"))
    ap.add_argument("name",help="a fresh short ASCII name, then the same name on resume")
    a=ap.parse_args()
    if not ROOT.samefile(Path.cwd()) or not re.fullmatch("[A-Za-z0-9_-]{1,40}",a.name):
        ap.error("run from the copy root; use only letters, numbers, _ or -")
    out=BIN/("ime-demo-"+a.name); data=out/"data"; base=out/"base.weights"
    mid=out/"two.state"; last=out/"four.state"; weights=out/"final.weights"
    if out.resolve().parent!=BIN.resolve() or out.is_symlink(): ap.error("unsafe output path")
    fresh=a.stage=="start"
    if fresh:
        out.mkdir(exist_ok=False)
        run(*IME,"prepare",data)
        run(EXPORT,"make-old","--config",CFG,"--kind","weights","--out",base)
    elif not mid.is_file() or last.exists() or weights.exists():
        ap.error("expected a completed start and unused resume outputs")
    run(*IME,"verify",data)
    digest=sha(base)
    train=[RUN,"train",CFG,data/"train.pt"]
    if fresh:
        command=[*train,"--init",base,"--updates",2,"--out",mid]
    else:
        saved=json.loads((out/"pause.json").read_bytes())
        if saved!={"runner":sha(RUN),"base":digest,"state":sha(mid),"config":sha(CFG)}:
            raise ValueError("changed tutorial checkpoint, build, base or configuration")
        command=[*train,"--resume",mid,"--base-sha",digest,"--updates",2,"--out",last,
                 "--dev",data/"dev.pt","--export",weights]
    log=[json.loads(line) for line in run(*command).splitlines()]
    if (log[0]["step"],log[-1]["step"],log[-1]["event"])!=((0,2,"saved") if fresh else (2,4,"saved")):
        raise ValueError("unexpected progress")
    save(out/(a.stage+".json"),log)
    if fresh:
        save(out/"pause.json",dict(runner=sha(RUN),base=digest,state=sha(mid),config=sha(CFG)))
        print("PAUSED step=2",mid); return
    if sha(mid)!=saved["state"] or sha(weights)==digest: raise ValueError("unexpected weight or state identity")
    for label,model in (("before",base),("after",weights)):
        paths=[]
        for name in ("score","score_dev","score_right"):
            paths.append(put(out/(label+"-"+name+".jsonl"),run(RUN,"score",CFG,data/(name+".pt"),"--init",model)))
        run(*IME,"evaluate","--manifest",data/"score_manifest.json","--scores",paths[0],
            "--dev-manifest",data/"score_dev_manifest.json","--dev-scores",paths[1],"--right-scores",paths[2],
            "--device","cpu-f64-v1","--version",label,"--out",out/label)
        metrics=json.loads((out/label/"evaluation.json").read_bytes())
        if metrics["calibration"]["holdout_used"] or not metrics["metrics"]["verification"]["passed"]:
            raise ValueError("invalid evaluation")
    print("DONE step=4",weights,out/"after"/"evaluation.json")

if __name__=="__main__": demo()
