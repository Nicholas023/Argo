#!/usr/bin/env python3
"""Serial, synthetic acceptance entry. Default: no CUDA. Never downloads or builds."""
import argparse, hashlib, json, os, platform, subprocess, sys, tempfile, time
from pathlib import Path
from pt_fixture import BIN, DEVICE_BIN, EXPORT, EXT, ROOT, sha
SUITES = {"m1":[1,2,3,4], "m2":[5,6], "vectors":[7,8], "freeze":[9],
          "adapter":[10,11], "kd":[12], "pairs":[13,14,15,16], "generate":[19], "online":[17,18], "rlvr":[20]}
HOST = ["layout","supply","snapshot","pt_cpu","pt_vectors","pt_freeze","pt_adapter","pt_kd_math","pt_pairs","pt_preference","pt_softgrad","pt_kd_backbone","pt_policy"]
GPU = ["pt_accum", "pt_stream", "pt_freeze_cuda", "pt_nf4", "pt_nll", "pt_distill"]
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cuda",action="store_true",help="use only native CUDA runners; no CPU fallback")
    ap.add_argument("--case", choices=[f"PT{k:02}" for k in range(1,21)],help="run the indicated joint fixture")
    ap.add_argument("--units",action="store_true",help="only the C++ reference/regression layer (and CPU export)")
    ap.add_argument("--integration",action="store_true",help="only the CLI cases, independent of platform unit tests")
    args=ap.parse_args()
    if args.units and (args.case or args.integration): ap.error("choose unit layer or case")
    if not __debug__ or not ROOT.samefile(Path.cwd()): ap.error("run without -O from the repository root")
    exe=DEVICE_BIN if args.cuda else BIN
    backend="cuda-bf16-v1" if args.cuda else "cpu-f64-v1"
    runner=exe/(("argo_pt" if args.cuda else "argo_pt_cpu")+EXT)
    dest=Path(tempfile.mkdtemp(prefix="suite-",dir=BIN)).resolve().relative_to(ROOT)
    print("suite",dest,backend,flush=True)
    report=dict(schema="argo.pt.suite.v1",backend=backend,platform=platform.platform(),python=platform.python_version(),
                command=sys.argv,runner=sha(runner),exporter=sha(EXPORT),checks=[],passed=[],failed=[],missing=[],scope="units" if args.units else args.case or ("integration" if args.integration else "all"))
    env=dict(os.environ,TEMP=str(dest.resolve()),TMP=str(dest.resolve()),TMPDIR=str(dest.resolve()),PYTHONDONTWRITEBYTECODE="1")
    py=[sys.executable,"-B","-X","utf8"]
    def check(name,cmd,ids=()):
        cmd=list(map(str,cmd)); then=time.monotonic()
        row=dict(name=name,command=cmd,ids=ids,exit=None,ok=False)
        report["checks"].append(row)
        try:
            p=subprocess.run(cmd,capture_output=True,timeout=420,env=env)
            text=p.stdout.decode("utf-8",errors="replace"); err=p.stderr.decode("utf-8",errors="replace")
            row.update(exit=p.returncode,stdout=text,stderr=err)
            if p.returncode: raise RuntimeError((text+err)[-900:])
            if ids:
                loc=Path(text.strip().splitlines()[-1].rsplit("; ",1)[-1])
                if loc.name!="result.json" or loc.resolve().parents[1]!=BIN.resolve(): raise ValueError("missing result")
                record=json.loads(loc.read_text(encoding="utf-8"))
                if record.get("backend")!=backend or (record.get("runner_sha256") or record.get("exe_sha"))!=report["runner"]:
                    raise ValueError("runner or backend mismatch")
                row.update(result=str(loc),result_sha256=sha(loc))
                report["passed"].extend(ids)
            row["ok"]=True
            print(name,"OK",row.get("result",""),flush=True)
        except Exception as exc:
            row["reason"]=str(exc);report["failed"].append(name);print(name,"FAIL",str(exc)[-780:],flush=True)
        row["seconds"]=time.monotonic()-then
        return row["ok"]
    if not args.case and not args.integration:
        for name in (GPU if args.cuda else HOST):
            more=["Argo/tiny.cfg","Argo/compact.cfg"] if name=="pt_stream" else []
            if not check(name,[exe/("check_"+name+EXT),*more]) and args.cuda: break
        if not args.cuda:
            check("export",py+["Argo/tests/pt_export_test.py","--exe",EXPORT])
    if not args.units:
        for name,ids in SUITES.items():
            if args.case and int(args.case[2:]) not in ids: continue
            if report["failed"]: break
            check(name,py+["Argo/tests/pt_"+name+".py"]+(["--cuda"] if args.cuda else []),ids)
        expected={int(args.case[2:])} if args.case else set(range(1,21))
        report["missing"]=sorted(expected-set(report["passed"]))
    report["ok"]=not (report["failed"] or report["missing"]) and bool(report["checks"])
    with (dest/"index.json").open("x",encoding="utf-8") as f: json.dump(report,f,allow_nan=False,ensure_ascii=False,indent=2)
    print("passed",sorted(report["passed"]),"failed",report["failed"],"missing",report["missing"],dest/"index.json")
    return 0 if report["ok"] else 1
if __name__=="__main__": raise SystemExit(main())
