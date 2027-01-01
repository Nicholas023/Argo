#!/usr/bin/env python3
"""Offline identity-vocabulary teacher cache compiler. Reads argo_pt logits JSONL."""
import argparse, hashlib, json, math, os, struct, tempfile
from pathlib import Path

def hexhash(data):
    return hashlib.sha256(data).hexdigest().encode("ascii")

def pack(lines, out):
    h=json.loads(next(lines))
    if h["schema"]!="argo.logits.v1" or h["backend"] not in ("cpu-f64-v1","cuda-bf16-v1"):
        raise ValueError("logit source schema")
    att=[h[k] for k in ("teacher","tokenizer","template","data","mapping")]
    for d in att:
        if not isinstance(d,str) or len(d)!=64 or any(x not in "0123456789abcdef" for x in d) or not int(d,16):
            raise ValueError("bad source digest")
    v,s,n=h["vocab"],h["seq"],h["rows"]
    if any(type(x)!=int for x in (v,s,n)) or not (8<=v<=65536 and v%8==0 and 2<=s<=8192 and 1<=n<=4000000):
        raise ValueError("invalid cache shape")
    if hexhash(("argo.mapping.identity.v1:"+att[1]+":"+str(v)).encode())!=att[-1].encode():
        raise ValueError("incompatible vocabulary mapping")
    head=struct.pack("<8s4I",b"ARGOKD01",0x01020304,v,s,n)+"".join(att).encode("ascii")
    out.write(head); chain=hexhash(head)
    seen=set(); current=None; expected=1; count=0
    for line in lines:
        i,pos,y,*z=json.loads(line)
        if any(type(j)!=int for j in (i,pos,y)) or not (0<=i<2**32 and 1<=pos<s and 0<=y<v):
            raise ValueError("invalid row identity/label")
        if i!=current:
            if i in seen or len(seen)>=n: raise ValueError("duplicate or excess row")
            seen.add(i); current=i; expected=1
        if pos!=expected: raise ValueError("missing or shifted target")
        if len(z)!=v or not all(type(a) in (int,float) and math.isfinite(a) and abs(a)<=1e6 for a in z):
            raise ValueError("invalid teacher logits")
        expected+=1; count+=1
        if count>2**22: raise ValueError("teacher index budget exceeded")
        row=struct.pack(f"<3I{v}f",i,pos,y,*z)
        out.write(row); chain=hexhash(chain+hexhash(row))
    if len(seen)!=n: raise ValueError("incomplete teacher source")
    out.write(chain)
    return dict(schema="ARGOKD01",digest=chain.decode(),teacher=att[0],records=count,bytes=out.tell())

def compile_cache(source,dest):
    source,dest=Path(source),Path(dest)
    if os.path.lexists(dest): raise FileExistsError(dest)
    with source.open(encoding="utf-8") as lines:
        with tempfile.NamedTemporaryFile(dir=dest.parent,delete=False) as temp:
            scratch=Path(temp.name)
        try:
            with scratch.open("wb") as out:
                info=pack(iter(lines),out); out.flush(); os.fsync(out.fileno())
            os.link(scratch,dest)  # publish complete data, no replacement
        finally:
            scratch.unlink()
    return info

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path); p.add_argument("dest",type=Path)
    args=p.parse_args(); print(json.dumps(compile_cache(args.source,args.dest)))
