#!/usr/bin/env python3
"""Full teacher logits: offline synthetic end-to-end with a second, frozen snapshot."""
from pt_fixture import Experiment,RUNNER,BACKEND,sha,blocks,save,put
from pt_pack_teacher import compile_cache
import struct,math,json,hashlib

x=Experiment("m3-kd")
rows=[[501,1,0,0,[1,8,9,7,23],[0,0,0,1,.5]],
      [6,2,0,0,[1,8,4,3,5,2,18,9,11,17,10,56],[0]*9+[.25,0.75,2]],
      [13,1,0,0,[4,17,5],[0,0,0]],
      [42,1,0,0,[7,31,9,47],[0,1,0,1]],
      [37,1,0,0,[1,8,20,37],[0,0,1,1]]]
data=x.corpus("weighted",rows)
dev=x.corpus("validation",[rows[-1]])
active={(sid,i):w for sid,_,_,_,t,weights in rows for i,w in enumerate(weights) if w}
def emit(tag,weights):
    dump=x.run(RUNNER,"logits",x.cfg,data,"--init",weights)
    assert dump[0]["backend"]==BACKEND and dump[0]["teacher"]==sha(weights)
    assert [r[:3] for r in dump[1:]]==[[sid,i,y] for sid,_,_,_,t,w in rows for i,y in enumerate(t) if i]
    return dump
def cache(tag,dump):
    inp=put(x.out/(tag+".jsonl"),b"".join((json.dumps(r,allow_nan=False)+"\n").encode() for r in dump))
    dest=x.out/(tag+".cache")
    meta=compile_cache(inp,dest); assert meta["records"]==len(dump)-1
    assert meta["bytes"]==344+(12+64*4)*meta["records"]+64
    x.report["inputs"][tag]=dict(**meta,file_sha=sha(dest))
    try: compile_cache(inp,dest)
    except FileExistsError: pass
    else: raise AssertionError("cache replaced")
    return dest
def opts(source,path,t="1.75:0.625"):
    return ["--kd",t,"--cache",path,"--teacher-sha",sha(source)]
a=emit("student",x.base); eq=cache("same",a)
same,_,_=x.train("identical",data,opts(x.base,eq,"1.5:1"))
assert abs(same[1]["loss"])<=3e-6 and same[1]["norm"]<3e-6, same
hard,s0,w0=x.train("hard",data,[])
zero,sz,wz=x.train("zero",data,opts(x.base,eq,"1.5:0"))
assert hard[1]==zero[1] and blocks(s0)==blocks(sz) and sha(w0)==sha(wz)
_,_,teacher=x.train("warm-teacher",data,[],3)
assert sha(teacher)!=sha(x.base)
b=emit("teacher",teacher); path=cache("frozen",b); options=opts(teacher,path)
frozen=(sha(teacher),sha(path),sha(x.base))
log,fw=x.split("distill",data,options,opts(teacher,path,"1.75:0.75"),dev)
assert log[0]["teacher_sha256"]==sha(teacher) and log[0]["cache_sha256"]==path.read_bytes()[-64:].decode()
assert log[0]["teacher_chunk_bytes"]==7*64*4
assert log[1]["targets"]==7 and log[1]["norm"]>0
def logsoft(z,t):
    m=max(z); norm=math.log(math.fsum(math.exp((u-m)/t) for u in z))
    return [(u-m)/t-norm for u in z]
def single(teach,temperature,mix):
    terms=[]; mass=0
    for rec,tr in zip(a[1:],teach[1:]):
        sid,j,y,*z=rec
        if sid==37 or (sid,j) not in active: continue
        w=active[sid,j]; mass+=w
        prob=logsoft(struct.unpack("<64f",struct.pack("<64f",*tr[3:])),temperature)
        pred=logsoft(z,temperature)
        kl=math.fsum(math.exp(u)*(u-v) for u,v in zip(prob,pred))
        terms.append(w*((1-mix)*-logsoft(z,1)[y]+mix*temperature**2*kl))
    return math.fsum(terms)/mass,mass
ref,mass=single(b,1.75,.625)
x.close("mixed",1,log[1]["loss"],ref,"f32"); assert mass==log[1]["mass"]
for k,(t,r) in enumerate(((.5,1.),(2.,.25),(100.,.75),(.01,.5))):
    event=x.train(f"temperature{k}",data,opts(teacher,path,f"{t}:{r}"))[0][1]
    x.close("temperature",t,event["loss"],single(b,t,r)[0],"f32")
masked=[b[0]]+[v if (v[0],v[1]) in active else v[:3]+[30.]+[0.]*63 for v in b[1:]]
mp=cache("masked",masked)
ml,ms,mw=x.train("masked-only",data,opts(teacher,mp),4)
assert sha(mw)==sha(fw) and blocks(ms)==blocks(x.out/"distill.state")
assert ml[1:-1]==log[1:-2]
state=x.out/"distill-2.state"; state_sha=sha(state)
x.train("replaced",data,opts(teacher,mp),state=state,fail="signature")
x.train("other-teacher",data,opts(x.base,eq),state=state,fail="signature")
x.train("source",data,opts(x.base,path),fail="source mismatch")
x.train("reverse",x.corpus("reverse",rows[::-1]),options,fail="teacher data")
x.train("no-cache",data,["--kd","1:1"],fail="kd requires")
x.train("wrong-task",data,[*options,"--mix","1:1:1:1"],fail="incompatible kd")
for k,spec in enumerate(("nan:1","0:1","1:2","1:-.5","1:0x","-1:1","1","101:1")):
    x.train(f"bad-t{k}",data,opts(teacher,path,spec),fail="kd")
blob=path.read_bytes()
def change(pos):
    bad=bytearray(blob); bad[pos]^=1; return bad
nan=bytearray(blob); struct.pack_into("<f",nan,356,math.nan)
for k,(bad,err) in enumerate([(blob[:-1],"size"),(blob+b"1","size"),(change(0),"schema"),(change(88),"mapping"),
                              (change(152),"mapping"),(change(280),"mapping"),(change(348),"position"),
                              (change(352),"label"),(nan,"nonfinite"),(change(356),"digest"),(change(-1),"digest")]):
    broken=put(x.out/f"bad{k}.cache",bad)
    x.train(f"bad-cache{k}",data,opts(teacher,broken),state=state,fail=err)
assert state_sha==sha(state) and frozen==(sha(teacher),sha(path),sha(x.base))
_,tail,w=x.train("after-errors",data,options,2,state)
assert sha(fw)==sha(w) and sha(tail)==sha(x.out/"distill.state")
x.report["results"].update(identity_loss=same[1]["loss"],identity_norm=same[1]["norm"],zero_exact=True,masked_exact=True,
    teacher=frozen[0],weighted=ref,mask_mass=mass,losses=[v["loss"] for v in log if v["event"]=="update"])
x.finish()
