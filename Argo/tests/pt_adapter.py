"""PT10/11. CLI replay and independent NF4 bit/merge oracle, synthetic only."""
import math, struct
from pt_fixture import GRAD_BYTES, CUDA, Experiment, RUNNER, EXPORT, blocks, sha, put, save, parse_snapshot
from pt_export_test import build_snapshot

x=Experiment("m3-adapter")
x.report["tolerances"]["merged"]=[.012,.001] if CUDA else [.003,.0005]
root=x.out
data=x.corpus("train",[[1,1,1,0,[1,2,9,13,17],[0,0,1,1,1]],
                        [2,2,1,1,[4,5,3,12,19,20],[0,0,0,1,.5,0]],
                        [3,1,2,1,[1,3,6,14],[0,0,1,1]]])
probe=x.corpus("score",[[4,3,1,0,[1,3,12,5,7,22],[0,0,1,1,1,1]],
                       [5,3,1,1,[1,3,7,12],[0,0,1,1]],
                       [6,3,2,0,[3,2,9,13,17],[0,0,1,1,1]]])
def f32(v):
    return struct.unpack("<f",struct.pack("<f",v))[0]
def bf(v):
    word=struct.unpack("<I",struct.pack("<f",v))[0]
    high,low=divmod(word,65536)
    return struct.pack("<H",high+int(low>32768 or (low==32768 and high%2)))
def read(b):
    return [struct.unpack("<f",b"\x00\x00"+b[i:i+2])[0] for i in range(0,len(b),2)]
book=list(map(f32,[-1,-.696192801,-.525073051,-.394917488,-.284441382,-.18477343,-.091050036,0,
                   .07958030,.160930201,.246112302,.337915242,.440709829,.562617004,.722956836,1]))
def mutate(p,name,key,at,chunk):
    d=parse_snapshot(p.read_bytes()); b=dict(d["blocks"])
    b[key]=b[key][:at]+chunk+b[key][at+len(chunk):]
    return put(root/name,build_snapshot(d["signature"],d["step"],d["cursor"],list(b.items())))

original=x.base; packed=root/"packed.nf4"; deq=root/"dequant.weights"
measure=x.run(EXPORT,"pack-nf4",x.cfg,original,packed)[0]
x.run(EXPORT,"dequantize",x.cfg,packed,deq)
q=blocks(packed); d=blocks(deq); base=blocks(original)
assert q["nf4.codebook"]==struct.pack("<16f",*book)
sq=[]; largest=0; groups=0
for k,b in base.items():
    if k.rsplit(".",1)[-1] not in ("qkv","out","gate_up","down"):
        assert b==d[k]==q[k]
        continue
    v=read(b); groups+=1
    codes=[]; scales=[]; decoded=[]
    for j in range(0,len(v),64):
        block=v[j:j+64]; scale=max(map(abs,block)); scales.append(scale)
        for val in block:
            key=min(range(16),key=lambda t:abs(book[t]-(val/scale if scale else 0)))
            codes.append(key); decoded.append(bf(scale*book[key]))
    assert bytes(a+16*b for a,b in zip(codes[::2],codes[1::2]))==q[k+".nf4"]
    assert struct.pack("<%df"%len(scales),*scales)==q[k+".absmax"]
    assert b"".join(decoded)==d[k]
    for old,new in zip(v,read(d[k])):
        largest=max(largest,abs(old-new)); sq.append((old-new)**2)
assert groups==4 and measure["quantized_values"]==len(sq)
rmse=math.sqrt(math.fsum(sq)/len(sq))
for key,val in (("max_abs",largest),("rmse",rmse)):
    x.close("quantization-summary",key,measure[key],val,"f32")
x.report["results"]["quantization"]=dict(sha=sha(packed),expanded=sha(deq),rmse=rmse,max_abs=largest,values=len(sq))
print("Independent NF4 decode, values/abs/rmse:",len(sq),largest,rmse)
def score(*opts,fail=None):
    log=x.run(RUNNER,"score",x.cfg,probe,*opts,fail=fail)
    if fail: return
    assert [r["sample_id"] for r in log]==[4,5,6]
    return [v for r in log for v in r["logp"]]
def exercise(precision,src,expanded):
    name=precision; quant=precision=="nf4"; base_id=sha(src)
    spec=precision+":4:8:qkv,out,gate_up,down"
    opt=["--lora",spec]; load=["--nf4" if quant else "--init",src]
    before=score("--init",expanded)
    assert before==score(*load,*opt)
    def train(suffix,n,state=None,options=opt,fail=None,base=src):
        path=root/(name+suffix+".state"); w=path.with_suffix(".adapter")
        args=load if state is None else ["--resume",state,"--frozen",base,"--base-sha",base_id]
        log=x.run(RUNNER,"train",x.cfg,data,*args,*options,"--updates",n,"--out",path,"--export",w,fail=fail)
        if fail:
            assert not path.exists() and not w.exists(); return
        save(path.with_suffix(".log.json"),log)
        return log,path,w
    full,state,fac=train("-full",4); left,mid,prev=train("-half",2); saved=sha(mid)
    alt=mutate(src,name+"-alt","embedding",0,b"\x00\x00")
    assert sha(alt)!=base_id
    train("-wrong-base",2,mid,fail="digest mismatch",base=alt)
    train("-wrong-rank",2,mid,["--lora",spec.replace(":4:",":2:")],"signature")
    train("-wrong-scale",2,mid,["--lora",spec.replace(":8:",":4:")],"signature")
    train("-wrong-target",2,mid,["--lora",precision+":4:8:qkv"],"signature")
    assert sha(mid)==saved
    right,resumed,rf=train("-tail",2,mid)
    assert sha(state)==sha(resumed) and sha(fac)==sha(rf)
    assert full[1:-1]==left[1:-1]+right[1:-1]
    log=full[0]; updates=full[1:-1]
    assert log["base_sha256"]==base_id and len(updates)==4
    assert all(math.isfinite(u["norm"]) and u["norm"]>0 for u in updates)
    assert updates[0]["loss"]>updates[-1]["loss"],updates
    fw,half,st=blocks(fac),blocks(prev),blocks(state)
    assert len(fw)==8 and len(st)==24 and set(fw)=={f"layer.0.{k}.{p}" for k in ("qkv","out","gate_up","down") for p in "AB"}
    for k,v in fw.items():
        assert v==st[k] and v!=half[k] and any(v) and any(st[k+".pem"]),k
        assert len(v)==len(st[k+".pem"])==2*len(st[k+".residual"])
    assert log["adapter_bytes"]==sum(map(len,fw.values()))==2*log["trainable_count"]
    assert log["pem_residual_bytes"]==3*log["trainable_count"]
    assert log["active_grad_bytes"]==GRAD_BYTES*log["trainable_count"]
    assert log["base_bf16_bytes"]+log["codes_bytes"]+log["nf4_meta_bytes"]==sum(map(len,blocks(src).values()))
    assert log["max_matrix_unpack_bf16_bytes"]==(24576 if quant else 0)
    after=score(*load,*opt,"--adapter",fac)
    assert after!=before and after==score(*load,*opt,"--adapter",rf,"--serial")
    assert after==score("--resume",state,"--train-data",data,"--base-sha",base_id,"--frozen",src,*opt)
    assert score("--init",expanded)==before and sha(src)==base_id
    score(load[0],alt,*opt,"--adapter",fac,fail="signature")
    score(*load,"--lora",spec.replace(":4:",":1:"),"--adapter",fac,fail="signature")
    dest=root/(name+".merged")
    x.run(EXPORT,"merge",x.cfg,src,dest,spec,fac)
    x.run(EXPORT,"merge",x.cfg,src,src,spec,fac,fail="exists")
    x.run(EXPORT,"merge",x.cfg,alt,root/(name+".wrong"),spec,fac,fail="signature")
    assert sha(src)==base_id and not (root/(name+".wrong")).exists()
    merged=blocks(dest)
    for k,b in blocks(expanded).items():
        if k+".A" not in fw:
            assert b==merged[k]; continue
        a=read(fw[k+".A"]); beta=read(fw[k+".B"]); n=len(a)//4
        out=bytearray()
        for i,old in enumerate(read(b)):
            r,j=divmod(i,n)
            out+=bf(old+2*math.fsum(beta[4*r+t]*a[t*n+j] for t in range(4)))
        assert out==merged[k],k
    for i,(v,w) in enumerate(zip(score("--init",dest),after)):
        x.close(name+"-merge",i,v,w,"merged")
    result=dict(state=sha(state),adapter=sha(fac),merged=sha(dest),base=base_id,resources=log,
                split_equal=True,loss=[u["loss"] for u in updates],before=before,after=after)
    # PT09 + PT10/11: only B of the output projection may move. Check both
    # checkpoint boundaries, including state for factors not selected for updates.
    key="layer.0.out.B"
    masked=opt+["--trainable",key]
    all4,final,only=train("-masked",4,options=masked)
    first,two,_=train("-masked-left",2,options=masked)
    saved_two=sha(two)
    train("-omit-mask",2,two,opt,"signature")
    train("-other-mask",2,two,opt+["--trainable","layer.0.out.*"],"signature")
    train("-base-in-mask",1,options=opt+["--trainable","embedding"],fail="unmatched")
    assert sha(two)==saved_two
    last,tail,tail_only=train("-masked-right",2,two,masked)
    assert sha(final)==sha(tail) and sha(only)==sha(tail_only)
    assert all4[1:-1]==first[1:-1]+last[1:-1]
    a,b=blocks(two),blocks(final)
    assert {k for k in b if a[k]!=b[k]}=={key,key+".pem",key+".residual"}
    for k in fw:
        if k!=key:
            assert not any(b[k+".pem"]) and not any(b[k+".residual"]),k
            if k.endswith(".B"): assert not any(b[k]),k
    meta=all4[0]
    assert meta["trainable_count"]==len(fw[key])//2 and meta["unique_count"]==log["trainable_count"]
    assert meta["pem_residual_bytes"]==log["pem_residual_bytes"]
    assert [p["name"] for p in meta["parameters"] if p["trainable"]]==[key]
    checked=score("--resume",final,"--train-data",data,"--base-sha",base_id,"--frozen",src,*masked)
    assert checked!=before and checked==score(*load,*opt,"--adapter",only)
    result["factor_freeze"]=dict(state=sha(final),adapter=sha(only),active=key,resources=meta,split_equal=True)
    x.report["results"][name]=result
    print(name,"loss:",result["loss"],"model_bytes:",log["model_bytes"])
    # Rank-one, one selected projection, including decay on B[out,1].
    one,_,single=train("-rank-one",2,options=["--lora",precision+":1:2:out"])
    assert one[0]["trainable_count"]==128 and set(blocks(single))=={"layer.0.out.A","layer.0.out.B"}
exercise("bf16",original,original); exercise("nf4",packed,deq)
if not CUDA: assert x.report["results"]["nf4"]["resources"]["model_bytes"]<x.report["results"]["bf16"]["resources"]["model_bytes"]
# Device arena includes the largest decoded matrix. Compare stored base bytes separately.
assert sum(map(len,q.values()))<sum(map(len,base.values()))
opt=["--lora","nf4:4:8:qkv"]
for label,key,chunk,err in [("codebook","nf4.codebook",bytes(4),"codebook"),
                            ("nonfinite","layer.0.qkv.absmax",struct.pack("<f",float("inf")),"NF4 scale"),
                            ("negative","layer.0.out.absmax",struct.pack("<f",-1),"NF4 scale"),
                            ("zeros","layer.0.gate_up.absmax",bytes(4),"zero block"),
                            ("nopeak","layer.0.down.nf4",bytes([0x77]*32),"block maximum")]:
    bad=mutate(packed,"bad-"+label,key,0,chunk)
    score("--nf4",bad,*opt,fail=err)
    out=root/(label+".invalid")
    x.run(EXPORT,"dequantize",x.cfg,bad,out,fail=err)
    assert not out.exists()
for label,source,flag,mode,cmd in [("bf16",original,"--init","bf16","pack-nf4"),("nf4",packed,"--nf4","nf4","dequantize")]:
    bad=mutate(source,"bad-bf-"+label,"embedding",63*64*2,struct.pack("<H",0x7fc0))
    score(flag,bad,"--lora",mode+":4:8:qkv",fail="nonfinite BF16 base")
    out=root/(label+".invalid-base")
    x.run(EXPORT,cmd,x.cfg,bad,out,fail="nonfinite BF16 base")
    assert not out.exists()
score("--init",packed,*opt,fail="--nf4")
score("--nf4",original,*opt,fail="signature")
score("--nf4",packed,fail="--nf4")
score("--init",original,"--lora","bf16:0:3:qkv",fail="rank")
score("--init",original,"--lora","bf16:4:nan:out",fail="alpha")
score("--init",original,"--lora","bf16:4:2:qkv,qkv",fail="target")
score("--init",original,"--lora","bf16:4:2:embedding",fail="target")
score("--init",original,"--lora","bf16:4:2:qkv","--trainable","layer.0.out",fail="training options")
assert sha(original)==x.report["base"] and sha(packed)==x.report["results"]["quantization"]["sha"]
x.finish()
