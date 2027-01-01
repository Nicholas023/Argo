"""M4. All four learners see exactly the same preference pairs. No real inputs."""
import math
from pt_fixture import Experiment, RUNNER, sha, blocks, save

x=Experiment("m4-pairs")
def pair(g,prompt,chosen,other):
    # Prefer the second candidate. IDs are unrelated to row order.
    return [[10*g+i,4+i,g,1-i,prompt+answer,[0]*len(prompt)+[1]*len(answer)]
            for i,answer in enumerate([chosen,other])]
rows=pair(33,[8,4,9],[12,15,23],[21,19])
held=pair(81,[8,5,9],[12,15,23],[21,19])+pair(42,[3,6,9],[12,15,23],[21,19])+pair(101,[7,4,9],[12,15,23],[21,19])
data=x.corpus("train",rows); dev=x.corpus("held",held)
def candidates(tag,records,**kw):
    return x.corpus(tag,[[i,3,g,j,s,m] for i,role,g,j,s,m in records],**kw)
probe=candidates("scores",rows); validation=candidates("probe",held)
def sums(weights):
    out=x.run(RUNNER,"score",x.cfg,probe,"--init",weights,"--serial")
    assert [s["count"] for s in out]==[3,2]
    return [s["sum"] for s in out]
base=sums(x.base)
def dpo(ref,weight=".7"):
    return ["--pref","dpo:"+weight,"--reference",ref]
def pref(s): return ["--pref",s]
def check(v):
    m=v["method"]; a,b=v["plus"],v["minus"]; n,k=v["npos"],v["nneg"]
    def objective(a,b):
        if m=="dpo": t=.7*((b-a)-(v["ref_minus"]-v["ref_plus"]))
        elif m=="simpo": t=.35+1.3*(b/k-a/n)
        elif m=="rm": t=b-a
        else:
            odds=lambda z: math.log(math.exp(z)/(1-math.exp(z)))
            return -a/n+.8*math.log1p(math.exp(odds(b/k)-odds(a/n)))
        return math.log1p(math.exp(t))
    idx=[m,v["group"],v["step"]]; h=1e-5
    x.close("loss",idx,v["loss"],objective(a,b))
    if m=="orpo":
        x.close("supervised",idx,v["supervised"],-a/n)
        x.close("odds",idx,v["preference"],(objective(a,b)+a/n)/.8)
    x.close("grad+",idx,v["dplus"],(objective(a+h,b)-objective(a-h,b))/(2*h),"diff")
    x.close("grad-",idx,v["dminus"],(objective(a,b+h)-objective(a,b-h))/(2*h),"diff")
    assert v["dplus"]<0 and v["dminus"]>0
    if v["event"]=="update":
        assert v["norm"]>0 and v["targets"]==5*v["step"] and (n,k)==(3,2)
        if m=="dpo": assert [v["ref_plus"],v["ref_minus"]]==base
        if m!="rm" and v["step"]==1: assert [a,b]==base
    return a-b if m in ("dpo","rm") else a/n-b/k
def training(m,options,other):
    full,fs,fw=x.train(m,data,options,4,dev=dev)
    first,half,hw=x.train(m+"-2",data,options,2); old=sha(half)
    x.train(m+"-bad",data,other,state=half,fail="signature")
    x.train(m+"-dev",dev,options,state=half,fail="signature")
    assert sha(half)==old
    tail,ts,tw=x.train(m+"-tail",data,options,2,half,dev)
    assert sha(ts)==sha(fs) and sha(tw)==sha(fw) and first[1:-1]+tail[1:-1]==full[1:-1]
    for field in ("step","samples","physical","targets"): assert first[-2][field]==tail[0][field]
    assert full[0]["ref_sha256"]==(sha(x.base) if m=="dpo" else "")
    assert full[0]["reference_pairs"]==(4 if m=="dpo" else 0)
    assert all(s["method"]==m for s in full[1:-2])
    gaps=[check(v) for v in full[1:-2]]; assert gaps[3]>gaps[0],gaps
    agg=full[-2]; assert agg["groups"]==3
    x.close("accuracy",m,agg["accuracy"],sum(z>0 for z in gaps[4:])/3)
    frozen=blocks(x.base); trained=blocks(fw)
    changed=[k for k in frozen if frozen[k]!=trained[k]]
    assert "embedding" in changed and "layer.0.qkv" in changed
    if m=="rm": assert trained["pt.projection"]!=blocks(hw)["pt.projection"]
    else: assert set(trained)==set(frozen)
    x.report["results"][m]=dict(split_equal=True,weights=sha(fw),state=sha(fs),gaps=gaps,held=agg,changed=changed)
    print(m,"training gaps",gaps[:4],"held accuracy",agg["accuracy"])
    return full,fw
dlog,dw=training("dpo",dpo(x.base),dpo(x.base,".5"))
olog,ow=training("orpo",pref("orpo:.8"),pref("orpo:0"))
slog,sw=training("simpo",pref("simpo:1.3:.35"),pref("simpo:1.3:.25"))
rlog,rw=training("rm",pref("rm"),pref("orpo:.2"))
x.close("identity",0,dlog[1]["loss"],math.log(2.))
assert sha(x.base)==x.report["base"]
x.train("wrong-ref",data,dpo(ow),state=x.out/"dpo-2.state",fail="signature")
rd=x.train("change-ref",data,dpo(ow))[0][1]
assert abs(rd["loss"]-math.log(2))>1e-4 and [rd["ref_plus"],rd["ref_minus"]]==sums(ow)
for file in (dw,ow,sw): assert sums(file)!=base
reverse=x.corpus("flip",[[a,9-role,*rest] for a,role,*rest in rows])
rev=x.train("swap",reverse,dpo(x.base))[0][1]
assert rev["plus"]==dlog[1]["minus"] and rev["minus"]==dlog[1]["plus"] and rev["dplus"]==-dlog[1]["dminus"]
zero,zero_state,_=x.train("pure-sft",data,pref("orpo:0"))
assert zero[1]["dminus"]==0 and zero[1]["loss"]==-zero[1]["plus"]/3
assert blocks(x.train("shuffled",x.corpus("perm",rows[::-1]),dpo(x.base),4)[1])==blocks(x.out/"dpo.state")
def rewards(file,*extra,fail=None):
    return x.run(RUNNER,"reward",x.cfg,file,"--rm",rw,*extra,fail=fail)
scored=rewards(validation); assert scored==rewards(validation,"--serial")
assert all(s["model_sha256"]==sha(rw) for s in scored)
heldmap={v["sample_id"]:v["reward"] for v in scored}
for row,s in zip(held,scored): assert s["position"]==len(row[-1])-1
for v in rlog[5:-2]:
    assert heldmap[v["group"]*10]==v["plus"] and heldmap[v["group"]*10+1]==v["minus"]
values=list(heldmap.values())
x.report["results"]["reward_distribution"]=dict(values=values,min=min(values),max=max(values),mean=sum(values)/len(values))
assert len(set(values))>1
tied=x.corpus("identical",pair(3,[1,3],[7,5],[7,5]))
for spec in ("orpo:.8","simpo:1.3:.35","rm"):
    key=spec.split(":")[0]; v=x.train(key+"-tie",tied,pref(spec))[0][1]
    x.close("tie",key,v["preference"],math.log1p(math.exp(.35)) if key=="simpo" else math.log(2))
for i,(bad,reason) in enumerate([(rows[:1],"positive"),(rows+[[90,6,33,2,[8,4,9,4],[0,0,0,1]]],"exactly two"),
        ([rows[0],[331,5,33,0,[8,4,7,21,19],[0,0,0,1,1]]],"prompt mismatch"),
        ([rows[0],[331,5,33,0,[8,4,9,21,19],[0]*5]],"contiguous"),
        ([rows[0],[331,5,33,0,[8,4,9,21,19],[0,0,0,1,0]]],"suffix")]):
    x.train("bad-row"+str(i),x.corpus("bad"+str(i),bad),pref("rm"),fail=reason)
for i,(spec,err) in enumerate([("dpo:0","reference"),("simpo:1","gamma"),("orpo:-1","strength"),
                               ("simpo:0:.3","strength"),("orpo:nan","number"),("rm:1","hyperparameters")]):
    x.train("err"+str(i),data,pref(spec),fail=err)
x.train("beta",data,dpo(x.base,"0"),fail="strength")
x.train("orpo-ref",data,[*pref("orpo:1"),"--reference",x.base],fail="reference")
x.train("stale",data,dpo(rw),fail="signature")
rewards(candidates("wrong-template",held,template="bad"),fail="signature")
x.run(RUNNER,"reward",x.cfg,probe,"--rm",dw,fail="signature")
x.run(RUNNER,"score",x.cfg,probe,"--init",rw,fail="signature")
assert sha(rw)==x.report["results"]["rm"]["weights"] and sha(x.base)==x.report["base"]
x.finish()
