"""Native online PPO/GRPO: independent trace replay, RM reload, faults and 2 vs 1+1."""
from pt_fixture import Experiment, RUNNER, CFG, sha, put, save, blocks, digest, BACKEND
import math, struct, statistics, hashlib

x=Experiment("m5-online")
rdata=x.corpus("reward",[[330,4,33,1,[8,4,9,12,15,23],[0,0,0,1,1,1]],
                         [331,5,33,0,[8,4,9,21,19],[0,0,0,1,1]]])
_,_,rm=x.train("rm",rdata,["--pref","rm"],4)
_,_,other=x.train("other-rm",rdata,["--pref","rm"],2)
rm_hash=sha(rm)
src=[[11,11,81,0,[1],[0]], [12,11,42,0,[1,4,3,2,8,3,5,7,4,2,6],[0]*11], [13,11,9,0,[8,4,9],[0]*3]]
data=x.corpus("prompts",src)
changed=x.corpus("different",src[::-1])
def fingerprint(p):
    h=hashlib.sha256()
    for name,t in blocks(p).items():
        h.update(struct.pack("<IQ",len(name),len(t))+name.encode()+t)
    return hashlib.sha256(h.digest()).hexdigest()
def play(method,label,rounds=1,state=None,fail=None,source=data,reward=rm,reference=x.base,extra=(),seed=2026,cfg=CFG):
    out=x.out/(label+".state"); weights=x.out/(label+".weights")
    args=[RUNNER,method,cfg,source,*x.init(state),"--seed",seed,"--rm",reward,"--rounds",rounds,
          "--epochs",2,"--group",2,"--clip",.05,"--limit",4,"--entropy",.01,"--eos",2,
          "--kl",.1,"--reference",reference,"--out",out,"--export",weights,*extra]
    log=x.run(*args,fail=fail)
    if fail:
        assert not out.exists() and not weights.exists(); return
    assert log[0]["event"]=="online" and log[0]["reward_sha256"]==rm_hash and log[0]["backend"]==BACKEND
    assert log[0]["base_sha256"]==log[0]["reference_sha256"]==sha(x.base)
    assert log[-1]["event"]=="saved" and log[-1]["round"]==log[-2]["round"]
    save(x.out/(label+".json"),log)
    return log,out,weights
def events(log,kind): return [v for v in log if v["event"]==kind]
def core(log): return [v for v in log if v["event"] not in ("online","saved","timing")]
def validate_round(name,method,chunk):
    ts=events(chunk,"trajectory"); assert len(ts)==4 and len(set(t["group"] for t in ts))==2
    payload=[]
    for i,t in enumerate(ts):
        assert t["member"]==i%2 and t["group"]==ts[i//2*2]["group"]
        ids=[a["id"] for a in t["actions"]]
        assert t["end"]==t["begin"]+len(ids) and t["begin"]==len(t["prompt"])
        payload.append([100+i,3,t["group"],i%2,t["prompt"]+ids,[0]*t["begin"]+[1]*len(ids)])
    inputs=x.corpus(name+"-rescored",payload)
    independent=x.run(RUNNER,"reward",CFG,inputs,"--rm",rm,"--serial")
    refs=x.run(RUNNER,"score",CFG,inputs,"--init",x.base,"--serial")
    for i,t in enumerate(ts):
        x.close("rm",[name,i],t["reward"],independent[i]["reward"])
        seq=t["actions"]; acc=0.
        for j,a in reversed(list(enumerate(seq))):
            idx=[name,i,j]; assert a["behavior"]==a["logp"]
            x.close("ref",idx,a["reference"],refs[i]["logp"][j],"f32")
            if method=="ppo":
                if t["stop"]=="eos": assert t["bootstrap"]==0
                vnext=seq[j+1]["old_value"] if j+1<len(seq) else t["bootstrap"]
                acc=(t["reward"] if j==len(seq)-1 else 0)+.99*vnext-a["old_value"]+.99*.95*acc
                x.close("return",idx,a["return"],acc+a["old_value"])
            else:
                assert "old_value" not in a and "bootstrap" not in t
                scores=[ts[k]["reward"] for k in [i,i^1]]
                acc=(scores[0]-statistics.mean(scores))/(statistics.pstdev(scores)+1e-6)
            x.close("advantage",idx,a["advantage"],acc)
    for e in events(chunk,"epoch"):
        k=e["index"]; terms=[r for r in events(chunk,"action") if r["epoch"]==k]
        assert len(terms)==sum(len(t["actions"]) for t in ts)
        pg=kl=ent=vf=clips=0
        for z in terms:
            i=z["sequence"]; j=z["t"]; idx=[name,k,i,j]; t=ts[i]; a=t["actions"][j]
            assert z["position"]==12*(i%2)+t["begin"]-1+j
            w=1/(4*len(t["actions"])); adv=a["advantage"]; u=z["logp"]
            r=math.exp(u-a["behavior"]); x.close("ratio",idx,z["ratio"],r)
            if k==0: assert r==1
            def parts(u):
                ratio=math.exp(u-a["behavior"])
                p=-min(ratio*adv,min(1.05,max(.95,ratio))*adv)
                kl=ratio*(math.exp(a["reference"]-u)-1-(a["reference"]-u))
                return p,kl,-ratio*u
            def objective(u):
                p,d,h=parts(u); return w*(p+.1*d-.01*h)
            p,d,h=parts(u); pg+=w*p; kl+=w*d; ent+=w*h
            clamped=-p<adv*r; assert bool(z["clipped"])==clamped; clips+=clamped
            if abs(abs(r-1)-.05)>2e-5:
                fd=(objective(u-1e-5)-objective(u+1e-5))/2e-5
                x.close("action_fd",idx,z["nll_grad"],fd,"diff")
            if method=="ppo":
                diff=z["value"]-a["return"]; vf+=.5*w*diff*diff
                x.close("value_grad",idx,z["value_grad"],.5*w*diff,"f32")
        for field,val in [("loss",pg+.1*kl-.01*ent),("policy_loss",pg),("value_loss",vf),
                          ("kl",kl),("entropy",ent),("clip_fraction",clips/len(terms))]:
            x.close(field,[name,k],e[field],val)
        if name.endswith("-0") and k==0: assert e["kl"]==0
for method in ["ppo","grpo"]:
    log,full,weights=play(method,method+"-full",2)
    first,mid,halfweights=play(method,method+"-first")
    before=sha(mid); state=blocks(full); earlier=blocks(mid)
    for i,(kw,reason) in enumerate([({"seed":11},"signature"),({"source":changed},"signature"),
                    ({"reward":other},"signature"),({"reference":halfweights},"signature"),
                    ({"extra":["--max-reward",1e-16]},"unsafe reward"),
                    ({"extra":["--sampling","greedy"]},"unfiltered"),
                    ({"extra":["--top-p",.9]},"unfiltered"),({"extra":["--trajectory","foreign"]},"unexpected")]):
        play(method,method+"-reject-"+str(i),state=mid,fail=reason,**kw)
        assert sha(mid)==before
    last,end,tw=play(method,method+"-second",1,mid)
    assert sha(end)==sha(full) and sha(tw)==sha(weights) and core(log)==core(first)+core(last)
    rounds=events(log,"round"); assert len(rounds)==2
    assert rounds[0]["before"]==fingerprint(x.base)
    assert rounds[1]["before"]==rounds[0]["after"]==fingerprint(halfweights)
    assert rounds[1]["after"]==fingerprint(weights)
    for field in ("round","step","targets","samples","generated","critic_step"):
        assert last[0][field]==rounds[0][field]
    assert all(v["before"]!=v["after"] for v in rounds)
    assert max(e["clip_fraction"] for e in events(log,"epoch"))>0
    assert max(e["kl"] for e in events(log,"epoch"))>0
    assert all(e["norm"]>0 for e in events(log,"epoch"))
    if method=="ppo":
        assert all(e["critic_norm"]>0 for e in events(log,"epoch"))
        assert all(r["critic_before"]!=r["critic_after"] for r in rounds)
        for k in ["critic.pt.projection","critic.layer.0.qkv","critic.pt.projection.pem"]: assert earlier[k]!=state[k]
    else: assert not any(k.startswith("critic.") for k in state)
    offset=0
    for k,r in enumerate(rounds):
        stop=log.index(r); chunk=log[offset:stop]; offset=stop+1
        assert all(t["policy"]==r["before"] and t["round"]==k for t in events(chunk,"trajectory"))
        validate_round(method+"-"+str(k),method,chunk)
    x.report["results"][method]=dict(state=sha(full),export=sha(weights),split_equal=True,rounds=rounds,
        model_bytes=log[0]["model_bytes"],timing=events(log,"timing"),epochs=events(log,"epoch"))
    print(method, "pool",log[0]["model_bytes"],"generated",rounds[-1]["generated"],"steps",rounds[-1]["step"],
          "clipping",[v["clip_fraction"] for v in events(log,"epoch")])
small=put(x.out/"small.cfg",CFG.read_bytes()+b"\nbudget=8192\n")
play("ppo","small",cfg=small,fail="budget")
play("grpo","critic",extra=["--gae",.9],fail="unexpected")
assert sha(rm)==rm_hash and sha(x.base)==x.report["base"]
x.finish()
