"""PT19: compare real prefix sampling to separate teacher-forced logits."""
import math, struct, hashlib
from pt_fixture import Experiment, RUNNER, sha, save, blocks

x=Experiment("m5-generate")
src=[[11,11,81,0,[1],[0]], [12,11,42,0,[1,4,3],[0]*3],
     [13,11,9,0,[2,6,7,10,8,9,6,11,21,33,10],[0]*11], [14,11,5,0,[9,3,7,5],[0]*4]]
rows=x.corpus("prompts",src)
identity=hashlib.sha256()
for key,val in blocks(x.base).items():
    identity.update(struct.pack("<IQ",len(key),len(val))+key.encode()+val)
fingerprint=hashlib.sha256(identity.digest()).hexdigest()
mask=2**64-1
def mix(z):
    z=((z^(z>>30))*0xbf58476d1ce4e5b9)&mask; z=((z^(z>>27))*0x94d049bb133111eb)&mask
    return z^(z>>31)
def run(data=rows,*opts,fail=None):
    return x.run(RUNNER,"generate",x.cfg,data,"--init",x.base,*opts,fail=fail)
def verify(tag,config,eos=2,temp=1,k=0,p=1,greedy=False,seed=2026):
    params=["--limit",4,"--eos",eos,*config]
    log=run(rows,*params); trajectories=log[1:-1]; save(x.out/(tag+".log.json"),log)
    assert log[0]["event"]=="generate" and log[-1]["actions"]==sum(len(v["actions"]) for v in trajectories)
    assert trajectories==run(rows,*params)[1:-1]
    single=x.corpus(tag+"-rev",src[::-1]); assert trajectories==run(single,*params)[1:-1][::-1]
    teacher=[]
    for orig,v in zip(src,trajectories):
        assert v["sample_id"]==orig[0] and v["prompt"]==orig[4] and v["policy"]==fingerprint
        ids=[a["id"] for a in v["actions"]]; start=len(orig[4]); end=start+len(ids)
        assert v["begin"]==start and v["end"]==end<=12 and len(ids)<=4 and eos not in ids[:-1]
        assert v["stop"]==("eos" if ids[-1]==eos else "context" if end==12 else "length")
        teacher.append([orig[0],1,orig[2],0,orig[4]+ids,[0]*start+[1]*len(ids)])
    dump=x.run(RUNNER,"logits",x.cfg,x.corpus(tag+"-actions",teacher),"--init",x.base)
    scores={(i,j):z for i,j,y,*z in dump[1:]}
    for v in trajectories:
        stream=mix(mix(seed)^(v["group"]<<32)); assert stream==v["rng_stream"]
        for t,act in enumerate(v["actions"]):
            z=scores[v["sample_id"],v["begin"]+t]; top=max(z); action=act["id"]
            raw=[math.exp(a-top) for a in z]
            x.close("raw",[tag,t],act["logp"],math.log(raw[action]/math.fsum(raw)))
            order=sorted(range(len(z)),key=lambda i:(-z[i],i))
            if greedy: assert action==order[0] and act["behavior"]==0 and act["support"]==1; continue
            if not k and p==1: order=list(range(len(z)))
            order=order[:k or len(z)]; w=[math.exp((z[i]-top)/temp) for i in order]
            if p<1:
                n=next(i for i in range(1,len(w)+1) if math.fsum(w[:i])>=math.fsum(w)*p)
                order,w=order[:n],w[:n]
            assert len(w)==act["support"]
            counter=(stream+(t+1)*0x9e3779b97f4a7c15)&mask; assert counter==act["counter"]
            u=(mix(counter)>>11)/2**53
            idx=next(i for i in range(len(w)) if math.fsum(w[:i+1])/math.fsum(w)>u)
            assert action==order[idx]
            x.close("behavior",[tag,t],act["behavior"],math.log(w[idx]/math.fsum(w)))
    x.report["results"][tag]=dict(stops=[v["stop"] for v in trajectories],actions=log[-1]["actions"],seconds=log[-1]["seconds"])
    return trajectories
plain=verify("raw",[])
eos=plain[0]["actions"][0]["id"]; early=verify("early",[],eos=eos)
assert early[0]["stop"]=="eos" and len(early[0]["actions"])==1
assert {v["stop"] for v in early+plain}=={"length","context","eos"}
verify("greedy",["--sampling","greedy"],greedy=True)
filtered=verify("nucleus",["--top-k",11,"--top-p",.67,"--temperature",.55,"--seed",13],temp=.55,k=11,p=.67,seed=13)
assert any(a["behavior"]!=a["logp"] for v in filtered for a in v["actions"])
for key,value in [("--limit",0),("--top-k",65),("--temperature",0),("--eos",64),("--top-p",1.1)]:
    run(rows,key,value,fail="sampling")
run(rows,"--sampling","greedy","--top-k",1,fail="greedy")
run(x.corpus("full",[[7,11,1,0,[1]*12,[0]*12]]),fail="capacity")
run(x.corpus("duplicate",[src[0],[98,11,81,0,[3,4],[0,0]]]),fail="duplicate prompt")
assert sha(x.base)==x.report["base"]
print(x.report["results"])
x.finish()
