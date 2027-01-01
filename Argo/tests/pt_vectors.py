"""PT07/08 synthetic replay, independent retrieval and rejection checks."""
import math
from pt_fixture import Experiment, RUNNER, blocks, sha, put, save

x = Experiment("m2-vector")
spec = "16:0.7:1"
opts = ["--embed",spec]
template = "last-token-synthetic.v1"
def row(i,task,group,label,*ids):
    return [i,task,group,label,ids,[0]*len(ids)]
def corpus(name,rows,t=template):
    return x.corpus(name,rows,template=t)

# Group 11 queries are in microbatch zero and their documents in one.
pair = [row(1,7,11,1,1,5,10),row(2,7,11,2,1,7,8,11),
        row(3,8,11,1,2,5,12),row(4,8,11,2,2,8,13)]
hard = [row(5,7,12,1,1,8,5,10),row(6,8,12,1,2,5,12),
        row(7,8,12,1,2,5,12),row(8,9,12,0,2,5,13)]
data = corpus("train",pair+hard)
devrows = [row(21,7,13,1,1,9,5,10),row(22,7,13,2,1,5,8,11),
           row(23,8,13,1,2,9,5,12),row(24,8,13,2,2,9,8,13)]
dev = corpus("dev",devrows)
full,state,fw = x.train("full",data,opts,4,dev=dev)
half,mid,hw = x.train("half",data,opts,2)
identity = sha(mid)
tail,resumed,rw = x.train("tail",data,opts,2,mid,dev)
assert full[1:-1]==half[1:-1]+tail[1:-1] and sha(fw)==sha(rw) and sha(state)==sha(resumed)
updates = [a for a in full if a["event"]=="update"]
assert [u["group"] for u in updates]==[11,12]*2
assert [(u["queries"],u["docs"]) for u in updates]==[(2,2),(1,3)]*2
assert updates[-1]["physical"]==192 and updates[-1]["targets"]==6 and updates[-1]["samples"]==16
assert all(updates[i]["gap"]<updates[i+2]["gap"] for i in (0,1)),updates
assert full[-2]["event"]=="contrast_validation" and full[-2]["group"]==13
base,after,middle=blocks(x.base),blocks(fw),blocks(hw)
changed=[k for k in base if base[k]!=after[k]]
assert "embedding" in changed and "layer.0.qkv" in changed and "layer.0.down" in changed
assert set(after)-set(base)=={"pt.projection"} and len(after["pt.projection"])==16*64*2
assert middle["pt.projection"]!=after["pt.projection"]
assert any(blocks(state)["pt.projection.pem"])
x.report["results"]["contrast"]=dict(state=sha(state),encoder=sha(fw),split_equal=True,
    changed=changed,head_changed_from_half=True,train_gap=[u["gap"] for u in updates],dev=full[-2])

# Held-out query/document sequences. Last token is a synthetic domain cue.
hold = [row(101,10,14,1,1,20,21,10),row(102,10,14,2,1,22,11),
        row(103,10,14,1,1,23,5,10),row(104,10,14,2,1,21,7,8,11),
        row(201,10,14,1,2,20,5,12),row(202,10,14,2,2,22,8,13),
        row(203,10,14,0,2,20,21,24),row(204,10,14,0,2,20,25),row(205,10,14,0,2,26)]
assert not {r[4] for r in pair+hard+devrows}&{r[4] for r in hold}
heldout=corpus("heldout",hold)
def encode(dataset,load,extra=(),schema=spec,fail=None):
    return x.run(RUNNER,"encode",x.cfg,dataset,"--embed",schema,*load,*extra,fail=fail)
reload=["--encoder",fw]
encoded=encode(heldout,reload)
assert encoded==encode(heldout,reload,["--serial"])
from_state=encode(heldout,x.init(state),["--train-data",data])
assert from_state[1:]==encoded[1:] and from_state[0]["model_sha256"]==sha(state)
assert encoded[0]["model_sha256"]==sha(fw) and encoded[0]["pool"]=="last-valid"
assert encoded[0]["dim"]==16 and encoded[0]["l2"]==1 and encoded[0]["dtype"]=="float64"
save(x.out/"vectors.json",encoded)
def dot(a,b): return math.fsum(u*v for u,v in zip(a,b))
vectors={a["sample_id"]:a["values"] for a in encoded[1:]}
assert len(vectors)==len(hold)
for rid,v in vectors.items():
    assert len(v)==16 and all(math.isfinite(a) for a in v)
    x.close("unit_norm",rid,math.sqrt(dot(v,v)),1.)
rankings={}; hits={1:0,3:0,5:0}
for q in hold[:4]:
    scores=[(dot(vectors[q[0]],vectors[d[0]]),d[0],d[3]) for d in hold[4:]]
    scores.sort(key=lambda s:(-s[0],s[1])); rankings[q[0]]=scores
    for k in hits: hits[k]+=int(any(label==q[3] for _,_,label in scores[:k]))
x.report["results"]["holdout"]=dict(queries=4,documents=5,recall={k:v/4 for k,v in hits.items()},rankings=rankings)
print("Recall@K synthetic",x.report["results"]["holdout"]["recall"],"gaps",[u["gap"] for u in updates])
def rank_loss(rows,weights,step):
    # Independent from the runner: recover logits from exported *vectors*.
    enc=encode(corpus("probe"+str(step),[[r[0],10,*r[2:]] for r in rows]),["--encoder",weights])
    a={r["sample_id"]:r["values"] for r in enc[1:]}
    scores=[]; gaps=[]
    for q in [r for r in rows if r[1]==7]:
        sims=[(dot(a[q[0]],a[d[0]]),q[3]==d[3]) for d in rows if d[1]!=7]
        pos=[s for s,p in sims if p]; neg=[s for s,p in sims if not p]
        gap=sum(pos)/len(pos)-sum(neg)/len(neg); gaps.append(gap)
        scores.append(math.log(sum(math.exp(s/.7) for s,_ in sims))-sum(pos)/len(pos)/.7)
    x.close("encoder_to_loss",step,updates[step]["loss"],sum(scores)/len(scores))
    x.close("encoder_to_gap",step,updates[step]["gap"],sum(gaps)/len(gaps))
rank_loss(pair,hw,2)
_,_,first=x.train("one",data,opts,1)
rank_loss(hard,first,1)
_,_,perm=x.train("reverse",corpus("reversed",list(reversed(pair+hard))),opts,4)
assert sha(perm)==sha(fw)
_,_,raw=x.train("dot",data,["--embed","8:1:0"],1)
unnorm=encode(heldout,["--encoder",raw],schema="8:1:0")
assert unnorm[0]["l2"]==0 and len(unnorm[1]["values"])==8
assert abs(dot(unnorm[1]["values"],unnorm[1]["values"])-1)>1e-6
for n,bad in enumerate(("0:1:0","16:-1:1","16:0:0","8:nan:1","16:1:2","4097:1:0","16:1:1x")):
    x.train("spec"+str(n),data,["--embed",bad],fail="embed expects")
for i,(rows,why) in enumerate([([pair[0],pair[2]],"no negative"), (pair[:3],"missing query"),
        (pair+[row(9,9,11,0,2,3)],"exceeds"), (hard[:3]+[row(9,9,12,0,2,5,12)],"conflicting"),
        (pair[:3]+[row(9,9,11,2,2,4)],"bad vector class"),
        ([[1,7,11,1,[1,2],[0,1]]],"does not accept token labels")]):
    x.train("bad"+str(i),corpus("err"+str(i),rows),opts,fail=why)
x.train("spec-change",data,["--embed","16:0.8:1"],state=mid,fail="signature")
x.train("source-change",dev,opts,state=mid,fail="signature")
encode(heldout,reload,schema="16:0.7:0",fail="signature")
encode(corpus("wrong-template",hold,"other.v1"),reload,fail="signature")
encode(heldout,["--encoder",x.base],fail="signature")
damaged=bytearray(fw.read_bytes()); damaged[-2]^=1
encode(heldout,["--encoder",put(x.out/"bad.encoder",damaged)],fail="snapshot")
assert sha(mid)==identity and sha(fw)==sha(rw)
x.finish()
