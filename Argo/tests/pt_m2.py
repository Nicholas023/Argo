#!/usr/bin/env python3
"""Synthetic PT05/PT06: compare with separately scored tokens and independent objectives."""
import math
from pt_fixture import RUNNER, Experiment, sha, blocks

e=Experiment("m2-rank")
def select(log,event):
    return [x for x in log if x["event"]==event]
def scores(name,rows):
    data=e.corpus(name,[(sid,3,g,i,ids,[int(bool(w)) for w in mask]) for sid,t,g,i,ids,mask in rows])
    return {x["sample_id"]:x for x in e.run(RUNNER,"score",e.cfg,data,*e.init(),"--serial")}

# Unequal target counts and weights; stream lengths 3 and 2, independent wraparound.
mixrows=[(10,1,1,0,[1,7,8],[0,0,.5]),(11,1,2,0,[1,10,11,12],[0,0,1,2]),
         (12,1,3,0,[1,14,15,16,17],[0,0,0,.25,.25]),
         (21,2,4,0,[1,3,9,4,10,5,17],[0]*6+[1]),
         (22,2,5,0,[1,3,8,4,11,5,18,19],[0]*6+[.5,2])]
mix=e.corpus("mix",mixrows)
raw=scores("mix-serial",mixrows)
opt=["--mix","1:1:2:0.5"]
mlog,mw=e.split("mix",mix,opt,["--mix","1:1:1:0.5"],mix)
trace=select(mlog,"sample")
assert [x["task"] for x in trace]==[2,1]*4
assert [x["ids"] for x in trace]==[[21,22],[10,11],[21,22],[12,10],[21,22],[11,12],[21,22],[10,11]]
assert [x["count"] for x in select(mlog,"task_validation")]==[5,3]
def ref(rows,scale):
    pairs=[(-lp,w*scale[t]) for sid,t,*_,mask in rows for lp,w in zip(raw[sid]["logp"],[w for w in mask if w])]
    mass=math.fsum(w for l,w in pairs)
    return mass, math.fsum(l*w for l,w in pairs)/mass
first=[row for row in mixrows if row[0]!=12]
mass,loss=ref(first,{1:2,2:.5})
u=select(mlog,"update")[0]
assert mass==u["mass"] and u["targets"]==6
e.close("mix-step",0,u["loss"],loss,"f32")
for rec in select(mlog,"task_train")[:2]:
    t=rec["task"]; mass,loss=ref([x for x in first if x[1]==t],{t:1})
    assert mass==rec["mass"]
    e.close("mix-task",t,rec["loss"],loss)
zlog,_,zw=e.train("zero",mix,["--mix","1:1:1:0"])
masked=[(i,t,g,ci,ids,mask) if t==1 else (i,t,g,ci,ids[:-1]+[42],mask) for i,t,g,ci,ids,mask in mixrows]
_,_,z2=e.train("zero-alt",e.corpus("zero-alt",masked),["--mix","1:1:1:0"])
assert sha(zw)==sha(z2) and select(zlog,"update")[0]["targets"]==3
rlog,_,_=e.train("skip",mix,["--mix","0:1:1:1"])
assert all(x["task"]==2 for x in select(rlog,"sample"))
rlog,_,_=e.train("ratio",mix,["--mix","3:1:1:1"],4)
assert sum(x["task"]==1 for x in select(rlog,"sample"))==6
for i,v in enumerate(["1:1:0:0","0:0:1:1","1:1:1:-2","a:b","0:1:1:nan","1:1:1:1x"]):
    e.train(f"badmix{i}",mix,["--mix",v],fail="mix")
e.train("missing",e.corpus("missing",mixrows[:3]),opt,fail="missing sampled task")

def row(i,role,ans,g=1,prefix=(1,7,11)):
    return (10*g+i,role,g,i,list(prefix)+ans,[0]*len(prefix)+[1]*len(ans))
a=row(0,4,[17,19]); b=row(1,5,[24]); c=row(2,4,[17,20]); masked=row(3,6,[31,32,33])
pair=[a,b]; many=[a,b,c,masked]
other=[row(0,5,[8],2,(1,16)),row(1,4,[9,10],2,(1,16))]
raw=scores("rank-serial",many+other)
def objective(s,roles):
    kept=[i for i,t in enumerate(roles) if t!=6]; positives=[i for i,t in enumerate(roles) if t==4]
    return math.fsum(math.log(math.fsum(math.exp(s[j]-s[i]) for j in kept)) for i in positives)/len(positives)
def check(log,name):
    for idx,x in enumerate(v for v in log if "candidates" in v):
        s=[v["score"] for v in x["candidates"]]; roles=[v["role"] for v in x["candidates"]]
        e.close("group-loss",[name,idx],x["loss"],objective(s,roles))
        for j,v in enumerate(x["candidates"]):
            if idx==0:
                assert v["score"]==raw[10*x["group"]+v["index"]]["mean"]
            def at(delta):
                z=s.copy(); z[j]+=delta
                return objective(z,roles)
            e.close("score-derivative",[name,idx,j],v["gradient"],(at(1e-5)-at(-1e-5))/2e-5,"diff")
            if roles[j]==6: assert v["gradient"]==0
def gap(r):
    s=r["candidates"]
    return sum(x["score"] for x in s if x["role"]==4)/sum(x["role"]==4 for x in s)-next(x["score"] for x in s if x["role"]==5)
pairs=e.corpus("pairs",pair); lists=e.corpus("lists",many+other)
for mode,data,wrong in [("pair",pairs,["--rank","list"]),("list",lists,[])]:
    if not wrong: wrong=["--rank","pair"]
    opts=["--rank",mode]
    log,fw=e.split(mode,data,opts,wrong,data)
    check(log,mode)
    start=gap(select(log,"update")[0]); end=gap(select(log,"rank_validation")[0])
    assert end>start,(mode,start,end)
    e.report["results"][mode].update(gap_before=start,gap_after=end)
    print(mode,"margin:",start,"->",end)
    rev=e.corpus(mode+"rev",list(reversed(pair if mode=="pair" else many+other)))
    _,_,rw=e.train(mode+"rev",rev,opts,4)
    assert sha(rw)==sha(fw)

def once(name,rows,mode="list",fail=None):
    return e.train(name,e.corpus(name,rows),["--rank",mode],fail=fail)
plain,_,w=once("plain",pair)
padded,_,wp=once("padded",[a,b,masked])
assert sha(w)==sha(wp)
assert select(plain,"update")[0]["loss"]==select(padded,"update")[0]["loss"]
reversed_log,_,wr=once("swapped",[row(0,5,[17,19]),row(1,4,[24])],"pair")
du=select(plain,"update")[0]["candidates"]
dv=select(reversed_log,"update")[0]["candidates"]
assert all(x["gradient"]*y["gradient"]<0 for x,y in zip(du,dv)) and sha(w)!=sha(wr)
equal,_,_=once("ties",[a,row(1,5,[17,19])],"pair")
ex=select(equal,"update")[0]
e.close("equal-pair",0,ex["loss"],math.log(2))
assert [x["gradient"] for x in ex["candidates"]]==[-.5,.5]
combined,_,wc=once("another-group",pair+other)
assert sha(w)==sha(wc)
for index,(rows,mode,reason) in enumerate([
    ([a,c],"list","positive and negative"),([b,masked],"list","positive and negative"),
    (many,"pair","positive and negative"),([a,row(0,5,[7])],"list","duplicate"),
    ([a,row(1,5,[7],prefix=(1,3))],"pair","prompt mismatch"),
    (many+[row(4,5,[10])],"list","exceeds"),
    ([a,(12,5,1,1,[1,7,11,9,10],[0,0,0,1,0])],"pair","suffix")]):
    once(f"bad-rank-{index}",rows,mode,reason)
e.finish()
