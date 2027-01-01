"""PT09 synthetic host: frozen bytes, shared aliases, resume and diagnostic failures."""
from pt_fixture import GRAD_BYTES, CUDA, Experiment, RUNNER, blocks, sha

x = Experiment("m3-freeze")
data = x.corpus("train", [[1,1,1,0,[3,7,18,11],[0,0,1,1]],
                           [2,2,1,1,[2,4,17,5,11,8],[0,0,0,0,1,.5]]])
opt = ["--trainable","embedding,lm_head,layer.0.qkv,layer.0.down,!norm"]
full,fw = x.split("freeze",data,opt,["--trainable","layer.0.*"],data)
state = x.out/"freeze.state"
before,after,s = blocks(x.base),blocks(fw),blocks(state)
start = full[0]
active = {"layer.0.qkv","layer.0.down","embedding"}
count = sum(len(b)//2 for b in before.values())
size = sum(len(before[n])//2 for n in active)
assert start["trainable_count"]==size and start["unique_count"]==count
assert [start[k] for k in ("weight_bytes","pem_residual_bytes","gradient_bytes")]==[2*count,3*count,GRAD_BYTES*count]
assert len(start["parameters"])==len(before)
assert {p["name"] for p in start["parameters"] if p["trainable"]}==active
for n,v in before.items():
    assert (v!=after[n])==(n in active) and s[n]==after[n]
    for suffix in (".pem",".residual"):
        assert any(s[n+suffix])==(n in active),(n,suffix)
_,alt,aw = x.train("alias",data,["--trainable","layer.0.down,token_embedding,layer.0.qkv"],4)
assert sha(alt)==sha(state) and sha(aw)==sha(fw)
logs,_,lw=x.train("layer",data,["--trainable","layer.0.*"],2)
assert all((v!=blocks(lw)[k])==k.startswith("layer.0.") for k,v in before.items())
assert sum(p["trainable"] for p in logs[0]["parameters"])==8
for i,(rule,why) in enumerate([("!embedding","no trainable"),("layer.9.*","unmatched"),
    ("lm_head,!embedding","conflicting"),("layer.0.*,!layer.0.out","conflicting"),
    ("embedding,,norm","empty trainable"),("embedding,","invalid trainable"),
    ("norm,bogus","unmatched"),("!","empty trainable")]):
    x.train("invalid"+str(i),data,["--trainable",rule],fail=why)
x.train("missing-mask",data,[],state=state,fail="signature")
scores=x.corpus("score",[[1,3,7,0,[3,7,11],[0,0,1]]])
def score(args):
    return x.run(RUNNER,"score",x.cfg,scores,*args)[0]["sum"]
assert score(["--init",fw])==score([*x.init(state),*opt,"--train-data",data])
x.report["results"]["freeze"].update(first=start,frozen=sorted(set(before)-active))
print("unique",count,"active",size,"unchanged",count-size)
x.finish()
