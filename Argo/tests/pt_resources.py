#!/usr/bin/env python3
"""One-card synthetic cold-process measurements. Explicit --cuda only. No extra Python packages."""
import ctypes as ct, os, sys, threading, time
from pt_fixture import CUDA, Experiment, CFG, EXPORT, RUNNER, put, save, sha

class Memory(ct.Structure):
    _fields_=[(k,ct.c_ulonglong) for k in ("total","free","used")]

def checked(code):
    if code: raise RuntimeError("NVML error %d"%code)

class Card:
    def __init__(self):
        self.lib=ct.WinDLL("nvml.dll",winmode=0x800) if os.name=="nt" else ct.CDLL("libnvidia-ml.so.1")
        self.device=ct.c_void_p()
        checked(self.lib.nvmlInit_v2())
        count=ct.c_uint()
        checked(self.lib.nvmlDeviceGetCount_v2(ct.byref(count)))
        if count.value!=1: raise RuntimeError("single physical GPU required for unambiguous accounting")
        checked(self.lib.nvmlDeviceGetHandleByIndex_v2(0,ct.byref(self.device)))
        device=ct.create_string_buffer(128); driver=ct.create_string_buffer(80)
        checked(self.lib.nvmlDeviceGetName(self.device,device,len(device)))
        checked(self.lib.nvmlSystemGetDriverVersion(driver,len(driver)))
        self.info=dict(name=device.value.decode(),driver=driver.value.decode(),total_bytes=self.memory().total)
    def memory(self):
        m=Memory()
        checked(self.lib.nvmlDeviceGetMemoryInfo(self.device,ct.byref(m)))
        return m
    def measure(self,fn):
        start=self.memory().used; points=[]; errors=[]; stop=threading.Event()
        def sample():
            try:
                while not stop.is_set():
                    points.append((time.perf_counter(),self.memory().used))
                    stop.wait(.005)
            except Exception as error: errors.append(error)
        t=threading.Thread(target=sample); t.start()
        try:
            begin=time.perf_counter(); events=fn(); end=time.perf_counter()
        finally:
            stop.set(); t.join()
        if errors: raise errors[0]
        points=[(t,b) for t,b in points if begin<=t<=end]
        if len(points)<2: raise RuntimeError("insufficient NVML samples")
        stamps=[begin]+[a for a,b in points]+[end]
        return events,dict(wall_s=end-begin,card_before_bytes=start,card_sampled_max_bytes=max(b for a,b in points),
                           samples_nvml=len(points),max_gap_s=max(b-a for a,b in zip(stamps,stamps[1:])))

def run(card):
    x=Experiment("pt-resources")
    x.report.update(card=card.info,boundary="cold process start to exit incl. init and checkpoint; whole GPU sampled, not exclusive",
                    sampling_interval_s=.005,config_path=CFG.as_posix())
    rows=[[i+1,1,i+1,0,list(range(1,n+1)),[0,0]+[1]*(n-2)] for i,n in enumerate((3,6,9,12))]
    data=x.corpus("answers",rows)
    prompts=x.corpus("prompts",[[11,11,81,0,[1],[0]],[12,11,42,0,[1,4,3,2,8,3,5,7,4,2,6],[0]*11],[13,11,9,0,[8,4,9],[0]*3]])
    rdata=x.corpus("reward",[[330,4,33,1,[8,4,9,12,15,23],[0,0,0,1,1,1]],[331,5,33,0,[8,4,9,21,19],[0,0,0,1,1]]])
    _,_,rm=x.train("rm",rdata,["--pref","rm"],4)
    packed=x.out/"nf4.weights"; x.run(EXPORT,"pack-nf4",CFG,x.base,packed)
    for mode in ("sft","bf16","nf4","ppo","grpo"):
        online=mode in ("ppo","grpo")
        cmd=[RUNNER,mode if online else "train",CFG,prompts if online else data,"--out",x.out/(mode+".state")]
        cmd+= ["--nf4",packed] if mode=="nf4" else x.init()
        if online:
            cmd+=["--seed",2026,"--rm",rm,"--rounds",2,"--epochs",2,"--group",2,"--clip",.05,
                  "--limit",4,"--entropy",.01,"--eos",2,"--kl",.1,"--reference",x.base]
        else:
            cmd+=["--updates",8]
            if mode!="sft": cmd+=["--lora",mode+":4:8:qkv,out,gate_up,down"]
        events,r=card.measure(lambda:x.run(*cmd))
        save(x.out/(mode+".log.json"),events)
        assert events[-1]["event"]=="saved"
        last=[v for v in events if v["event"]==("round" if online else "update")][-1]
        for k in ("samples","targets","physical"):
            r[k]=last[k]; r[k+"_per_s"]=last[k]/r["wall_s"]
        r["pool_bytes"]=events[0]["model_bytes"]
        assert 0<r["pool_bytes"]<card.info["total_bytes"] and r["targets"]>0
        if online:
            timing=r["rounds"]=[v for v in events if v["event"]=="timing"]
            assert len(timing)==2 and sum(t["actions"] for t in timing)==last["generated"]
            r["padding_fraction"]=sum(t["padding_fraction"] for t in timing)/len(timing)
            r["generation_per_sampling_s"]=last["generated"]/sum(t["sampling_s"] for t in timing)
        else:
            assert [r[k] for k in ("samples","targets","physical")]==[32,176,384]
            r["padding_fraction"]=1-sum(len(row[4]) for row in rows)/48
        x.report["results"][mode]=r
    # Reject *before* creating any decoder. The lower bound alone exceeds the entire board.
    for gib in (4,12):
        text=CFG.read_text().replace("layers=1","layers=64").replace("width=64","width=768").replace("heads=1\nkv_heads","heads=12\nkv_heads").replace("ffn=32","ffn=3072")
        cfg=put(x.out/(str(gib)+"GiB.cfg"),(text+"\nbudget="+str(gib<<30)+"\n").encode())
        state=x.out/(str(gib)+"GiB.state")
        x.run(RUNNER,"ppo",cfg,prompts,*x.init(),"--rm",rm,"--rounds",1,"--out",state,"--reference",x.base,"--kl",.1,
              fail="online role weights exceed budget before allocation")
        assert not state.exists()
    x.finish()

if __name__=="__main__":
    if not CUDA: sys.exit("requires explicit --cuda (local synthetic profiling only)")
    card=Card()
    try: run(card)
    finally: checked(card.lib.nvmlShutdown())
