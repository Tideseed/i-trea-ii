import json,sys,glob,os,collections
import numpy as np
print("run | gens | phase s: repair/immig/eval/other | site: calls k s lanesteps/s medsteps stall% feas% hor% | launches")
for d in sorted(glob.glob(sys.argv[1])):
    sec=collections.Counter(); site=collections.defaultdict(lambda: dict(n=0,k=0,s=0.0,steps=0,st=collections.Counter(),med=[],zero=0))
    lastgen=0; summ={}
    for l in open(d+"/ea.events.jsonl"):
        e=json.loads(l); k=e.get("kind")
        if k=="gen":
            lastgen=e["gen"]
            for a,b in e["seconds"].items(): sec[a]+=b
        elif k=="rclock":
            for c in e.get("calls",[]):
                s=site[(c["site"], c.get("cutoff") is not None)]
                st=np.array(c["steps"]); s["n"]+=1; s["k"]+=c["k"]; s["s"]+=c["s"]; s["steps"]+=int(st.sum()); s["med"].append(float(np.median(st)))
                for ch in c["status"]: s["st"][ch]+=1
    try: summ=json.load(open(d+"/ea.summary.json"))
    except Exception: pass
    tot=sum(sec.values()); oth=tot-sec["repair"]-sec["immigrants"]-sec["evaluate"]
    name=os.path.basename(d).split("__180s")[0]
    print(f"{name} | gens {lastgen} | rep {sec['repair']:.0f} imm {sec['immigrants']:.0f} eval {sec['evaluate']:.1f} oth {oth:.1f} | ls_launches {summ.get('counters',{}).get('ls_launches','?')} ls_calls {summ.get('counters',{}).get('ls_calls','?')}")
    for (sn,cut),s in sorted(site.items()):
        K=max(s["k"],1)
        print(f"    {sn:9s} cut={int(cut)} calls {s['n']:4d} lanes {s['k']:7d} s {s['s']:6.1f} lanesteps/s {s['steps']/max(s['s'],1e-9):10,.0f} med {np.median(s['med']):6.0f} stall {100*s['st']['2']/K:4.0f}% feas {100*s['st']['1']/K:4.1f}% budget {100*s['st']['3']/K:3.0f}% hor {100*s['st']['4']/K:4.0f}%")
