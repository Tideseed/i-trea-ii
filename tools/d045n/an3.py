import numpy as np, json, glob, os
for d in sorted(glob.glob("traces/raw/d045-a/*")):
    g=np.load(d+"/ea.genealogy.npz"); ev=[json.loads(l) for l in open(d+"/ea.events.jsonl")]
    inc=min(e["obj"] for e in ev if e["kind"]=="incumbent"); name=os.path.basename(d)[:24]
    if "fastx" in d: continue
    ids=g["id"]; order=np.argsort(ids); 
    def look(p):
        pos=np.searchsorted(ids[order],p); pos=np.clip(pos,0,len(ids)-1); r=order[pos]; ok=(ids[r]==p)&(p>=0); return r,ok
    V=g["V"]; key=g["key"]; f=g["feasible"]; b=g["birth"]
    ch=(b>0)&(g["pa"]>=0)
    ra,oka=look(g["pa"]); rb,okb=look(g["pb"])
    tol=1e-6*max(1,abs(inc))
    # parent is "near-feasible better": infeasible, key<inc, V<th
    def nfb(r,ok,th): return ok&(~f[r])&(key[r]<inc-tol)&(V[r]<th)
    for th in (1e-2,1.0):
        m=ch&(nfb(ra,oka,th)|nfb(rb,okb,th))
        cf=m&f; cb=cf&(key<inc-tol)
        # children of such parents: violation distribution, key below inc
        mi=m&~f
        print(name,f"children (survivors) with a Rank-0-type parent V<{th:g}: n",int(m.sum()),"feasible",int(cf.sum()),"feasible&better",int(cb.sum()),
              "| infeasible ones: key<inc",int((mi&(key<inc-tol)).sum()),"medV",float(f"{np.median(V[mi]):.3g}") if mi.any() else None)
    # bar-beating near-feasible points
    bar={"neos":60.0,"pb-g":-4495.0,"nag_":1247.4,"cdma":-5193892799999983.0*1.01}[name[:4]]
    m=(~f)&(b>0)
    for th in (1e-4,1e-3,1e-2):
        s=m&(V<th)&(key<=bar); print("    near-feasible points at or below the WIN bar",bar,f"V<{th:g}:",int(s.sum()), "distinct keys", len(np.unique(np.round(key[s]))), "min V", float(f"{V[s].min():.3g}") if s.any() else None)
