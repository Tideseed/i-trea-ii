import numpy as np, json, glob, os, collections, pandas as pd
chk=pd.read_parquet("datasets/d045_a_checked.parquet")
for d in sorted(glob.glob("traces/raw/d045-a/fastx*"))+sorted(glob.glob("traces/raw/d044-b/fastx*A5@d044__*")):
    g=np.load(d+"/ea.genealogy.npz"); ev=[json.loads(l) for l in open(d+"/ea.events.jsonl")]
    best=[e for e in ev if e["kind"]=="best"]
    row={int(i):k for k,i in enumerate(g["id"])}
    def anc0(i, seen):
        st=[i]
        out=set()
        while st:
            j=st.pop()
            if j in seen or j<0: continue
            seen.add(j); r=row.get(j)
            if r is None: out.add(("lost",j)); continue
            if g["birth"][r]==0: out.add(("g0",j)); continue
            ps=[int(g["pa"][r]),int(g["pb"][r]),int(g["lpd_src"][r])]
            if all(p<0 for p in ps): out.add(("imm" if g["origin"][r]&8 else "other",j))
            st.extend(ps)
        return out
    fin=best[-1]["id"]
    # last material best
    prev=None; lm=None
    for e in best:
        if prev is not None and prev-e["key"]>1: lm=e
        prev=e["key"]
    a=anc0(lm["id"],set())
    g0=[j for k,j in a if k=="g0"]; kinds=collections.Counter(k for k,j in a)
    g0r=[row[j] for j in g0]
    inj=[r for r in g0r if g["origin"][r]&4]; own=[r for r in g0r if not g["origin"][r]&4]
    print(os.path.basename(d)[20:50],"last material inc",round(lm["key"]),"gen",lm["gen"],"t",round(lm["t"],1),"| ancestors:",dict(kinds),"gen-0 warm rows",len(inj),"keys",sorted(set(np.round(g["key"][inj]).astype(int)))[:8],"... gen-0 own rows",len(own),"feasible",int(g["feasible"][own].sum()) if own else 0)
    # per-gen material gain timeline
    gg=collections.OrderedDict(); prev=None
    for e in best:
        if prev is not None: gg[e["gen"]]=gg.get(e["gen"],0)+(prev-e["key"])
        prev=e["key"]
    print("   gain by gen (units of 1000):",[(k,round(v/1000,1)) for k,v in gg.items() if v>1])
    c=chk[chk.run_id==os.path.basename(d)].sort_values("t")
    if len(c):
        m=c[(c.t-lm["t"]).abs()<0.05]
        print("   checked row of last material inc:", m[["t","obj_recomputed","ok","worst_row_scip","worst_int","worst_bound"]].to_dict("records"), "| final row worst_row", float(c.worst_row_scip.iloc[-1]))
print()
for d in sorted(glob.glob("traces/raw/d045-a/*")):
    if "fastx" in d: continue
    g=np.load(d+"/ea.genealogy.npz"); ev=[json.loads(l) for l in open(d+"/ea.events.jsonl")]
    inc=min(e["obj"] for e in ev if e["kind"]=="incumbent")
    V=g["V"]; key=g["key"]; f=g["feasible"]; m=(~f)&(g["birth"]>0)
    tol=1e-6*max(1,abs(inc))
    out=[]
    for lo,hi in ((0,1e-6),(1e-6,1e-4),(1e-4,1e-2),(1e-2,1),(1,1e9)):
        s=m&(V>=lo)&(V<hi); b=s&(key<inc-tol)
        rel=((inc-key[b])/max(1,abs(inc))) if b.any() else np.array([0])
        out.append((f"V<{hi:g}",int(s.sum()),int(b.sum()),float(f"{np.median(rel):.3g}"),float(f"{rel.max():.3g}")))
    gens=[e for e in ev if e["kind"]=="gen"]
    print(os.path.basename(d)[:28],"inc",inc,"| infeasible survivors by V bin: (bin, n, n key<inc by>1e-6, median rel gain, max):",out)
    print("    n1 by gen:",[(e["gen"],e["n1"],round(e["feas_share"]*e["pop"])) for e in gens[:4]+gens[-2:]])
