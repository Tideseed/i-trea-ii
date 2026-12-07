import numpy as np, json, sys, glob, os, collections
def run(d):
    name=os.path.basename(d).split("__")[0][:10]; seed=os.path.basename(d).split("__")[2]
    s=json.load(open(d+"/ea.summary.json")); g=np.load(d+"/ea.genealogy.npz")
    ev=[json.loads(l) for l in open(d+"/ea.events.jsonl")]
    gens=[e for e in ev if e["kind"]=="gen"]; best=[e for e in ev if e["kind"]=="best"]; rc=[e for e in ev if e["kind"]=="rclock"]
    inc=[e for e in ev if e["kind"]=="incumbent"]
    print("=====",name,seed,"gens",s["generations"],"children",s["children"],"geneal",s["genealogy_rows"],"dups",s["duplicates"],"warm_rows",s["warm_rows"],
          "imm adm/drop",s["immigrants_admitted"],s["immigrants_dropped"],"stag",s["stagnation_events"])
    print(" ls: feasible",s["ls_finished_feasible"],"stall",s["ls_finished_stall"],"budget",s["ls_finished_budget"],"horizon",s["ls_finished_horizon"],
          "| lpd solved",s.get("lpd_solved"),"ok",s.get("lpd_ok"),"entered",s.get("lpd_entered"),"inc",s.get("lpd_incumbents"))
    print(" inc events: n",len(inc),"first",inc[0]["obj"] if inc else None,"last",inc[-1]["obj"] if inc else None, "t0", round(inc[0]["t"],1) if inc else None)
    # best events ops
    c=collections.Counter(); gain=collections.Counter(); prev=None
    for e in best:
        k="lp_decode" if "lp_decode" in e["ops"] else ("injected" if e["ops"]==["injected"] else "child")
        c[k]+=1
        if prev is not None: gain[k]+=prev-e["key"]
        prev=e["key"]
    print(" best events by kind",dict(c),"gain",{k:round(v,6) for k,v in gain.items()})
    # rclock levels: time share
    lv=collections.Counter()
    for e in rc: lv[str(e["level"])]+=e["gen_s"]
    print(" rclock time by level",{k:round(v,1) for k,v in lv.items()}, "gen0_s", round(rc[0]["gen_s"],1) if rc else None)
    stc=collections.Counter()
    for e in rc:
        for cl in e["calls"]:
            if cl["site"]=="children" and isinstance(cl.get("status"),str):
                for ch in cl["status"]: stc[(cl["cut"],ch)]+=1
    print(" child lane status (cut,code)",dict(stc))
    # genealogy
    b=g["birth"]; feas=g["feasible"]; key=g["key"]; rpa=g["rank_pa"]; rpb=g["rank_pb"]; org=g["origin"]; V=g["V"]
    # incumbent at start of each generation
    incg={}; cur=np.inf
    bygen=collections.defaultdict(list)
    for e in inc: bygen[e.get("gen",0)].append(e["obj"])
    G=int(b.max()); incbefore=np.full(G+2,np.inf)
    cur=min(bygen.get(0,[np.inf]))
    for gg in range(1,G+1):
        incbefore[gg]=cur
        if gg in bygen: cur=min(cur,min(bygen[gg]))
    ch=(b>0)&(rpa>=0)
    imm=(b>0)&((org&8)!=0)
    lpd=(b>0)&((org&(1<<13))!=0)
    print(" rows: init",int((b==0).sum()),"init feas",int(((b==0)&feas).sum()),"children",int(ch.sum()),"immig",int(imm.sum()),"lpd",int(lpd.sum()))
    fc=ch&feas
    ib=incbefore[np.clip(b,0,G+1)]
    tol=1e-9*np.maximum(1,np.abs(ib))
    better=fc&(key<ib-tol); twin=fc&(np.abs(key-ib)<=1e-6*np.maximum(1,np.abs(ib)))&~better; worse=fc&~better&~twin
    print(" feasible children",int(fc.sum()),"better",int(better.sum()),"twin(1e-6)",int(twin.sum()),"worse",int(worse.sum()),
          "distinct keys(1e-6 rel)",len(np.unique(np.round(key[fc]/np.maximum(1,abs(cur))*1e6))))
    if worse.any():
        rel=(key[worse]-ib[worse])/np.maximum(1,np.abs(ib[worse])); print("   worse rel gap q10/50/90",np.quantile(rel,[.1,.5,.9]).round(6))
    if better.any():
        rel=(ib[better]-key[better])/np.maximum(1,np.abs(ib[better])); print("   better rel gain q10/50/90/max",np.quantile(rel,[.1,.5,.9,1]).round(9), "n>1e-6", int((rel>1e-6).sum()), "n>1e-3", int((rel>1e-3).sum()))
    # infeasible children: key vs inc
    ic=ch&~feas
    print(" infeasible children (survivors)",int(ic.sum()),"key<inc",int((ic&(key<ib-tol)).sum()),"V med",np.median(V[ic]) if ic.any() else None, "V q10", np.quantile(V[ic],.1) if ic.any() else None, "minV", V[ic].min() if ic.any() else None)
    # parent rank pair table
    print(" parent-rank pairs: n, feasible, better")
    for pa in (0,1,2):
        for pb in (pa,) if False else (0,1,2):
            if pb<pa: continue
            m=ch&(((rpa==pa)&(rpb==pb))|((rpa==pb)&(rpb==pa)))
            if m.sum(): print("   ",pa,pb,int(m.sum()),int((m&feas).sum()),int((m&better).sum()))
    # ops for better children
    oc=collections.Counter()
    names={4:"xu",5:"xb",7:"mflip",8:"mstep",10:"mlp",11:"mviol",14:"mobj",15:"xagree"}
    for o in org[better]:
        oc["+".join(v for k,v in names.items() if o>>k&1)]+=1
    print(" better-children ops",dict(oc))
    of=collections.Counter()
    for o in org[fc]:
        of["+".join(v for k,v in names.items() if o>>k&1)]+=1
    print(" feasible-children ops",dict(of.most_common(8)))
    oa=collections.Counter()
    for o in org[ch]:
        for k,v in names.items():
            if o>>k&1: oa[v]+=1
    ofe=collections.Counter()
    for o in org[fc]:
        for k,v in names.items():
            if o>>k&1: ofe[v]+=1
    print(" per-op feasible rate",{k:(ofe[k],oa[k]) for k in oa})
    for e in gens[::max(1,len(gens)//6)]+[gens[-1]]:
        print("  GEN",{k:e.get(k) for k in ["gen","n0","n1","n2","pop","feas_share","rank0_candidates","rank0_over_quota","shortfall","r1_dmed","r1_dmax","r1_gap","best_key","median_key","rc_level","children_per_s"]})
    fr=[e for e in ev if e["kind"]=="frontier"]
    if fr: print("  frontier last",{k:fr[-1][k] for k in ["size","best_key","worst_key","max_dist","mean_dist_to_inc"]})
for d in sys.argv[1:]: run(d)
