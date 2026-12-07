import json,sys,glob,os
import numpy as np
for d in sorted(glob.glob(sys.argv[1])):
    name=os.path.basename(d).split("__180s")[0]; lp=[]; best=[]; tails=[]; lpe=None
    for l in open(d+"/ea.events.jsonl"):
        e=json.loads(l); k=e.get("kind")
        if k=="lp_decode": lp.append(e)
        elif k=="lp": lpe=e
        elif k in("best","incumbent"): best.append((round(e["t"],1),e.get("source") or e.get("src") or e.get("origin"),e.get("obj") or e.get("key")))
        elif k=="rclock":
            for c in e.get("calls",[]):
                if c["site"]!="children" or c.get("cut"): continue
                st=np.array(c["steps"]); T=[x for x in c["t"] if x is not None]
                lv=[2**j for j in range(7,7+len(T))]
                q90=np.quantile(st,0.9); 
                t90=np.interp(min(q90,st.max()), lv+[st.max()] if lv[-1]<st.max() else lv, T+[c["s"]] if lv[-1]<st.max() else T)
                tails.append((t90/c["s"], st.max()/np.median(st)))
    s=json.load(open(d+"/ea.summary.json"))
    c=s.get("counters",s)
    print("==",name, "| tail: share of call time until 90 pct lanes done med=%.2f, max/med steps=%.1f (n=%d)"%(np.median([a for a,b in tails]) if tails else -1, np.median([b for a,b in tails]) if tails else -1, len(tails)))
    print("  counters:", {k:c[k] for k in c if any(x in k for x in("immig","ls_calls","ls_launch","children","stagn","abort"))})
    print("  lp:", json.dumps(lpe)[:300] if lpe else None)
    print("  lp_decode events:", len(lp), "| first:", json.dumps(lp[0])[:500] if lp else None)
    if lp: print("  last:", json.dumps(lp[-1])[:900])
    print("  best:", best[:12])
