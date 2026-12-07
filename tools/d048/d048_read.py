import json,sys,glob,os,collections
for d in sorted(glob.glob(sys.argv[1])):
    kinds=collections.Counter(); gens=[]; rc=[]; other={}
    for l in open(d+"/ea.events.jsonl"):
        e=json.loads(l); k=e.get("kind") or e.get("event"); kinds[k]+=1
        if k=="gen": gens.append(e)
        elif k and k.startswith("rclock"): rc.append(e)
        elif k in("prepare","memory","start","warm_start","note") and k not in other: other[k]=e
    print("==",os.path.basename(d)); print(dict(kinds))
    for k,e in other.items(): print(k, json.dumps(e)[:700])
    for g in gens[:2]+gens[-1:]:
        print("GEN", json.dumps(g)[:1500])
    for r in rc[:1]+rc[-1:]:
        print("RC", json.dumps(r)[:2500])
