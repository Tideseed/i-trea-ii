import json, numpy as np, sys
from collections import Counter
d=sys.argv[1]
c=Counter(); ex={}
for l in open(d+'/ea.events.jsonl'):
    e=json.loads(l); c[e['kind']]+=1; ex[e['kind']]=e
print(c)
for k,e in ex.items():
    s=json.dumps(e); print(k, len(s)); print(s[:2500]); print()
for f in ['ea.genealogy.npz','ea.incumbents.npz','ea.frontier.npz']:
    z=np.load(d+'/'+f, allow_pickle=True)
    print(f,{k:(z[k].shape,str(z[k].dtype)) for k in z.files})
s=json.load(open(d+'/ea.summary.json'))
print({k:(v if not isinstance(v,(dict,list)) else type(v).__name__+str(len(v))) for k,v in s.items() if k!='config'})
