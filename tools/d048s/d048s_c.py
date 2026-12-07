import json, numpy as np, sys, os
from collections import Counter, defaultdict
for d in sys.argv[1:]:
    name=os.path.basename(d).split('__')[0]
    s=json.load(open(d+'/ea.summary.json'))
    inc=None; codes=defaultdict(Counter); okkeys=defaultdict(list); secs=defaultdict(list); srcV=defaultdict(list)
    calls=Counter(); callkeys=None; fin=Counter()
    gens=[]
    for l in open(d+'/ea.events.jsonl'):
        e=json.loads(l)
        if e['kind']=='lp_decode' and e.get('what')=='result':
            for r in e['rows']:
                codes[r['kind']][r['code']]+=1
                if r['code'] in('ok','time_limit') and r['key'] is not None: okkeys[r['kind']].append((r['key'],r['key_src'],r['kept']))
                if r['s']: secs[r['code']].append(r['s'])
                srcV[(r['kind'],r['code'])].append(r['V_src'])
        if e['kind']=='rclock':
            for c in e['calls']:
                if callkeys is None: callkeys=list(c.keys())
        if e['kind']=='gen': gens.append(e)
    best=s['best_key']
    print('=====',name,'best',best)
    print(' call keys',callkeys)
    print(' lpd codes',{k:dict(v) for k,v in codes.items()})
    for k,v in okkeys.items():
        a=np.array([x[0] for x in v]); src=np.array([x[1] for x in v])
        rel=(a-best)/max(1e-9,abs(best))
        print('  ok',k,'n',len(a),'distinct keys',len(np.unique(np.round(a,6))),'rel gap to final best q0/.1/.5/.9',np.quantile(rel,[0,.1,.5,.9]),'n<=best+1e-9',(rel<=1e-9).sum(), 'kept',sum(x[2] for x in v))
    print('  lp secs',{k:(len(v),round(float(np.median(v)),3),round(float(np.max(v)),3)) for k,v in secs.items()})
    print('  src V median by code',{str(k):float(np.median(v)) for k,v in srcV.items()})
    g=gens[-1]
    print('  last gen: feas_share',g['feas_share'],'n0/n1/n2',g['n0'],g['n1'],g['n2'],'median_key',g['median_key'],'seconds',{k:round(v,2) for k,v in g['seconds'].items() if v>0.05})
    print('  strategy',json.dumps(s.get('strategy'))[:300])
    print('  counters',json.dumps(s.get('counters'))[:800])
