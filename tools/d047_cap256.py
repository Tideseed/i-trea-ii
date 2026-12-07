import gzip, json, sys, glob
from itrea.analysis import check_solutions as C
sel={r['key']:r for r in json.load(open('datasets/d047_selected.json'))}
for p in sorted(glob.glob('datasets/d047_warm/*.sol.json.gz')):
    key=p.split('/')[-1].split('__')[0]
    rows=json.loads(gzip.open(p,'rt').read())
    if len(rows)<=256: print(key, len(rows), 'kept as is'); continue
    m=C.read_model(sel[key]['file'],'highs'); idx={n:j for j,n in enumerate(m.names)}
    def obj(r): return sum(m.c[idx[n]]*v for n,v in r.items())+m.offset
    rows.sort(key=lambda r: m.sense*obj(r)); keep=rows[:256]
    with gzip.open(p,'wt') as f: json.dump(keep,f)
    print(key, len(rows), '-> best 256 by objective')
