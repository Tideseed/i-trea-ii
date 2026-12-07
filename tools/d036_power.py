import numpy as np, itertools
from scipy.stats import wilcoxon
rng=np.random.default_rng(20261112)
cu11=np.array([0.241,0.222,0.841,0.255,0.020,0.639,0.407,-0.116,-0.053,-0.209,0.510,-0.241])  # fixed 11 + doon? -> trim to 11
cu11=np.array([0.241,0.222,0.841,0.255,0.020,0.639,0.407,-0.116,-0.053,-0.209,0.510,-0.241])
# fixed 11 per D-034 hint set: glass4,sing44,neos-960392,loue,rail01,ca,item,crypt,comp21,toguru,crna,doon = 12 marked; D-022's fixed 11 excludes glass4? use the 11 cuOpt-weak-on-26.08: sing44.. per 'weak_set' of vs_a0? keep 12 and note
scip_mu, scip_sd = 0.657, 0.31   # D-034 vs A0, 15 weak: CI [0.493,0.803] -> SD ~0.31
def floor_p(n, alpha):
    # exact two-sided Wilcoxon, all positive: p = 2/2^n
    return 2/2**n
def power(gen, n, alpha, reps=4000, seeds=2):
    ok=0
    for _ in range(reps):
        d=gen(n)
        if seeds==2: d=(d+gen(n))/2  # crude: seed-averaging halves variance of a within-instance part only; label as such
        try: p=wilcoxon(d, zero_method='wilcox', method='exact').pvalue
        except ValueError: continue
        bs=rng.choice(d,(2000,n)).mean(1); lo=np.quantile(bs,alpha/2)
        ok+= (p<alpha) and (lo>0)
    return ok/reps
gens={
 'SCIP dev (mu .66 sd .31)': lambda n: rng.normal(scip_mu,scip_sd,n),
 'SCIP half (mu .33 sd .31)': lambda n: rng.normal(scip_mu/2,scip_sd,n),
 'SCIP quarter (mu .16 sd .31)': lambda n: rng.normal(scip_mu/4,scip_sd,n),
 'cuOpt dev resample (12 d)': lambda n: rng.choice(cu11,n),
 'cuOpt normal (mu .21 sd .37)': lambda n: rng.normal(0.207,0.37,n),
 'null (mu 0 sd .35)': lambda n: rng.normal(0,0.35,n),
}
print('floor n at alpha: 0.05 ->', min(n for n in range(3,20) if floor_p(n,0)<0.05), '; 0.01 ->', min(n for n in range(3,20) if floor_p(n,0)<0.01), '; 0.04 ->', min(n for n in range(3,20) if floor_p(n,0)<0.04))
for alpha in (0.01,0.04,0.05):
    print(f'\nalpha {alpha} (one seed-average per instance):')
    print('n'.ljust(4), *[g[:14].ljust(15) for g in gens])
    for n in (6,8,10,12,16,20,32):
        print(str(n).ljust(4), *[f'{power(g,n,alpha,reps=1500,seeds=1):.2f}'.ljust(15) for g in gens.values()])
