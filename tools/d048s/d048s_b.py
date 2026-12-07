import json, numpy as np, sys, glob, os
ORIG={}
for d in sys.argv[1:]:
    s=json.load(open(d+'/ea.summary.json'))
    g=np.load(d+'/ea.genealogy.npz')
    name=os.path.basename(d).split('__')[0]
    p=s['problem']
    print('=====',name, {k:v for k,v in p.items() if not isinstance(v,(list,dict))})
    print(' gens',s['generations'],'children',s['children'],'geneal',len(g['id']),'best',s['best_key'],'ls: feas',s['ls_finished_feasible'],'stall',s['ls_finished_stall'],'horizon',s['ls_finished_horizon'],'locmin',s['ls_local_minima'],'moves',s['ls_moves'])
    print(' lpd: offered F/I',s['lpd_rows_F'],s['lpd_rows_I'],'solved F/I',s['lpd_solved_F'],s['lpd_solved_I'],'ok',s['lpd_ok'],'infeas',s['lpd_infeasible'],'tl',s['lpd_time_limit'],'cached',s['lpd_cached'],'notsolved',s['lpd_not_solved'],'kept',s['lpd_kept'],'inc',s['lpd_incumbents'])
    print(' immig adm/drop',s['immigrants_admitted'],s['immigrants_dropped'],'dups',s['duplicates'],'r1 n/dmax/dmed',s['final_r1_n'],s['final_r1_dmax'],s['final_r1_dmed'])
    o=g['origin']; f=g['feasible']; k=g['key']; V=g['V']; b=g['birth']
    inc0=None
    # first incumbent key = min feasible key at birth 0
    sense=1
    warm=(o&4)>0
    best0=k[f&(b==0)].min() if (f&(b==0)).any() else np.nan
    print(' rows by birth0:',(b==0).sum(),'warm',warm.sum(),'feasible warm',(f&warm).sum(),'best0',best0)
    ch=b>0
    print(' recorded after gen0:',ch.sum(),'feasible',(f&ch).sum(),'feasible & key<best0-1e-6*|best0|:',(f&ch&(k<best0-1e-6*abs(best0))).sum(), 'infeasible w/ key<best0:',(~f&ch&(k<best0)).sum())
    # origin histogram among post gen0
    from collections import Counter
    for lab,m in [('all',ch),('feas',f&ch),('feas_better',f&ch&(k<best0-1e-9*abs(best0)))]:
        c=Counter(o[m].tolist()); print('  origin',lab,dict(sorted(c.items(),key=lambda x:-x[1])[:12]))
    vi=V[ch&~f]
    if len(vi): print('  V infeasible quantiles',np.quantile(vi,[0,.01,.1,.5,.9]).round(6))
    fk=k[f&ch]
    if len(fk): print('  feasible child key rel gap to best0 quantiles', np.quantile((fk-best0)/max(1e-9,abs(best0)),[0,.1,.5,.9,1]))
    vb=V[ch&~f&(k<best0)]
    if len(vb): print('  V of infeasible-but-better-key quantiles',np.quantile(vb,[0,.01,.1,.5]).round(6), 'n',len(vb))
