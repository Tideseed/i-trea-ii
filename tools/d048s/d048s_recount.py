"""Recount for D-048 'Search phase' table S1: children by feasibility and key against the warm incumbent (1e-6 rel)."""
import json, glob, sys, numpy as np
for i in sys.argv[1:]:
    d = glob.glob(f'traces/raw/d048-s6/{i}__A5@d048r5__*')[0]
    s = json.load(open(d + '/ea.summary.json'))
    g = np.load(d + '/ea.genealogy.npz'); f = g['feasible']; k = g['key']; V = g['V']; b = g['birth']
    best0 = k[f & (b == 0)].min(); ch = b > 0; tol = 1e-6 * max(1.0, abs(best0))
    print(i, 'children', s['children'], 'recorded', int(ch.sum()), 'ls_feasible', s['ls_finished_feasible'], 'best0', best0,
          '| feasible', int((f & ch).sum()), 'better', int((f & ch & (k < best0 - tol)).sum()),
          'twin', int((f & ch & (abs(k - best0) <= tol)).sum()), 'worse', int((f & ch & (k > best0 + tol)).sum()),
          '| infeasible better', int((~f & ch & (k < best0 - tol)).sum()), 'with V<1e-3', int((~f & ch & (k < best0 - tol) & (V < 1e-3)).sum()))
