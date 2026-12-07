"""D-050 "between" step: replay the logged nag N2 partners (n_diff <= 150) on CPU, 20 seeds x T/2 each.

For each N2 result event of the D-050 nag runs with `partner_info.diff_idx`: the incumbent at send time is the last
EA incumbent stored before the request (`ea.incumbents.npz`, t <= result t - seconds); the free set is the partner's
difference set padded at the logged share (the worker's own `free_set`, a stand-in partner that differs exactly on
`diff_idx`); each seed runs `SubMIPSolver._solve_once` with limit T/2 = 10 s. The reading is points / tries.

    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= PYTHONPATH=src python tools/d050/replay.py --out traces/bench/d050_replay.json
"""
from __future__ import annotations

import argparse
import glob
import json
import time

import numpy as np

from itrea import paths
from itrea.ea import submip as S
from itrea.trace import iter_incumbents

ROOT = paths.ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--limit", type=float, default=10.0)
    ap.add_argument("--shares", default="", help="comma list: replay each DISTINCT partner (by origin) at these shares")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    mps = str(ROOT / "data/miplib-collection/inst/nag.mps.gz")
    solver = S.SubMIPSolver(mps, None, time_limit=20.0)
    cases = []
    for d in sorted(glob.glob(str(ROOT / "traces/raw/d050/nag__*"))):
        _, inc = iter_incumbents(d + "/ea.incumbents.npz")
        incs = [(t, x) for t, _, _, x in inc]
        for e in map(json.loads, open(d + "/ea.events.jsonl")):
            p = e.get("partner_info") or {}
            if e.get("kind") != "submip" or e.get("what") != "result" or not str(e.get("nbh", "")).startswith("N2"):
                continue
            if not p.get("diff_idx") or p.get("n_diff", 999) > 150:
                continue
            t_req = float(e["t"]) - float(e.get("seconds") or 0.0)
            x = [x for t, x in incs if t <= t_req][-1]
            cases.append(dict(run=d.split("/")[-1], req=e["req"], nbh=e["nbh"], origin=p.get("origin"),
                              n_diff=p["n_diff"], share=e.get("share", 0.1), won=bool(e.get("better")), x=x,
                              diff=np.asarray(p["diff_idx"], int)))
    if a.shares:                                   # Fable 2026-12-06: share grid on the distinct partners
        seen, grid = set(), []
        for c in cases:
            if c["origin"] in seen:
                continue
            seen.add(c["origin"])
            grid += [dict(c, share=float(sh)) for sh in a.shares.split(",")]
        cases = grid
    res = []
    for c in cases:
        x = np.asarray(c["x"], float)
        xr = x.copy(); xr[solver.int_idx] = np.rint(xr[solver.int_idx])
        print("case", c["run"][:34], c["req"], "inc key", round(float(solver.key(np.clip(xr, solver.lb, solver.ub))), 6),
              flush=True)
        aux = x.copy()
        aux[c["diff"]] = np.rint(x[c["diff"]]) + 1.0
        pts = []
        for s in range(a.seeds):
            spec = dict(kind="N2", seed=7_000_000 + 1000 * c["req"] + s, share=float(c["share"]), partner="r")
            t = time.monotonic()
            rep = solver._solve_once(x, spec, aux, limit=a.limit)
            pts.append([rep["status"], round(time.monotonic() - t, 3), bool(rep["has_point"]),
                        None if rep["obj"] is None else round(rep["obj"], 6)])
        r = {k: c[k] for k in ("run", "req", "nbh", "origin", "n_diff", "share", "won")}
        r.update(points=sum(p[2] for p in pts), tries=len(pts), solves=pts)
        res.append(r)
        print(json.dumps({k: r[k] for k in ("run", "req", "nbh", "origin", "n_diff", "share", "won", "points", "tries")}),
              flush=True)
        json.dump(res, open(ROOT / a.out, "w"), indent=1)
    tot_p, tot_t = sum(r["points"] for r in res), sum(r["tries"] for r in res)
    print("RATE", tot_p, "/", tot_t, round(tot_p / max(1, tot_t), 3))


if __name__ == "__main__":
    main()
