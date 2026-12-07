"""D-046 (Fable 5.2, 2026-12-01 evening; appended to D-045 "Next step"): confirm and separate the fastxgemm effect.

    python tools/d046.py jobs1        # phase 1: cuOpt alone (A6F, 300 s) on n3r23s5t6 s3004/s3005 and the siblings
                                      #   n3r21s3t6 / n3r22s4t6 s3002/s3003; F1-only arm (A5 + frozen-v2-f1, ONE-row warm
                                      #   start = datasets/d044_warm) on n3r23s5t6 s3002/s3003 (180 s)
    python tools/d046.py warm         # after phase 1 + a checked table: all distinct checked cuOpt incumbents at t <= 120 s
                                      #   of each phase-1 A6F run -> datasets/d046_warm/<name>__s<seed>.sol.json.gz
    python tools/d046.py jobs2        # phase 2: A5 + frozen-v2-f1 + those warm files, 180 s, same (instance, seed) pairs
"""
from __future__ import annotations

import gzip
import json
import sys

import numpy as np

from itrea import paths
from itrea.experiments import make_jobs as mj

INST = "data/miplib-collection/inst/{}.mps.gz"
PAIRS = (("fastxgemm-n3r23s5t6", 3004), ("fastxgemm-n3r23s5t6", 3005), ("fastxgemm-n3r21s3t6", 3002),
         ("fastxgemm-n3r21s3t6", 3003), ("fastxgemm-n3r22s4t6", 3002), ("fastxgemm-n3r22s4t6", 3003))


def _job(n, seed, arm, budget, set_, var, k, **kw):
    return mj.job(INST.format(n), set_, arm, seed, budget, name=n, stratum="d046", split="dev",
                  block=f"{n}__{var}__s{seed}__{set_}", variant=var, harness="itx1", cuopt="26.10", priority=k, **kw)


def jobs1():
    j = [_job(n, s, "A6F", 300.0, "d046-1", "d046", k) for k, (n, s) in enumerate(PAIRS)]
    for s in (3002, 3003):
        j.append(_job("fastxgemm-n3r23s5t6", s, "A5", 180.0, "d046-1", "d046f1only", len(j),
                      config="configs/frozen-v2-f1.yaml",
                      overrides={"seeding.warm_start": f"datasets/d044_warm/fastxgemm-n3r23s5t6__s{s}.sol.json.gz"}))
    mj.write_jobs(j, paths.ROOT / "jobs" / "d046-1.jsonl")
    print(len(j), "phase-1 jobs")


def warm():
    import pandas as pd
    from itrea.analysis import check_solutions as C
    chk = pd.read_parquet(paths.ROOT / "datasets" / "d046_1_checked.parquet")
    out = paths.ROOT / "datasets" / "d046_warm"
    out.mkdir(exist_ok=True)
    for n, s in PAIRS:
        m = C.read_model(paths.ROOT / INST.format(n), "highs")
        g = chk[chk.run_id.str.startswith(f"{n}__A6F@d046__s{s}__300s") & chk.ok.astype(bool) & (chk.role == "cuopt")]
        best = float((m.sense * g.obj_recomputed).min() * m.sense) if len(g) else None
        g120 = g[g.t <= 120.0]
        rows, seen = [], set()
        if len(g120):
            rid = g120.run_id.iloc[0]
            with np.load(paths.ROOT / "traces/raw/d046-1" / rid / "cuopt.incumbents.npz") as zf:   # each array once
                z = {kk2: zf[kk2] for kk2 in ("names", "ptr", "idx", "val")}
            names = [str(x) for x in z["names"]]
            nm = C.NameMap(m, names)
            for k in sorted(g120.k.astype(int)):
                x = np.zeros(len(names))
                a, b = int(z["ptr"][k]), int(z["ptr"][k + 1])
                x[z["idx"][a:b]] = z["val"][a:b]
                xm = np.clip(nm.to_model(x), m.lb, m.ub)
                key = xm.round(9).tobytes()
                if key not in seen:
                    seen.add(key)
                    rows.append({m.names[j]: float(xm[j]) for j in np.flatnonzero(xm)})
        with gzip.open(out / f"{n}__s{s}.sol.json.gz", "wt") as f:
            json.dump(rows, f)
        print(n, s, "warm rows", len(rows), "cuOpt-alone best checked at 300 s", best)


def jobs2():
    j = [_job(n, s, "A5", 180.0, "d046-2", "d046f1f5", k, config="configs/frozen-v2-f1.yaml",
              overrides={"seeding.warm_start": f"datasets/d046_warm/{n}__s{s}.sol.json.gz"})
         for k, (n, s) in enumerate(PAIRS)]
    mj.write_jobs(j, paths.ROOT / "jobs" / "d046-2.jsonl")
    print(len(j), "phase-2 jobs")


if __name__ == "__main__":
    {"jobs1": jobs1, "warm": warm, "jobs2": jobs2}[sys.argv[1]]()
