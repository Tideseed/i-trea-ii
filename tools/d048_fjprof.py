"""D-048 step P — feasibility-jump repair profile (Fable 5.2 roadmap). Development measurement, no claims.

Per instance a start set of k rows: the warm rows (datasets/d045_warm, datasets/d047_warm) cycled, each with 4 seeded
integer mutations (the children's neighbourhood); the cutoff is armed at the best warm key. Each call runs
`FJGpu.run(X, horizon=H, cap_s=C)` in ONE chunk (mem budget sized for k) unless --also-default-budget; the reading is
seconds per lane step = sum(launch seconds) / sum(launch steps) from `last_profile`, plus steps, finished_* and chunks.
Sweep, one variable at a time from the baseline (k 256, armed, row_scan_cap 0, threads 128, one chunk): k, not armed,
row_scan_cap, threads, default budget. A CPU part (`--cpu`) runs FJCpu on one core for 32 lanes.
Not built here (stated deviation from D-048): the -DFJ_PROF counter kernel.

    python tools/d048_fjprof.py --instances bts4-cta,hgms30,fastxgemm-n3r23s5t6,nag --out traces/bench/d048_fjprof.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np

from itrea import paths
from itrea.config import EAConfig
from itrea.problem import load as load_problem

ROOT = paths.ROOT
INST = {"bts4-cta": "data/miplib-collection/inst/bts4-cta.mps.gz", "hgms30": "data/miplib-collection/inst/hgms30.mps.gz",
        "fastxgemm-n3r23s5t6": "data/miplib-collection/inst/fastxgemm-n3r23s5t6.mps.gz",
        "nag": "data/miplib-collection/inst/nag.mps.gz"}
WARM = {"bts4-cta": "datasets/d047_warm/bts4-cta__s3002.sol.json.gz", "hgms30": "datasets/d047_warm/hgms30__s3002.sol.json.gz",
        "fastxgemm-n3r23s5t6": "datasets/d045_warm/fastxgemm-n3r23s5t6__s3002.sol.json.gz",
        "nag": "datasets/d045_warm/nag__s3002.sol.json.gz"}


def start_set(prob, name, k, seed):
    data = json.loads(gzip.open(ROOT / WARM[name], "rt").read())
    rows = data if isinstance(data, list) else [data]
    idx = prob.name_index() if callable(getattr(prob, "name_index", None)) else {n: j for j, n in enumerate(prob.names)}
    W = np.zeros((len(rows), prob.n))
    for r, vals in enumerate(rows):
        for nm, v in vals.items():
            j = idx.get(nm)
            if j is not None:
                W[r, j] = float(v)
    W[:, prob.ints] = np.round(W[:, prob.ints])
    W = np.clip(W, prob.lb, prob.ub)
    keys = np.array([prob.key_of_objective(float(prob.objective(w))) for w in W])
    rng = np.random.default_rng(seed)
    X = W[np.arange(k) % len(W)].copy()
    for i in range(k):
        j = rng.choice(prob.ints, size=min(4, prob.ints.size), replace=False)
        lo, hi = np.ceil(prob.lb[j]), np.floor(prob.ub[j])
        X[i, j] = np.clip(X[i, j] + rng.choice([-1, 1], size=j.size), lo, hi)
    return X, float(keys.min())


def one_call(dp, cfg, X0, best_key, *, k, armed, rsc, threads, budget, H, cap_s, seed):
    import cupy as cp
    from itrea.ea.ls_fj_gpu import FJGpu
    fj = FJGpu(dp, cfg, imp_tol=1e-9, mem_budget_bytes=budget, seed=seed, threads=threads, row_scan_cap=rsc)
    if armed:
        fj.set_cutoff(best_key)
    X = cp.asarray(X0[:k], dtype=cp.float64)
    t = time.monotonic()
    out = fj.run(X, horizon=H, cap_s=cap_s)
    wall = time.monotonic() - t
    prof = fj.last_profile or {}
    steps = secs = 0.0
    for ch in prof.get("chunks", []) or []:
        for L in (ch.get("launches") if isinstance(ch, dict) else ch) or []:
            if isinstance(L, dict):
                steps += float(L.get("steps", 0)); secs += float(L.get("seconds", 0))
            elif isinstance(L, (list, tuple)) and len(L) >= 2:
                steps += float(L[0]); secs += float(L[1])
    lane_steps = float(out.get("steps", steps) or steps)
    return dict(k=k, armed=armed, row_scan_cap=rsc, threads=threads, budget_mb=budget >> 20, wall_s=round(wall, 3),
                steps=lane_steps, s_per_lane_step=(wall / lane_steps * k) if lane_steps else None,
                lane_steps_per_s=(lane_steps / wall) if wall else None, chunk=out.get("chunk"),
                launches=out.get("launches"), finished_feasible=out.get("finished_feasible"),
                finished_stall=out.get("finished_stall"), finished_budget=out.get("finished_budget"),
                interrupted=out.get("interrupted"), prof_steps=steps, prof_s=secs)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--instances", default=",".join(INST))
    ap.add_argument("--config", default="configs/frozen-v2-f1.yaml")
    ap.add_argument("--horizon", type=int, default=1024)
    ap.add_argument("--cap-s", type=float, default=10.0)
    ap.add_argument("--pool-gb", type=float, default=12.0)
    ap.add_argument("--out", default="traces/bench/d048_fjprof.json")
    ap.add_argument("--cpu", action="store_true", help="CPU part only (FJCpu, 32 lanes, one core)")
    a = ap.parse_args(argv)
    cfg = EAConfig.from_yaml(ROOT / a.config).repair
    res = []
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    if a.cpu:
        from itrea.backend import get_backend
        from itrea.ea.evaluate import to_device
        from itrea.ea.ls_fj_cpu import FJCpu
        bk = get_backend("numpy")
        for name in a.instances.split(","):
            prob = load_problem(ROOT / INST[name])
            X0, best = start_set(prob, name, 32, 7)
            fj = FJCpu(to_device(prob, bk), cfg, imp_tol=1e-9, seed=7)
            fj.set_cutoff(best)
            t = time.monotonic(); o = fj.run(X0.copy(), horizon=a.horizon, cap_s=a.cap_s); w = time.monotonic() - t
            res.append(dict(instance=name, part="cpu", k=32, wall_s=round(w, 3), steps=o.get("steps"),
                            lane_steps_per_s=(o.get("steps") or 0) / w if w else None))
            print(json.dumps(res[-1]), flush=True)
        json.dump(res, open(out, "w"), indent=1)
        return 0
    from itrea.backend import get_backend
    from itrea.ea.evaluate import to_device
    bk = get_backend("cupy", gpu_mem_gb=a.pool_gb)
    for name in a.instances.split(","):
        prob = load_problem(ROOT / INST[name])
        X0, best = start_set(prob, name, 1024, 7)
        dp = to_device(prob, bk)
        big = int(a.pool_gb * 0.6 * (1 << 30))
        base = dict(k=256, armed=True, rsc=0, threads=128, budget=big)
        sweep = [dict(base)] + [dict(base, k=v) for v in (32, 128, 1024)] + [dict(base, armed=False)] + \
                [dict(base, rsc=v) for v in (1024, 4096)] + [dict(base, threads=v) for v in (32, 256)] + \
                [dict(base, budget=1 << 30)]
        for i, s in enumerate(sweep):
            try:
                r = one_call(dp, cfg, X0, best, H=a.horizon, cap_s=a.cap_s, seed=11 + i, **s)
            except Exception as e:  # noqa: BLE001
                r = dict(s, error=repr(e)[:300])
            r["instance"] = name
            res.append(r)
            print(json.dumps(r, default=str), flush=True)
            json.dump(res, open(out, "w"), indent=1, default=str)
        del dp
        bk.free() if hasattr(bk, "free") else None
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
