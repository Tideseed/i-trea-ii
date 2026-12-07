"""D-048 R12': cuOpt 26.10 on the SAME restricted models as N phase A (submip_probe.py), heuristics-only and default.
Neighbourhoods are rebuilt with submip_probe.Ctx (same seed 3002, same draw order, so the same F); each restricted model
(integers outside F fixed at the rounded incumbent by bounds, the cutoff row, N4's local-branching row) is written as MPS by
highspy and read back by cuOpt, so both solvers see one file. Incumbent = MIP start; 20 s, 5 threads, seed 3002; RMM <= 6 GB.
Every returned point is checked on the ORIGINAL model (check_vector, 1e-6).

    PYTHONPATH=src:tools/d048 ~/venvs/itrea-cuopt2610/bin/python tools/d048/r12_probe.py --instance bts4-cta --out traces/bench/d048_r12.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import submip_probe as sp
from itrea.analysis.check_solutions import check_vector

PLAN_KINDS = {"bts4-cta": ("N1", "N3", "N4"), "pb-grow22": ("N1", "N3", "N4"), "neos-4335793-snake": ("N4",)}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def build_plan(c, hs, kinds):
    M = c.M
    ints = c.int_idx
    plan = []
    if "N1" in kinds:
        h = hs.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("solve_relaxation", True)
        h.passModel(c.lp)
        h.setOptionValue("time_limit", 60.0)
        h.run()
        if h.getModelStatus() == hs.HighsModelStatus.kOptimal:
            xlp = np.asarray(h.getSolution().col_value, dtype=np.float64)
            plan.append(("N1", {}, c.mask_from(ints[np.rint(xlp[ints]) != c.x_inc[ints]]), None))
    if "N3" in kinds:
        for share in (0.05, 0.10, 0.20):
            for draw in (0, 1):
                plan.append(("N3", dict(share=share, draw=draw), c.n3(share), None))
    if "N4" in kinds:
        for k in (10, 20):
            plan.append(("N4", dict(k=k), np.ones(M.n, bool), c.local_branching_row(k)))
    return plan


def write_model(c, hs, free, extra_row, path):
    h = hs.Highs()
    h.setOptionValue("output_flag", False)
    h.passModel(c.lp)
    fixed = c.int_idx[~free[c.int_idx]]
    if fixed.size:
        h.changeColsBounds(int(fixed.size), fixed, c.x_inc[fixed], c.x_inc[fixed])
    nz = np.flatnonzero(c.M.c != 0).astype(np.int32)
    h.addRow(-hs.kHighsInf, c.inc - c.M.offset - sp.REL * max(1.0, abs(c.inc)), int(nz.size), nz, c.M.c[nz])
    if extra_row is not None:
        lo, hi, idx, val = extra_row
        h.addRow(lo, hi, int(len(idx)), np.asarray(idx, np.int32), np.asarray(val, np.float64))
    h.writeModel(str(path))


def cuopt_solve(path, c, heur_only, T, threads, seed, names_orig):
    from cuopt.linear_programming import ParseMps, Solve, SolverSettings
    dm = ParseMps(str(path))
    names = [str(n) for n in dm.get_variable_names()]
    pos = {nm: j for j, nm in enumerate(names_orig)}
    dm.set_initial_primal_solution(np.array([c.x_inc[pos[nm]] for nm in names], dtype=np.float64))
    st = SolverSettings()
    for k, v in (("time_limit", T), ("log_to_console", False), ("num_cpu_threads", threads), ("random_seed", seed),
                 ("mip_absolute_gap", 0.0), ("mip_relative_gap", 0.0)):
        st.set_parameter(k, v)
    if heur_only:
        st.set_parameter("mip_heuristics_only", True)
    t0 = time.monotonic()
    out = dict(mode="heuristics_only" if heur_only else "default", x=None)
    try:
        sol = Solve(dm, st)
        err = int(sol.get_error_status())
        out.update(error_status=err, status=str(sol.get_termination_status()))
        if not err:
            xv = np.asarray(sol.get_primal_solution(), dtype=np.float64)
            if xv.size == len(names):
                x = np.empty(len(names_orig))
                for nm, v in zip(names, xv):
                    x[pos[nm]] = v
                out["x"] = x
                out["cuopt_objective"] = float(sol.get_primal_objective())
    except Exception as e:  # noqa: BLE001
        out.update(exception=repr(e)[:300])
    out["seconds"] = round(time.monotonic() - t0, 3)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", required=True)
    ap.add_argument("--out", default="traces/bench/d048_r12.json")
    ap.add_argument("--T", type=float, default=20.0)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--seed", type=int, default=3002)
    ap.add_argument("--rmm-gb", type=float, default=6.0)
    ap.add_argument("--workdir", default="/tmp/d048_r12")
    a = ap.parse_args()
    import highspy as hs
    import rmm.mr as mr
    mr.set_current_device_resource(mr.LimitingResourceAdaptor(mr.CudaMemoryResource(), int(a.rmm_gb * 1024**3)))
    Path(a.workdir).mkdir(parents=True, exist_ok=True)
    phaseA = json.load(open("traces/bench/d048_submip.json"))[a.instance]
    c = sp.Ctx(a.instance, hs, a.T, a.seed)
    plan = build_plan(c, hs, PLAN_KINDS[a.instance])
    # phase-A solves in the same order: map (neighbourhood, params) -> HiGHS record
    pa = {(s["neighbourhood"], json.dumps(s.get("params") or {}, sort_keys=True)): s for s in phaseA["solves"]}
    res = dict(instance=a.instance, incumbent_checked_value=c.inc_checked, bar=sp.BAR[a.instance], T=a.T, threads=a.threads,
               seed=a.seed, rmm_gb=a.rmm_gb, solves=[])
    for nb, par, F, xr in plan:
        mps = Path(a.workdir) / f"{a.instance}_{nb}_{'_'.join(f'{k}{v}' for k, v in par.items())}.mps"
        write_model(c, hs, F, xr, mps)
        h = pa.get((nb, json.dumps(par, sort_keys=True)), {})
        if h.get("n_free_ints") not in (None, int(F[c.int_idx].sum())):
            log("WARNING free-int count differs from phase A", nb, par, h.get("n_free_ints"), int(F[c.int_idx].sum()))
        for heur in (True, False):
            r = cuopt_solve(mps, c, heur, a.T, a.threads, a.seed, c.M.names)
            x = r.pop("x")
            rec = dict(neighbourhood=nb, params=par, n_free_ints=int(F[c.int_idx].sum()), **r,
                       highs_phaseA_status=h.get("status"), highs_phaseA_checked_value=h.get("checked_value"),
                       highs_phaseA_seconds=h.get("seconds"), checked_ok=None, checked_value=None, better=False)
            if x is not None:
                x[c.M.isint] = np.where(np.abs(x[c.M.isint] - np.rint(x[c.M.isint])) <= 1e-6, np.rint(x[c.M.isint]), x[c.M.isint])
                ck = check_vector(c.M, x, None)
                rec.update(checked_ok=bool(ck["ok"]), checked_value=float(ck["obj_recomputed"]), reason=ck["reason"])
                if ck["ok"]:
                    rec["better"] = bool(c.s * (c.inc_checked - c.s * float(ck["obj_recomputed"])) / max(1.0, abs(c.inc_checked)) > sp.REL)
            res["solves"].append(rec)
            log(a.instance, nb, par, rec["mode"], rec.get("status"), rec["seconds"], rec["checked_ok"], rec["checked_value"],
                "BETTER" if rec["better"] else "", "HiGHS:", h.get("checked_value"))
        mps.unlink()
    good = [s for s in res["solves"] if s["checked_ok"] and s["better"]]
    res["best_checked_value"] = min((s["checked_value"] for s in good), default=None)
    res["reaches_bar"] = bool(good and res["best_checked_value"] <= res["bar"])
    out = Path(a.out)
    allr = json.loads(out.read_text()) if out.exists() else {}
    allr[a.instance] = res
    out.write_text(json.dumps(allr, indent=1))


if __name__ == "__main__":
    main()
