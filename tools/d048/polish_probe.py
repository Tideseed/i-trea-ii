"""D-048 Step 0: the bts4-cta polish LP (CPU, one thread). Spec: vault D-048 "Search phase", "Step 0".

Reads datasets/d047_warm/bts4-cta__s3002.sol.json.gz (best row by objective that passes the checker), rounds the 2,260 binaries, fixes them and
solves the LP over the continuous part in four variants:
  a  cold simplex, 300 s limit, fresh model
  b  warm: solve the full relaxation first, keep its basis, fix the binaries, solve again (fresh model per variant)
  c  HiGHS IPM (with crossover), 300 s, fresh model
  d  the worker's own path (`itrea.ea.lp_decode._DecodeSolver._solve_one`): one persistent model with
     solve_relaxation=True, a first (priming) solve under the 10 s cold limit, then, after the first non-optimal
     solve, `changeColsBounds` again with the same row and a 300 s limit (the anchor basis is only set after an optimal solve)
Per variant: HiGHS model status, seconds, iterations, objective, the checked value (check_vector, 1e-6), plus the
incumbent's largest absolute row / bound violation. Writes JSON.

    OMP_NUM_THREADS=1 PYTHONPATH=src python tools/d048/polish_probe.py --out traces/bench/d048_polish.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import time
from pathlib import Path

import numpy as np

from itrea.analysis.check_solutions import check_vector, read_model
from probe_common import best_checked_row, load_rows, violations

NAME = "bts4-cta"
INST = Path("data/miplib-collection/inst") / f"{NAME}.mps.gz"
WARM = Path("datasets/d047_warm") / f"{NAME}__s3002.sol.json.gz"
CUDA_BEST = 762986.0           # cuOpt's incumbent value named in the spec


def fix_ints(h, idx, x):
    h.changeColsBounds(int(idx.size), idx, x[idx], x[idx])


def finish(h, M, hs, dt, extra=None):
    ms = h.getModelStatus()
    info = h.getInfo()
    feas = int(info.primal_solution_status) == int(hs.SolutionStatus.kSolutionStatusFeasible)
    out = dict(status=h.modelStatusToString(ms), seconds=round(dt, 3), iterations=int(info.simplex_iteration_count),
               ipm_iterations=int(info.ipm_iteration_count), primal_feasible_solution=bool(feas),
               objective=float(info.objective_function_value) if feas else None)
    if feas:
        x = np.asarray(h.getSolution().col_value, dtype=np.float64).copy()
        ck = check_vector(M, x, None)
        out["checked"] = dict(ok=bool(ck["ok"]), feasible=bool(ck["feasible"]), obj=float(ck["obj_recomputed"]),
                              worst_row_rel=float(ck["worst_row_rel"]), worst_bound=float(ck["worst_bound"]),
                              worst_int=float(ck["worst_int"]), reason=ck["reason"])
        out["checked_value"] = float(ck["obj_recomputed"]) if ck["feasible"] else None
    out.update(extra or {})
    return out


def new_h(hs, path, relax_opt):
    h = hs.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    if relax_opt:
        h.setOptionValue("solve_relaxation", True)
    if h.readModel(str(path)) == hs.HighsStatus.kError:
        raise IOError(path)
    return h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="traces/bench/d048_polish.json")
    ap.add_argument("--limit", type=float, default=300.0)
    a = ap.parse_args()
    import highspy as hs

    t0 = time.time()
    M = read_model(INST, "highs")
    rows = load_rows(WARM)
    k, x, ck0, seen = best_checked_row(M, rows)
    obj = float(M.c @ x)
    idx = np.flatnonzero(M.isint).astype(np.int32)
    rv, bv = violations(M, x)
    res = dict(instance=NAME, warm_file=str(WARM), n_rows_in_file=len(rows), best_checked_row=k, rows_better_but_failing_check=[[i, o] for i, o, ok in seen if not ok], n_ints=int(idx.size),
               n_cont=int(M.n - idx.size), cuopt_reference_value=CUDA_BEST,
               incumbent=dict(objective_c_x=obj, checked_ok=bool(ck0["ok"]), checked_feasible=bool(ck0["feasible"]),
                              checked_value=float(ck0["obj_recomputed"]), max_abs_row_violation=rv,
                              max_abs_bound_violation=bv, worst_row_rel=float(ck0["worst_row_rel"]),
                              n_viol_rows=int(ck0["n_viol_rows"]), reason=ck0["reason"]),
               hs_version=hs.Highs().version(), limit_s=a.limit, variants={})
    print("incumbent", res["incumbent"], flush=True)

    def dump():
        res["wall_s"] = round(time.time() - t0, 1)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))

    # (a) cold simplex
    h = new_h(hs, INST, False)
    h.changeColsIntegrality(int(idx.size), idx, [hs.HighsVarType.kContinuous] * int(idx.size))
    fix_ints(h, idx, x)
    h.setOptionValue("solver", "simplex")
    h.setOptionValue("time_limit", a.limit)
    t = time.perf_counter(); h.run(); dt = time.perf_counter() - t
    res["variants"]["a_cold_simplex"] = finish(h, M, hs, dt)
    print("a", res["variants"]["a_cold_simplex"], flush=True); dump()

    # (b) warm from the full relaxation's basis
    h = new_h(hs, INST, False)
    h.changeColsIntegrality(int(idx.size), idx, [hs.HighsVarType.kContinuous] * int(idx.size))
    h.setOptionValue("solver", "simplex")
    h.setOptionValue("time_limit", a.limit)
    t = time.perf_counter(); h.run(); dt_root = time.perf_counter() - t
    root = dict(status=h.modelStatusToString(h.getModelStatus()), seconds=round(dt_root, 3),
                iterations=int(h.getInfo().simplex_iteration_count), objective=float(h.getInfo().objective_function_value))
    basis = h.getBasis()
    fix_ints(h, idx, x)
    ok_basis = h.setBasis(basis)
    h.setOptionValue("time_limit", a.limit)
    t = time.perf_counter(); h.run(); dt = time.perf_counter() - t
    res["variants"]["b_warm_from_relaxation"] = finish(h, M, hs, dt, dict(
        relaxation=root, set_basis_ok=str(ok_basis), total_seconds_incl_relaxation=round(dt + dt_root, 3)))
    print("b", res["variants"]["b_warm_from_relaxation"], flush=True); dump()

    # (c) IPM
    h = new_h(hs, INST, False)
    h.changeColsIntegrality(int(idx.size), idx, [hs.HighsVarType.kContinuous] * int(idx.size))
    fix_ints(h, idx, x)
    h.setOptionValue("solver", "ipm")
    h.setOptionValue("run_crossover", "on")
    h.setOptionValue("time_limit", a.limit)
    t = time.perf_counter(); h.run(); dt = time.perf_counter() - t
    res["variants"]["c_ipm"] = finish(h, M, hs, dt)
    print("c", res["variants"]["c_ipm"], flush=True); dump()

    # (d) the worker's path: persistent MIP-with-relaxation model, priming solve at the 10 s cold limit, changeColsBounds again
    h = new_h(hs, INST, True)
    stages = []
    for stage, lim in (("priming_10s", 10.0), ("second_solve_same_row", a.limit)):
        fix_ints(h, idx, x)
        h.setOptionValue("time_limit", float(h.getRunTime()) + lim)
        t = time.perf_counter(); h.run(); dt = time.perf_counter() - t
        r = finish(h, M, hs, dt, dict(stage=stage, limit_s=lim))
        stages.append(r)
        print("d", r, flush=True)
        if h.getModelStatus() == hs.HighsModelStatus.kOptimal:
            break
    res["variants"]["d_worker_path"] = dict(stages=stages, **{k2: stages[-1][k2] for k2 in ("status", "seconds", "objective") if k2 in stages[-1]},
                                            checked_value=stages[-1].get("checked_value"),
                                            total_seconds=round(sum(s["seconds"] for s in stages), 3))
    dump()
    print("done", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
