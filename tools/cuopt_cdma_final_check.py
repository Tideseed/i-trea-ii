"""Is cuOpt 26.10's FINAL returned solution on MIPLIB cdma infeasible (not only callback incumbents), and does
presolve off + mip_integrality_tolerance 1e-9 avoid it? cuOpt alone, 5 threads, seed 3002, T s per variant; every
incumbent (GET callback) and the final vector are checked with D-037's checker (HiGHS reader, 1e-6).
    PYTHONPATH=src python tools/cuopt_cdma_final_check.py [--time 120]
"""
import argparse, json, time
import numpy as np
from itrea.analysis import check_solutions as C

INST = "data/miplib-collection/inst/cdma.mps.gz"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--time", type=float, default=120.0); a = ap.parse_args()
    from cuopt.linear_programming import ParseMps, Solve, SolverSettings
    from cuopt.linear_programming.internals import GetSolutionCallback
    m = C.read_model(INST, "highs")
    dm = ParseMps(INST); names = [str(n) for n in dm.get_variable_names()]; nm = C.NameMap(m, names)

    class Rec(GetSolutionCallback):
        def __init__(self, t0):
            super().__init__(); self.t0, self.x = t0, []
        def get_solution(self, solution, solution_cost, solution_bound, user_data):
            self.x.append((time.monotonic() - self.t0, float(np.asarray(solution_cost).ravel()[0]),
                           np.array(solution, dtype=np.float64, copy=True)))

    for tag, pre, itol in (("default", None, None), ("presolve0_int1e-9", 0, 1e-9)):
        s = SolverSettings()
        for k, v in (("time_limit", a.time), ("log_to_console", False), ("num_cpu_threads", 5), ("random_seed", 3002)):
            s.set_parameter(k, v)
        if pre is not None: s.set_parameter("presolve", pre)
        if itol is not None: s.set_parameter("mip_integrality_tolerance", itol)
        t0 = time.monotonic(); cb = Rec(t0); s.set_mip_callback(cb, None)
        sol = Solve(dm, s)
        xf = np.asarray(sol.get_primal_solution(), dtype=np.float64)
        rf = C.check_named(m, names, xf, float(sol.get_primal_objective()), C.TOL, nm)
        inc = [C.check_named(m, names, x, o, C.TOL, nm) for _, o, x in cb.x]
        ok = [r for r in inc if r.get("ok")]
        print(json.dumps(dict(variant=tag, status=int(sol.get_termination_status()), final_obj=float(sol.get_primal_objective()),
                              final_ok=bool(rf.get("ok")), final_reason=rf.get("reason"), final_viol_rows=rf.get("n_viol_rows"),
                              n_incumbents=len(inc), n_failed=len(inc) - len(ok),
                              best_ok=min((r["obj_recomputed"] for r in ok), default=None))), flush=True)


if __name__ == "__main__":
    main()
