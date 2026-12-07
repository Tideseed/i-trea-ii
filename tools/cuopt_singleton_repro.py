"""Minimal repro: a singleton row on a binary variable with a large coefficient.

    minimise  x            x binary
    s.t.      -a * x <= -7      (i.e. x >= 7/a, so integrality forces x = 1)

Expected for every a > 0: x = 1, objective 1. Prints what cuOpt and HiGHS return for a range of a.
Run: python repro_singleton_binary.py
"""
import os, sys, tempfile
import numpy as np

A_VALUES = [10.0, 1e3, 1e5, 2e5, 5e5, 7e5, 1e6, 1.2e6, 1e7, 1e9]


def mps(a: float) -> str:
    return f"""NAME          singleton
ROWS
 N  obj
 L  r1
COLUMNS
    MARKER                 'MARKER'                 'INTORG'
    x         obj       1.0          r1        {-a!r}
    MARKER                 'MARKER'                 'INTEND'
RHS
    rhs       r1        -7.0
BOUNDS
 UP bnd       x         1.0
ENDATA
"""


def run_cuopt(path, presolve=None, int_tol=None):
    from cuopt.linear_programming import ParseMps, Solve, SolverSettings
    dm = ParseMps(path)
    s = SolverSettings()
    s.set_parameter("time_limit", 10.0)
    s.set_parameter("log_to_console", False)
    if presolve is not None:
        s.set_parameter("presolve", presolve)
    if int_tol is not None:
        s.set_parameter("mip_integrality_tolerance", int_tol)
    sol = Solve(dm, s)
    x = list(np.asarray(sol.get_primal_solution()))
    return int(sol.get_termination_status()), float(sol.get_primal_objective()), x


def run_highs(path):
    import highspy
    h = highspy.Highs(); h.setOptionValue("output_flag", False); h.readModel(path); h.run()
    return h.modelStatusToString(h.getModelStatus()), h.getInfo().objective_function_value, list(h.getSolution().col_value)


if __name__ == "__main__":
    import cuopt
    print("cuopt", getattr(cuopt, "__version__", "?"))
    with tempfile.TemporaryDirectory() as d:
        w = os.path.join(d, "warmup.mps"); open(w, "w").write(mps(10.0))
        try:
            run_cuopt(w)            # first call creates the CUDA context; not reported
        except Exception:  # noqa: BLE001
            pass
        for a in A_VALUES:
            p = os.path.join(d, f"s_{a:g}.mps"); open(p, "w").write(mps(a))
            try:
                cu = run_cuopt(p)
            except Exception as e:  # noqa: BLE001
                cu = ("error", repr(e)[:120], None)
            try:
                hi = run_highs(p)
            except Exception as e:  # noqa: BLE001
                hi = ("error", repr(e)[:120], None)
            ok = bool(cu[2]) and abs(cu[2][0] - 1.0) < 1e-6
            print(f"a={a:>9g}  x>= {7/a:.3e}  cuOpt status={cu[0]} obj={cu[1]} x={cu[2]}  HiGHS {hi[0]} obj={hi[1]} x={hi[2]}  "
                  f"{'OK' if ok else 'WRONG (x must be 1)'}")
        print("\na = 1e6 (x >= 7e-6), cuOpt settings variants:")
        p = os.path.join(d, "s_1e6.mps"); open(p, "w").write(mps(1e6))
        for pre, itol in ((None, None), (1, None), (2, None), (0, None), (None, 1e-9), (1, 1e-9), (2, 1e-9), (0, 1e-9)):
            st, ob, x = run_cuopt(p, pre, itol)
            print(f"  presolve={'default' if pre is None else pre:<7} mip_integrality_tolerance={itol or 'default':<7} "
                  f"status={st} obj={ob} x={x}")
