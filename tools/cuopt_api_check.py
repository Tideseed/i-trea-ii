"""CPU-only check of the cuOpt Python API the harness uses (issue #31 step 2; no GPU, no solve, no lease needed).

Run it with the interpreter of the venv under test, from the repository root, and diff two versions' JSON:
    ~/venvs/itrea-cuopt2610/bin/python tools/cuopt_api_check.py --json /tmp/api-2610.json
    .venv/bin/python tools/cuopt_api_check.py --json /tmp/api-2608.json

Checks (exit 1 if any fails): the imports `cuopt_run.py` and `tools/cuopt_verify_mipstart.py` make; that every
parameter `cuopt_run.solver_params` sets (and the verify tool's extra ones) is accepted by `SolverSettings.set_parameter`
and reads back; the DataModel methods (names, sense, bounds, `set_initial_primal_solution`) on glass4 parsed on the CPU;
the Solution methods `cuopt_run` calls; the arity cuOpt's C++ side calls the Python callbacks with
(`callbacks_implems.hpp`). Records every solver parameter's default (the tolerances are what issue #36 asks for).
"""
from __future__ import annotations

import argparse
import inspect
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GLASS4 = ROOT / "data/miplib/inst/glass4.mps.gz"

# what the harness sets (cuopt_run.solver_params with gap_zero) and what the verify tool adds
PARAMS = dict(time_limit=3.0, log_to_console=False, num_cpu_threads=3, random_seed=0, mip_absolute_gap=0.0,
              mip_relative_gap=0.0, mip_heuristics_only=True, mip_determinism_mode=1)
SOLUTION_METHODS = ("get_error_status", "get_termination_status", "get_error_message", "get_milp_stats",
                    "get_primal_solution", "get_primal_objective")
DM_METHODS = ("get_variable_names", "get_sense", "get_variable_lower_bounds", "get_variable_upper_bounds",
              "set_initial_primal_solution")


def _callback_arity(site: Path) -> dict:
    """How many arguments cuOpt's C++ side passes to get_solution / set_solution (the "(OOOO)" format)."""
    out = {}
    for f in site.glob("libcuopt*/include/cuopt/**/callbacks_implems.hpp"):
        txt = f.read_text()
        for m in ("get_solution", "set_solution"):
            g = re.search(rf'"{m}",\s*"\((O+)\)"', txt)
            if g:
                out[m] = len(g.group(1))
        out["header"] = str(f.relative_to(site))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--json", type=Path, help="write the record here")
    a = ap.parse_args(argv)
    fails: list[str] = []
    rec: dict = {"python": sys.executable}

    import cuopt
    rec["cuopt"] = cuopt.__version__
    from itrea.solvers.cuopt_run import installed_metadata_version, version_matches
    rec["cuopt_metadata"] = installed_metadata_version()
    if not version_matches(rec["cuopt"], rec["cuopt_metadata"]):
        fails.append(f"cuopt.__version__ {rec['cuopt']} and the package metadata {rec['cuopt_metadata']} disagree")
    site = Path(cuopt.__file__).resolve().parents[1]
    gc = Path(cuopt.__file__).with_name("GIT_COMMIT")
    rec["cuopt_git_commit"] = gc.read_text().strip() if gc.exists() else None
    from importlib.metadata import PackageNotFoundError, version
    for p in ("libcuopt-cu13", "libcuopt-mathopt-cu13", "rmm-cu13", "cupy-cuda13x", "pyscipopt", "numpy"):
        try:
            rec.setdefault("packages", {})[p] = version(p)
        except PackageNotFoundError:
            rec.setdefault("packages", {})[p] = None

    try:
        from cuopt.linear_programming import ParseMps, Solve, SolverSettings  # noqa: F401
        from cuopt.linear_programming.internals import GetSolutionCallback, SetSolutionCallback  # noqa: F401
        import rmm.mr as mr  # noqa: F401
        assert hasattr(mr, "LimitingResourceAdaptor") and hasattr(mr, "StatisticsResourceAdaptor")
        rec["imports"] = "ok"
    except Exception as e:  # noqa: BLE001
        print(f"cuOpt {rec['cuopt']}: FAIL (imports: {type(e).__name__}: {e})")
        return 1

    s = SolverSettings()
    for k, v in PARAMS.items():
        try:
            s.set_parameter(k, v)
            got = s.get_parameter(k)
            if type(v)(got) != v:
                fails.append(f"parameter {k}: set {v!r}, read back {got!r}")
        except Exception as e:  # noqa: BLE001
            fails.append(f"parameter {k}: {type(e).__name__}: {e}")
    try:
        from cuopt.linear_programming.solver_settings.solver_settings import get_solver_parameter_names
        names = list(get_solver_parameter_names())
    except ImportError:                                  # 26.08: the constants module only
        from cuopt.linear_programming.solver import solver_parameters as sp
        names = sorted({getattr(sp, c) for c in dir(sp) if c.startswith("CUOPT_") and isinstance(getattr(sp, c), str)})
    fresh = SolverSettings()
    defaults = {}
    for n in sorted(names):
        try:
            defaults[n] = fresh.get_parameter(n)
        except Exception as e:  # noqa: BLE001
            defaults[n] = f"<{type(e).__name__}>"
    rec["parameter_defaults"] = defaults
    rec["tolerances"] = {k: v for k, v in defaults.items() if "tol" in k}

    if GLASS4.exists():
        dm = ParseMps(str(GLASS4))
        for m in DM_METHODS:
            if not callable(getattr(dm, m, None)):
                fails.append(f"DataModel.{m} missing")
        rec["glass4_n"] = len(dm.get_variable_names())
    else:
        rec["glass4_n"] = None
        fails.append(f"{GLASS4} not found (parse check skipped)")

    from cuopt.linear_programming.solution.solution import Solution
    for m in SOLUTION_METHODS:
        if not callable(getattr(Solution, m, None)):
            fails.append(f"Solution.{m} missing")
    rec["callback_arity"] = _callback_arity(site)
    for m in ("get_solution", "set_solution"):
        if rec["callback_arity"].get(m) != 4:
            fails.append(f"{m} is called with {rec['callback_arity'].get(m)} arguments, the harness expects 4")
    rec["set_mip_callback"] = str(inspect.signature(SolverSettings.set_mip_callback)) \
        if hasattr(SolverSettings, "set_mip_callback") else None
    if rec["set_mip_callback"] is None:
        fails.append("SolverSettings.set_mip_callback missing")

    rec["fails"] = fails
    out = json.dumps(rec, indent=1, sort_keys=True, default=str)
    if a.json:
        a.json.write_text(out + "\n")
    print(f"cuOpt {rec['cuopt']}: {'OK' if not fails else 'FAIL'} ({len(defaults)} parameters; "
          f"{len(fails)} failures)")
    for f in fails:
        print("  -", f)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
