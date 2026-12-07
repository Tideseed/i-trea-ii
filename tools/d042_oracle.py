"""D-042 stage 2 (oracle, revised 2026-11-25 after stage 3): can a STALLED cuOpt use a much better solution handed to
it as a MIP start? (The SET callback cannot: it is asked only when cuOpt's own search improves; stage 3.)

Per instance, one process (one CUDA context), cuOpt 26.10, 5 threads, seed 3002, T s each:
  noop  — no start                           (cuOpt alone, same tool: the control)
  mid   — start = MIPLIB solution file 1     (better than cuOpt's stalled best on all six; not the best known)
  best  — start = the best MIPLIB solution file that passes the checker
Every start vector is checked with D-037's checker (HiGHS reader, 1e-6) first; a failing vector is refused.
Reading rule (fixed before the runs, D-042 § 8 addendum 2): intake = the start objective is reported back by the
callback; lift = the `mid` run ends strictly better than the mid start (cuOpt builds on it). The line "feed a stalled
cuOpt by restart" stays open if intake on >= 4 of 6 and lift on >= 2 of the 5 instances where mid is not optimal-known
(else it closes: no form of I-TREA II can help a stalled cuOpt by handing it solutions).

    PYTHONPATH=src python tools/d042_oracle.py <instance.mps.gz> <sol_dir> <out.jsonl> [--time 120]
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np


def read_sol(p: Path) -> tuple[dict, float | None]:
    d, obj = {}, None
    for ln in gzip.open(p, "rt"):
        s = ln.split()
        if not s:
            continue
        if s[0] == "=obj=":
            obj = float(s[1])
        elif not s[0].startswith(("#", "=")) and len(s) >= 2:
            try:
                d[s[0]] = float(s[1])
            except ValueError:          # header lines such as "objective value: …"
                if s[0].lower() == "objective" and len(s) >= 3:
                    obj = float(s[2])
    return d, obj


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("instance")
    ap.add_argument("sol_dir")
    ap.add_argument("out")
    ap.add_argument("--time", type=float, default=120.0)
    ap.add_argument("--threads", type=int, default=5)
    ap.add_argument("--seed", type=int, default=3002)
    ap.add_argument("--rmm-gb", type=float, default=24.0)
    a = ap.parse_args(argv)
    from itrea.analysis.check_solutions import check_vector, read_model
    m = read_model(a.instance, "highs")
    files = sorted(Path(a.sol_dir).glob("*.sol.gz"), key=lambda p: int(p.name.split(".")[0]))
    checked = []
    for p in files:
        d, _ = read_sol(p)
        x = np.array([float(d.get(nm, 0.0)) for nm in m.names])
        obj = float(m.c @ x + m.offset)
        v = check_vector(m, x, obj)
        checked.append(dict(file=p.name, obj=obj, ok=bool(v.get("ok")), reason=v.get("reason"), x=x))
    # mid = file 1 (as registered); best = the best CHECKED file (MIPLIB 2017 MPS files minimise)
    sols = dict(mid=checked[0], best=min((c for c in checked if c["ok"]), key=lambda c: c["obj"]))
    out = open(a.out, "a")
    import rmm.mr as mr
    lim = mr.LimitingResourceAdaptor(mr.CudaMemoryResource(), int(a.rmm_gb * 1024**3))
    mr.set_current_device_resource(lim)
    from cuopt.linear_programming import ParseMps, Solve, SolverSettings
    from cuopt.linear_programming.internals import GetSolutionCallback
    dm = ParseMps(a.instance)
    names = [str(n) for n in dm.get_variable_names()]
    pos = {nm: j for j, nm in enumerate(m.names)}

    class Rec(GetSolutionCallback):
        def __init__(self, t0):
            super().__init__()
            self.t0, self.hits = t0, []

        def get_solution(self, solution, solution_cost, solution_bound, user_data):
            self.hits.append((round(time.monotonic() - self.t0, 3), float(np.asarray(solution_cost).ravel()[0])))

    for tag in ("noop", "mid", "best"):
        rec = dict(instance=Path(a.instance).name.split(".")[0], tag=tag, time=a.time, seed=a.seed)
        if tag != "noop":
            s_ = sols[tag]
            rec.update(start_file=s_["file"], start_obj=s_["obj"], start_ok=s_["ok"], start_reason=s_["reason"])
            if not s_["ok"]:
                print(json.dumps(rec | dict(refused=True)), file=out, flush=True)
                continue
            dm.set_initial_primal_solution(np.array([s_["x"][pos[nm]] for nm in names], dtype=np.float64))
        else:
            dm.set_initial_primal_solution(np.array([], dtype=np.float64))
        st = SolverSettings()
        for k, v in (("time_limit", a.time), ("log_to_console", False), ("num_cpu_threads", a.threads),
                     ("random_seed", a.seed), ("mip_absolute_gap", 0.0), ("mip_relative_gap", 0.0)):
            st.set_parameter(k, v)
        t0 = time.monotonic()
        cb = Rec(t0)
        st.set_mip_callback(cb, None)
        try:
            sol = Solve(dm, st)
            err = int(sol.get_error_status())
            rec.update(error_status=err, final=None if err else float(sol.get_primal_objective()))
        except Exception as e:  # noqa: BLE001
            rec.update(exception=repr(e)[:300], final=None)
        rec.update(wall_s=round(time.monotonic() - t0, 2), n_cb=len(cb.hits), first_cb=cb.hits[:3],
                   last_cb=cb.hits[-1] if cb.hits else None)
        if tag != "noop":
            so = rec["start_obj"]
            rec["intake"] = any(abs(o - so) <= 1e-6 * max(1.0, abs(so)) for _, o in cb.hits) or (
                rec.get("final") is not None and rec["final"] <= so + 1e-6 * max(1.0, abs(so)))
            rec["lift"] = rec.get("final") is not None and rec["final"] < so - 1e-6 * max(1.0, abs(so))
        print(json.dumps(rec), file=out, flush=True)
        print(json.dumps({k: rec[k] for k in rec if k not in ("first_cb",)}), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
