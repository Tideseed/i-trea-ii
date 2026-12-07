"""NVIDIA cuOpt process (control arm and race partner): `python -m itrea.solvers.cuopt_run --instance P --seed S
--budget T --run-dir D [--mailbox M] [--run-id R] [--role-name N] [--no-barrier] [--sol-out F] [--cpu-threads N]
[--gpu-mem-gb G] [--mip-gap-zero] [--send] [--no-warmup] [--arm A]`.

cuOpt 26.08 (installed in this venv; `--cuopt-python` in the runner can point at another interpreter). cuOpt NEVER
receives solutions: registering a `SetSolutionCallback` disables cuOpt's presolve (optopt X1, and cuOpt's own
`set_mip_callback` documentation), which would turn the "as-shipped cuOpt" control (A2/A6) into something else. It
only reports incumbents, through a `GetSolutionCallback`: every one is recorded (vector + objective + bound), and with
--send also posted to the EA on cuOpt's OWN channels `to_ea_cuopt` (the vector, ORIGIN_SOLVER; cuOpt never sees an EA
vector, so there are no echoes) and `info_cuopt` (incumbent, bound, status) — the three-way arm A9 (D-015), where SCIP
writes `to_ea` / `info` beside it and the channels keep only their latest message. The runner passes --send only in
A9; the controls A2 and A6 never do.

Before the barrier (start-up, recorded, never on the clock):
- parse the instance (`ParseMps`, timed as `read_s`);
- set an RMM `StatisticsResourceAdaptor(LimitingResourceAdaptor(CudaMemoryResource(), --gpu-mem-gb))` as the current
  device resource: GPU memory is system RAM on GB10 and a systemd MemoryMax does not charge it (D-003), so this limit
  is cuOpt's only cap; the statistics layer gives the measured peak (`rmm_peak_bytes`) the run-set memory gate budgets;
- warm the CUDA context and cuOpt's kernels with a tiny synthetic knapsack solve (1 s limit) — the clock rule allows
  context creation and warm-up on a synthetic problem only. If the warm-up fails (for example the RMM limit is too
  small) the process exits 1 BEFORE reporting ready, so the runner sees a dead process, not a stuck barrier.
After the barrier: `Solve` with time_limit = remaining budget, num_cpu_threads = --cpu-threads, random_seed = seed,
and with --mip-gap-zero mip_absolute_gap = mip_relative_gap = 0 (GAMS's MIPfeas settings, arm A6m, D-020; otherwise
cuOpt's default gaps, relative 1e-4). Those parameters are recorded in the summary as `settings` (`solver_params`).
--cpu-threads has no upper limit: GAMS ran num_cpu_threads 24 on the 20-core GB10, and A6m does the same.

Measured 2026-10-06 (this venv, cuOpt 26.08.00, a 400-variable set-cover toy): cuOpt's MIP solve requests two fixed
2.4 GB device buffers (2,399,998,904 bytes each) whatever the instance size, so it needs more than about 4.8 GB under
any limit; with 0.5 GB or 4 GB it ends with error status 6 "Memory allocation failed" and termination status 0. It
also refuses `num_cpu_threads < 2` (error status 6). An error status is a failed run (exit 1, error and RMM statistics
in the summary). Incumbents its CPU feasibility jump reported through the callback before the failure are real
vectors and stay recorded (a crashed run is kept, truncated at the crash: D-002 §6); cuOpt's placeholder objective 0.0
on such statuses is never recorded (the optopt dano3_3 trap, 2026-09-23).

**Two-way arm A10 (D-041, `--receive offers`; control A10o: `--receive inert`).** cuOpt 26.10 keeps presolve on with a
`SetSolutionCallback` (NVIDIA/cuopt PR #2098), so A10 registers one. The EA posts its own improvements on `to_cuopt`
(latest message wins). `OfferBox` (pure, tested without cuOpt) polls that channel whenever cuOpt calls either callback,
checks every offer with D-037's exact checker on the model read before the barrier (bounds, integrality, rows at 1e-6,
the recomputed objective) and drops a failing one (`offer_drop`); in the SET callback it writes a checked offer into
cuOpt's buffer only if it beats cuOpt's incumbent (`set_call` offered=True; `inert` never writes). Every GET incumbent
equal to an offered vector is logged as `echo` (attribution). cuOpt polls SET callbacks only when its GPU population
records a new best (AGENTS.md), so an offer can wait; nothing restarts cuOpt (slice 6, only if D-041's M3 fires).

Stop file / SIGTERM: cuOpt has no interrupt API; both are checked only when an incumbent arrives (control plane), and
otherwise the time limit ends the solve. The runner's grace period and exit-code check cover the rest.

Adapted in part from berkorbay/optopt@2a3348c0a102, MIT (`src/optopt/solvers/cuopt.py`: status table, the placeholder
objective rule).
"""
from __future__ import annotations

import re
import tempfile
import time
from pathlib import Path

import numpy as np

from itrea.solvers.common import (ORIGIN_EA_ECHO, ORIGIN_SOLVER, BadArguments, base_parser, finite_or_none, improves, mem_available_gb,
                                  run_main, validate_common, versions)

MODULE = "itrea.solvers.cuopt_run"

# cuOpt 26.08 MILPTerminationStatus (optopt, verified 2026-09-23)
STATUS = {0: "NoTermination", 1: "Optimal", 2: "Infeasible", 3: "Unbounded", 5: "TimeLimit(no solution)",
          8: "FeasibleFound", 11: "UnboundedOrInfeasible"}
_EXIT = {"Optimal": "optimal", "FeasibleFound": "budget", "TimeLimit(no solution)": "budget",
         "Infeasible": "infeasible", "Unbounded": "unbounded", "UnboundedOrInfeasible": "infeasible_or_unbounded"}


class CuoptError(RuntimeError):
    """cuOpt returned an error status. `summary` carries what the run record needs (status, RMM statistics)."""

    def __init__(self, msg: str, summary: dict):
        super().__init__(msg)
        self.summary = summary


def build_parser():
    ap = base_parser(f"python -m {MODULE}", "NVIDIA cuOpt process (incumbents only; never receives)", "cuopt",
                     exchange=False)
    ap.add_argument("--cpu-threads", type=int, default=3, help="cuOpt num_cpu_threads (>= 2; partner footprint)")
    ap.add_argument("--gpu-mem-gb", type=float, default=4.0, help="RMM LimitingResourceAdaptor limit (GB)")
    ap.add_argument("--mip-gap-zero", action="store_true",
                    help="mip_absolute_gap = mip_relative_gap = 0, as GAMS ran cuOpt for MIPfeas (arm A6m, D-020); "
                         "default: cuOpt's own gaps")
    ap.add_argument("--send", action="store_true",
                    help="post every new incumbent (and bound) to the EA on to_ea_cuopt / info_cuopt (arm A9)")
    ap.add_argument("--receive", choices=("off", "offers", "inert"), default="off",
                    help="D-041: register a SetSolutionCallback fed from the EA's to_cuopt offers (offers), or one that "
                         "never writes (inert, control A10o); needs --send")
    ap.add_argument("--no-warmup", action="store_true", help="skip the synthetic warm-up solve (tests only)")
    ap.add_argument("--expect-cuopt", default=None, metavar="YY.MM",
                    help="refuse to run unless the installed cuOpt is this version (the job's `cuopt` field, D-034)")
    return ap


def _major_minor(v) -> tuple[int, int] | None:
    m = re.match(r"(\d+)\.(\d+)(?!\d)", str(v))
    return (int(m.group(1)), int(m.group(2))) if m else None


def version_matches(installed, expected) -> bool:
    """Major and minor as integers: "26.10.00" / "26.10.0" / "26.10.0a294" match "26.10"; "26.08.00", "26.1a0", "2610" and
    malformed strings do not (never raises)."""
    a, b = _major_minor(installed), _major_minor(expected)
    return a is not None and a == b


def is_release(v) -> bool:
    """A released version string, digits and dots only ("26.10.0", "26.10.00"); a nightly / pre-release
    ("26.10.0a294.post261013051018", "26.10.0rc1") is not (D-034: "no nightly")."""
    return re.fullmatch(r"\d+\.\d+\.\d+", str(v)) is not None


def expected_release(installed, expected) -> bool:
    """The job's `cuopt` (YY.MM) holds for this installed version: same major.minor and a release (D-034)."""
    return version_matches(installed, expected) and is_release(installed)


def installed_metadata_version() -> str | None:
    """The installed cuOpt distribution's version (cuopt-cu13, else cuopt-cu12), from its metadata: no import, no CUDA."""
    from importlib import metadata
    for d in ("cuopt-cu13", "cuopt-cu12"):
        try:
            return metadata.version(d)
        except metadata.PackageNotFoundError:
            pass
    return None


def validate(args) -> None:
    validate_common(args, exchange=False)
    if args.cpu_threads < 2:
        raise BadArguments("--cpu-threads must be >= 2 (cuOpt 26.08 refuses fewer: error status 6)")
    if not (args.gpu_mem_gb > 0):
        raise BadArguments("--gpu-mem-gb must be positive")
    if args.send and args.mailbox is None:
        raise BadArguments("--send needs --mailbox")
    if args.receive != "off" and not args.send:
        raise BadArguments("--receive needs --send (A10 is two-way: the EA's reference is cuOpt's incumbent)")
    if args.seed < 0:
        raise BadArguments("--seed must be >= 0")


def _rmm_setup(limit_gb: float):
    import rmm.mr as mr
    lim = mr.LimitingResourceAdaptor(mr.CudaMemoryResource(), int(limit_gb * 1024**3))
    stats = mr.StatisticsResourceAdaptor(lim)
    mr.set_current_device_resource(stats)
    return lim, stats


def _rmm_stats(lim, stats) -> dict:
    out = {"rmm_limit_bytes": int(lim.get_allocation_limit())}
    try:
        c = stats.allocation_counts
        out.update(rmm_peak_bytes=int(c.peak_bytes), rmm_total_bytes=int(c.total_bytes),
                   rmm_current_bytes=int(c.current_bytes), rmm_peak_count=int(c.peak_count))
    except Exception as e:  # noqa: BLE001 — statistics are a side product
        out["rmm_stats_error"] = f"{type(e).__name__}: {e}"[:200]
    return out


def solver_params(time_limit: float, threads: int, seed: int, gap_zero: bool = False) -> dict:
    """cuOpt's parameters for one solve (the summary records them as `settings`); every other parameter keeps cuOpt's
    default. gap_zero: GAMS's mip_absolute_gap = mip_relative_gap = 0 (D-020)."""
    d = dict(time_limit=float(time_limit), log_to_console=False, num_cpu_threads=int(threads), random_seed=int(seed))
    if gap_zero:
        d.update(mip_absolute_gap=0.0, mip_relative_gap=0.0)
    return d


def _settings(params: dict):
    from cuopt.linear_programming import SolverSettings
    s = SolverSettings()
    for k, v in params.items():
        s.set_parameter(k, v)
    return s


def _warmup(threads: int, seed: int) -> dict:
    """A tiny synthetic knapsack solve: CUDA context, cuOpt's kernels and handles before the clock."""
    from cuopt.linear_programming import ParseMps, Solve

    from itrea.benchmarks.toy import knapsack, write_mps
    with tempfile.TemporaryDirectory(prefix="itrea-cuopt-warm-") as td:
        p = write_mps(knapsack(12, seed=0), Path(td) / "warm.mps")
        dm = ParseMps(str(p))
        sol = Solve(dm, _settings(solver_params(1.0, threads, seed)))
    err = int(sol.get_error_status())
    st = int(sol.get_termination_status())
    return dict(error_status=err, error_message=str(sol.get_error_message()) if err else "",
                termination=STATUS.get(st, str(st)))


class OfferBox:
    """D-041: the EA's offers to cuOpt, independent of cuOpt (tests drive it with a fake channel and checker).
    `poll()` takes the newest message from `channel`, maps it to cuOpt's order with `to_local`, checks it with
    `check(x, obj) -> (ok, reason)` and keeps it as the pending offer; `take(best_obj, sense)` returns the pending offer
    if it strictly improves on cuOpt's best and marks it consumed; `echo_of(x)` returns the seq of an offered vector
    equal to x. `log(kind, **kw)` records every step."""

    def __init__(self, channel, to_local, check, log, mode: str = "offers"):
        import threading
        self.channel, self.to_local, self.check, self.log, self.mode = channel, to_local, check, log, mode
        self.pending = None                          # (seq, x, obj, hash)
        self.offered: dict[bytes, int] = {}          # vector hash -> seq, of every offer written into cuOpt
        self.offered_obj: dict[int, float] = {}      # seq -> objective (the weaker echo match, review D3)
        self.n = dict(received=0, dropped=0, written=0, write_errors=0, set_calls=0, echoes=0)
        self.lock = threading.Lock()                 # GET and SET may come on different cuOpt threads (review D5)

    def poll(self) -> None:
        from itrea.solvers.common import vector_hash
        with self.lock:
            msg = self.channel.poll()
            if msg is None:
                return
            x = np.asarray(self.to_local(np.asarray(msg.X[0], dtype=np.float64)), dtype=np.float64)
            obj = float(msg.obj[0])
            h = vector_hash(x)
            self.n["received"] += 1
            age = None                               # Message.t is monotonic (mailbox.py), like this clock (review N1)
            try:
                age = round(time.monotonic() - float(msg.t), 6) if getattr(msg, "t", None) is not None else None
            except (TypeError, ValueError):
                age = None
            tc = time.perf_counter()
            ok, why = self.check(x, obj)
            check_s = round(time.perf_counter() - tc, 6)
            self.log("offer_recv", seq=int(msg.seq), obj=obj, hash=h.hex()[:16], age_s=age, check_s=check_s)
            if not ok:
                self.n["dropped"] += 1
                self.log("offer_drop", seq=int(msg.seq), reason=str(why)[:200])
                return
            self.pending = (int(msg.seq), x, obj, h)

    def take(self, best_obj, sense: int):
        """The pending offer if it beats cuOpt's best (NOT yet committed: call `commit` after the write succeeded,
        `failed` if it raised — review S5)."""
        with self.lock:
            self.n["set_calls"] += 1
            p = self.pending
            if p is None or self.mode != "offers" or not improves(p[2], best_obj, sense):
                self.log("set_call", offered=False, seq=None if p is None else p[0])
                return None
            return p

    def commit(self, p) -> None:
        with self.lock:
            if self.pending is p:
                self.pending = None
            self.offered[p[3]] = p[0]
            self.offered_obj[p[0]] = p[2]
            self.n["written"] += 1
            self.log("set_call", offered=True, seq=p[0], obj=p[2])

    def failed(self, p, err: str) -> None:
        """The write raised: the offer stays pending (retried at the next SET call) unless it failed twice (N5)."""
        with self.lock:
            self.n["write_errors"] += 1
            retry = self.n["write_errors"] < 2 and self.pending is p
            if not retry and self.pending is p:
                self.pending = None
            self.log("offer_write_error", seq=p[0], retry=retry, reason=str(err)[:200])

    def echo_of(self, x, obj=None) -> int | None:
        """The seq of an offer written into cuOpt that this incumbent equals, by vector hash only (an exact echo).
        `obj_match(obj)` is the weaker, logged-only match (review D3 / N2): it never relabels cuOpt's own find."""
        from itrea.solvers.common import vector_hash
        with self.lock:
            seq = self.offered.get(vector_hash(np.asarray(x, dtype=np.float64)))
            if seq is not None:
                self.n["echoes"] += 1
            return seq

    def obj_match(self, obj) -> int | None:
        with self.lock:
            for s, o in self.offered_obj.items():
                if abs(o - float(obj)) <= 1e-9 * max(1.0, abs(o)):
                    return s
            return None


def body(proc):
    args = proc.args
    if args.expect_cuopt:                            # D-034: before any CUDA work, from the package metadata
        have = installed_metadata_version()
        if have is None or not expected_release(have, args.expect_cuopt):
            raise BadArguments(f"installed cuOpt {have} is not the job's {args.expect_cuopt} release (D-034); run the pool "
                               f"with the interpreter of a cuOpt {args.expect_cuopt} environment")
    proc.timing["mem_available_gb_before_cuda"] = mem_available_gb()
    tc = time.monotonic()
    lim, stats = _rmm_setup(args.gpu_mem_gb)
    import cuopt
    if args.expect_cuopt and not expected_release(cuopt.__version__, args.expect_cuopt):
        raise BadArguments(f"imported cuOpt {cuopt.__version__} is not the job's {args.expect_cuopt} release (D-034)")
    proc.trace.set(versions=versions(cuopt=cuopt.__version__))      # at once: a failure later still records it
    from cuopt.linear_programming import ParseMps, Solve
    from cuopt.linear_programming.internals import GetSolutionCallback
    if args.receive != "off":
        from cuopt.linear_programming.internals import SetSolutionCallback
    proc.timing["import_rmm_s"] = time.monotonic() - tc
    from itrea.paths import resolve
    tr0 = time.monotonic()
    dm = ParseMps(str(resolve(args.instance)))
    proc.timing["read_s"] = time.monotonic() - tr0
    names = [str(nm) for nm in dm.get_variable_names()]
    sense = -1 if dm.get_sense() else 1
    proc.set_names(names, sense)
    n = len(names)
    if args.send:
        proc.map_order()
    proc.trace.set(versions=versions(cuopt=cuopt.__version__), n=n, sense=sense, cpu_threads=args.cpu_threads,
                   gpu_mem_gb=args.gpu_mem_gb, mip_gap_zero=bool(args.mip_gap_zero))
    if not args.no_warmup:
        tw = time.monotonic()
        w = _warmup(args.cpu_threads, args.seed)
        proc.timing["warmup_s"] = time.monotonic() - tw
        proc.trace.set(warmup=w)
        if w["error_status"]:
            raise CuoptError(f"cuOpt warm-up failed before the barrier: error {w['error_status']} "
                             f"{w['error_message']}", dict(error_status=w["error_status"], status="warmup_failed",
                                                          **_rmm_stats(lim, stats)))
    proc.timing["mem_available_gb_after_cuda"] = mem_available_gb()
    proc.trace.set(rmm_after_warmup=_rmm_stats(lim, stats))
    box = None
    if args.receive != "off":                        # D-041: the checker's model, read before the barrier
        from itrea.analysis.check_solutions import NameMap as CheckMap, check_vector, read_model
        tm = time.monotonic()
        model = read_model(str(resolve(args.instance)), "highs")
        cmap = CheckMap(model, names)
        proc.timing["offer_model_read_s"] = time.monotonic() - tm

        def _check(x, obj):
            v = check_vector(model, cmap.to_model(x), obj, unknown_vars=int(cmap.unknown.size),
                             missing_vars=int(cmap.missing))
            return bool(v.get("ok")), v.get("reason") or ("ok" if v.get("ok") else "not ok")

        box = OfferBox(proc.mailbox.to_cuopt, proc.namemap.to_local, _check,
                       lambda kind, **kw: proc.trace.event(kind, **kw), mode=args.receive)

    class Recorder(GetSolutionCallback):
        """Every incumbent cuOpt reports: recorded, and posted with --send. Runs in cuOpt's thread (GIL held)."""

        def __init__(self):
            super().__init__()
            self.calls = 0
            self.errors = 0
            self.last_bound = None

        def get_solution(self, solution, solution_cost, solution_bound, user_data):
            try:
                self._on(solution, solution_cost, solution_bound)
            except Exception as e:  # noqa: BLE001 — never raise into cuOpt
                self.errors += 1
                proc.trace.event("note", msg=f"callback error: {type(e).__name__}: {e}"[:500])

        def _on(self, solution, solution_cost, solution_bound):
            self.calls += 1
            obj = finite_or_none(np.asarray(solution_cost).ravel()[0])
            bound = finite_or_none(np.asarray(solution_bound).ravel()[0])
            if bound is not None and bound != self.last_bound:
                self.last_bound = bound
                proc.trace.event("bound", bound=bound)
            if obj is None:
                return
            x = np.array(np.asarray(solution).ravel()[:n], dtype=np.float64, copy=True)
            if x.size != n or not improves(obj, proc.best_obj, sense):
                return
            seq_e = seq_o = None
            if box is not None:
                try:
                    seq_e = box.echo_of(x)
                    seq_o = None if seq_e is not None else box.obj_match(obj)
                except Exception as e:  # noqa: BLE001
                    proc.trace.event("note", msg=f"echo check error: {type(e).__name__}: {e}"[:300])
                if seq_o is not None:                # same objective as a written offer, different vector: logged only
                    proc.trace.event("echo_obj_match", seq=int(seq_o), obj=obj)
            # D-041 (review D1): an injected vector coming back is an "echo", not one of cuOpt's own finds
            proc.record_incumbent(obj, x, "echo" if seq_e is not None else "self", bound=bound,
                                  **({"echo_of": int(seq_e)} if seq_e is not None else {}))
            if args.send:
                tp = time.perf_counter()
                xc = proc.namemap.to_canonical(x)
                org = ORIGIN_EA_ECHO if seq_e is not None else ORIGIN_SOLVER     # review D2
                seq = proc.mailbox.to_ea_cuopt.post(xc[None, :], np.array([obj]),
                                                    origin=np.array([org], dtype=np.int64))
                proc.mailbox.info_cuopt.post(incumbent=obj, dual_bound=bound, status="solving", solver="cuopt")
                proc.stats.add("posts_out")
                proc.stats.add("rows_out")
                proc.stats.add("info_posts")
                proc.stats.bytes_out += int(xc.nbytes + 8)
                proc.stats.seconds += time.perf_counter() - tp
                proc.trace.event("send", seq=seq, k=1, best_obj=obj, echo=int(seq_e is not None))
            if box is not None:                      # after the post (review S4): offers never delay cuOpt's own
                try:
                    box.poll()
                except Exception as e:  # noqa: BLE001
                    proc.trace.event("note", msg=f"offer poll error: {type(e).__name__}: {e}"[:300])
            if proc.should_stop():
                proc.trace.event("note", msg="stop requested; cuOpt has no interrupt API, running to its time limit")

    t0 = proc.barrier()
    if proc.should_stop():
        return "stop", dict(status="not started", **_rmm_stats(lim, stats))
    limit = max(0.001, proc.remaining())
    params = solver_params(limit, args.cpu_threads, args.seed, args.mip_gap_zero)
    proc.trace.set(settings=params)
    s = _settings(params)
    cb = Recorder()
    s.set_mip_callback(cb, None)                     # GetSolutionCallback; A10 / A10o add a SetSolutionCallback

    class Offer(SetSolutionCallback if box is not None else object):
        """D-041: cuOpt asks for a solution (only when its GPU population records a new best); never raise into it."""

        def set_solution(self, solution, solution_cost, solution_bound, user_data):
            got = None
            try:
                box.poll()
                got = box.take(proc.best_obj, sense)
                if got is not None:
                    solution[:] = got[1]
                    solution_cost[0] = got[2]
                    box.commit(got)
            except Exception as e:  # noqa: BLE001
                if got is not None:
                    box.failed(got, f"{type(e).__name__}: {e}")
                proc.trace.event("note", msg=f"set callback error: {type(e).__name__}: {e}"[:500])

    if box is not None:
        set_cb = Offer()
        s.set_mip_callback(set_cb, None)
    proc.timing.update(time_limit_s=limit, optimize_at_s=time.monotonic() - t0)
    sol = Solve(dm, s)
    t_end = time.monotonic() - t0
    err = int(sol.get_error_status())
    st = int(sol.get_termination_status())
    status = STATUS.get(st, str(st))
    rs = _rmm_stats(lim, stats)
    if err:
        raise CuoptError(f"cuOpt error status {err}: {sol.get_error_message()}",
                         dict(error_status=err, status=status, wall_s=round(t_end, 6), **rs))
    ms = sol.get_milp_stats() or {}
    if status in ("Optimal", "FeasibleFound"):       # only these statuses carry a solution
        fo = finite_or_none(sol.get_primal_objective())
        if fo is not None and improves(fo, proc.best_obj, sense):
            proc.record_incumbent(fo, np.asarray(sol.get_primal_solution(), dtype=np.float64), "self", t=t_end,
                                  late=True)
    reason = _EXIT.get(status, status)
    if proc.sigterm:
        reason = "sigterm"
    if args.send:                                    # final status and bound, as scip_run / highs_run do
        proc.mailbox.info_cuopt.post(incumbent=proc.best_obj, dual_bound=finite_or_none(ms.get("solution_bound")),
                                     status=status, solver="cuopt")
        proc.stats.add("info_posts")
    return reason, dict(status=status, termination_status=st, wall_s=round(t_end, 6),
                        overrun_s=round(max(0.0, t_end - args.budget), 6),
                        final_dual=finite_or_none(ms.get("solution_bound")), nodes=ms.get("num_nodes"),
                        lp_iterations=ms.get("num_simplex_iterations"), presolve_s=ms.get("presolve_time"),
                        max_constraint_violation=ms.get("max_constraint_violation"),
                        callbacks=dict(calls=cb.calls, errors=cb.errors),
                        **({"offers": dict(box.n, mode=args.receive)} if box is not None else {}), **rs)


def main(argv=None) -> int:
    return run_main(argv, build_parser(), validate, body, "cuopt", MODULE)


if __name__ == "__main__":
    raise SystemExit(main())
