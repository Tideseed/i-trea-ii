"""The neighbourhood sub-MIP worker (`repair.submip: on`, D-048 "Search phase", item N, phase B): a HiGHS MIP worker
process fixes most integers at the EA's incumbent, frees a chosen set F of integers plus every continuous variable,
adds the cutoff row and searches that restricted model exactly for at most T seconds.

Why. The EA's moves are a 4-gene disturbance and single-variable feasibility-jump steps; on the stalled instances of
D-048 no child lane ends feasible below the cutoff (C1–C3). Inside F the sub-MIP makes coordinated multi-integer moves.
The offline probe (`tools/d048/submip_probe.py`, phase A) built the same neighbourhoods; this module is its worker.

A request = the incumbent's full vector (float64, model order), a neighbourhood spec, and an auxiliary vector (the root
LP point for N1, the partner for N2, else None). The worker, on one persistent `highspy.Highs` (output off, 1 thread,
MIP, presolve at its default):
  1. builds F over the integer columns (spec "kind"):
       N1 RINS: integers where the incumbent differs from the rounded root-LP point (the engine sends N1 only with one);
       N2 agreement: integers where the incumbent differs from the partner, padded with N3 up to the target share;
       N3 row block: integers of rows grown breadth-first from a random row (rows linked by shared integers, at most
          BFS_FANOUT new rows per integer column) until |F| reaches share * #integers;
       N4 local branching: every integer free plus sum |x_j - inc_j| <= k over the binaries;
  2. fixes the integers outside F at the incumbent (rounded, clipped), adds the cutoff row
       sense * c.x <= inc_key - sense * offset - REL * max(1, |inc_key|)      (inc_key = sense * (c.x_inc + offset))
     and, for N4, the local-branching row; gives the incumbent as MIP start (`setSolution`; under the cutoff it is not
     feasible, so any point HiGHS returns is better than it);
  3. `time_limit = min(T, deadline - now)` (for a MIP run HiGHS applies it per run, unlike the LP decode's LP runs:
     measured with highspy 1.15.1 on nag, three 2 s runs of one object took 2.0 s each), random_seed = the
     spec's seed; `run()`; no solve starts at or after the deadline (status "after_deadline");
  4. restores the integer bounds and deletes the added rows, so the model is the instance again after every request;
  5. replies: HiGHS's model status, wall / CPU seconds, nodes, |F|, whether a primal-feasible point exists and that
     point (integers rounded when within INT_TOL, clipped to the bounds) with HiGHS's objective.
The worker never judges a point: the EA checks it in float64 (`better` in its trace event).

The planner (`Planner`, used by the engine and by `tools/d048/submip_only.py`, so both arms run one policy): round
robin over N1, N2, N3, N4 (a kind that cannot run is skipped: N1 without a root-LP point, N2 without a partner, N4
without binaries; N3 can always run, so the round robin never spins). N4 alternates k = 10 and 20. N1 and N4 (per k)
are deterministic for one incumbent: once one has been answered it is not sent again until the incumbent changes
(`recenter`) — whatever its reply (a point the EA does not take would repeat). An N2 / N3 solve that left every
integer free and proved "no better point" (HiGHS "Infeasible": the whole model under the cutoff) ends the search
for that incumbent: `next` returns None until the incumbent changes.
The target share of free integers (N2's padding, N3) starts at `submip_free_share`, is multiplied by
SHARE_UP after an N2 / N3 solve that proved "no better point" (HiGHS "Infeasible") in under T / 4 and divided by
SHARE_UP after an N2 / N3 time-out without a point; it stays in [SHARE_MIN, 1].

The process side (`SubMIPWorker`) is `ea.lp_decode.LPDecoder`'s (spawned, "ready" after the read and the model digest
check, one request outstanding, poll() never waits for an answer, a failure never waits, stop() joins after the clock);
the worker is niced by NICE over the EA host, inherits the EA's cores, and runs with OMP/OPENBLAS/MKL_NUM_THREADS=1 and
CUDA_VISIBLE_DEVICES="". highspy is imported inside the worker.
"""
from __future__ import annotations

import math
import multiprocessing as mp
import os
import time
import traceback

import numpy as np
import scipy.sparse as sps

from itrea.ea import lp_decode as lpdec

REL = 1e-6                    # the cutoff's relative margin, and "better" (D-048: 1e-6 relative)
INT_TOL = 1e-6                # integers of a returned point within this of an integer are rounded
NICE = 10                     # os.nice of the worker over the EA host (the decode worker's default)
SHARE_UP = 1.5                # target-share adaptation factor
SHARE_MIN = 0.005             # the share never falls below this (and F always holds at least one integer)
BFS_FANOUT = 50               # N3: new rows queued per integer column at most (the probe's value)
LB_KS = (10, 20)              # N4: local-branching radii, alternated
KINDS = ("N1", "N2", "N3", "N4")
NBH_CODES = {"N1": 1, "N2a": 2, "N2b": 3, "N3": 4, "N4": 5}   # genealogy lpd_src = -(1 + code) for a sub-MIP copy
_THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")


def constants() -> dict:
    return dict(rel=REL, int_tol=INT_TOL, nice=NICE, share_up=SHARE_UP, share_min=SHARE_MIN, bfs_fanout=BFS_FANOUT,
                lb_ks=list(LB_KS))


def nbh_label(spec: dict) -> str:
    """N1 / N2a / N2b / N3 / N4: the counter and event label of a spec (N2's partner kind a / b)."""
    k = spec["kind"]
    return f"N2{spec.get('partner', 'a')}" if k == "N2" else k


# ------------------------------------------------------------------------------------------------- the planner
class Planner:
    """Round robin over the neighbourhoods with the share adaptation (module docstring). Pure host state, no draw:
    the N3 seed is the request counter (+ 1,000,000 x seed_offset; offset 0 = the phase-B seeds, D-048 phase C)."""

    def __init__(self, time_limit: float, share: float, has_binaries: bool, seed_offset: int = 0,
                 n2_slices: int = 1):
        self.T = float(time_limit)
        self.seed_offset = int(seed_offset)
        self.n2_slices = int(n2_slices)              # D-050: an N2 request runs as this many re-seeded tries of T/slices
        self.share = float(share)
        self.has_binaries = bool(has_binaries)
        self.pos = 0
        self.lb_turn = 0
        self.n = 0
        self.tried: set[tuple] = set()               # deterministic specs that ended without a point (this incumbent)
        self.inc_key: float | None = None
        self.share_log: list[tuple[int, float]] = []

    def recenter(self, inc_key: float) -> bool:
        """A new incumbent (key): forget the deterministic specs tried. True if it changed."""
        if self.inc_key is None or inc_key != self.inc_key:
            self.inc_key = float(inc_key)
            self.tried.clear()
            return True
        return False

    def next(self, have_lp: bool, partner=None) -> tuple[dict, object] | None:
        """The next spec and its auxiliary vector, or None when nothing is left for this incumbent (an N2 / N3 solve
        with every integer free proved that no better point exists). `partner` is a callable
        returning (vector, "a" | "b") or None; it is called only on N2's turn."""
        if ("full",) in self.tried:
            return None
        for _ in range(len(KINDS) + 1):
            kind = KINDS[self.pos]
            self.pos = (self.pos + 1) % len(KINDS)
            if kind == "N1":
                if not have_lp or ("N1",) in self.tried:
                    continue
                return self._spec("N1"), "lp"
            if kind == "N2":
                got = partner() if partner is not None else None
                if got is None:
                    continue
                vec, tag = got
                return self._spec("N2", share=self.share, partner=tag), vec
            if kind == "N3":
                return self._spec("N3", share=self.share), None
            if kind == "N4":
                if not self.has_binaries:
                    continue
                ks = [k for k in (LB_KS[self.lb_turn % 2], LB_KS[(self.lb_turn + 1) % 2]) if ("N4", k) not in self.tried]
                if not ks:
                    continue
                self.lb_turn = (LB_KS.index(ks[0]) + 1) % 2
                return self._spec("N4", k=int(ks[0])), None
        return self._spec("N3", share=self.share), None              # unreachable: N3 is always on the round

    def _spec(self, kind: str, **kw) -> dict:
        self.n += 1
        sp = dict(kind=kind, seed=int(self.n) + 1_000_000 * self.seed_offset, **kw)
        if kind == "N2" and self.n2_slices > 1:     # D-050; absent at 1, so slices 1 sends the phase-B spec unchanged
            sp["slices"] = self.n2_slices
        return sp

    def update(self, spec: dict, rep: dict) -> None:
        """Adapt the share after an N2 / N3 reply; remember a deterministic spec that gave no point."""
        has = bool(rep.get("has_point"))
        status = rep.get("status", "")
        secs = float(rep.get("seconds") or 0.0)
        kind = spec["kind"]
        if status != "after_deadline":                 # a deterministic spec is not sent twice for one incumbent
            if kind == "N1":
                self.tried.add(("N1",))
            elif kind == "N4":
                self.tried.add(("N4", int(spec["k"])))
            elif (status == "Infeasible" and rep.get("n_free") is not None
                  and rep.get("n_free") == rep.get("n_ints")):   # N2 / N3 proved none with every integer free
                self.tried.add(("full",))
        if kind in ("N2", "N3") and not has:
            old = self.share
            if status == "Infeasible" and secs < self.T / 4:
                self.share = min(1.0, self.share * SHARE_UP)
            elif status == "Time limit reached":
                self.share = max(SHARE_MIN, self.share / SHARE_UP)
            if self.share != old:
                self.share_log.append((int(spec["seed"]), round(self.share, 6)))


# ---------------------------------------------------------------------------------------------------- the solver
class SubMIPSolver:
    """One persistent HiGHS MIP over the instance (module docstring). In-process use: `tools/d048/submip_only.py` and
    tests; the worker process builds one of these."""

    def __init__(self, path: str, digest: str | None, time_limit: float, deadline: float = math.inf,
                 hooks: dict | None = None):
        import highspy

        self.hs = highspy
        t = time.monotonic()
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("threads", 1)
        if h.readModel(str(path)) == highspy.HighsStatus.kError:
            raise RuntimeError(f"HiGHS could not read {path}")
        self.read_s = time.monotonic() - t
        lp = h.getLp()
        n, m = int(lp.num_col_), int(lp.num_row_)
        vt = highspy.HighsVarType
        integ = list(lp.integrality_) if len(lp.integrality_) else [vt.kContinuous] * n
        isint = np.array([v in (vt.kInteger, vt.kImplicitInteger) for v in integ], dtype=bool)
        names = list(lp.col_names_) if len(lp.col_names_) == n else [f"x{j}" for j in range(n)]
        self.digest_ok = digest is None or lpdec.model_digest(names, isint) == digest
        self.h, self.n, self.m, self.names = h, n, m, names
        if not self.digest_ok:
            return
        a = lp.a_matrix_
        start, index = np.asarray(a.start_), np.asarray(a.index_)
        value = np.asarray(a.value_, dtype=np.float64)
        if a.format_ == highspy.MatrixFormat.kColwise:
            A = sps.csc_matrix((value, index, start), shape=(m, n))
        else:
            A = sps.csr_matrix((value, index, start), shape=(m, n)).tocsc()
        self.csc = A
        self.csr = A.tocsr()

        def fin(v):
            v = np.asarray(v, dtype=np.float64).copy()
            v[v >= 1e30] = np.inf
            v[v <= -1e30] = -np.inf
            return v

        self.lb, self.ub = fin(lp.col_lower_), fin(lp.col_upper_)
        self.c = np.asarray(lp.col_cost_, dtype=np.float64).copy()
        self.offset = float(lp.offset_)
        self.sense = -1 if lp.sense_ == highspy.ObjSense.kMaximize else 1
        self.isint = isint
        self.int_idx = np.flatnonzero(isint).astype(np.int32)
        self.bin_idx = np.flatnonzero(isint & (self.lb == 0) & (self.ub == 1)).astype(np.int32)
        self.cnz = np.flatnonzero(self.c != 0).astype(np.int32)
        self.row_has_int = np.diff(self.csr[:, self.int_idx].tocsr().indptr) > 0 if self.int_idx.size else \
            np.zeros(m, bool)
        self.T = float(time_limit)
        self.last_padded: bool | None = None          # D-050: whether the last N2 free set was padded
        self.deadline = float(deadline)
        self.hooks = dict(hooks or {})
        self.stats = dict(requests=0, solves=0, points=0, proved_none=0, time_limit_hits=0, after_deadline=0,
                          solve_s_total=0.0, solve_s_max=0.0, solve_cpu_s_total=0.0, nodes=0, ru_maxrss_mb=None,
                          cpu_s=None)

    def ready_info(self) -> dict:
        return dict(pid=os.getpid(), read_s=round(self.read_s, 6), n=self.n, m=self.m, n_int=int(self.int_idx.size),
                    n_bin=int(self.bin_idx.size), nice=os.getpriority(os.PRIO_PROCESS, 0),
                    omp_num_threads=os.environ.get("OMP_NUM_THREADS"), cpus=sorted(os.sched_getaffinity(0)))

    # ------------------------------------------------------------------------------------------ neighbourhoods
    def key(self, x: np.ndarray) -> float:
        return float(self.sense * (self.c @ x + self.offset))

    def block(self, share: float, rng: np.random.Generator, base: np.ndarray | None = None) -> np.ndarray:
        """N3: a boolean mask over all columns (True = an integer left free), grown from `base`."""
        A, C, isint = self.csr, self.csc, self.isint
        if share >= 1.0:                                  # review minor: share 1 frees every integer
            return isint.copy()
        F = np.zeros(self.n, bool) if base is None else base.copy()
        target = max(1, int(round(share * self.int_idx.size)))
        cnt = int(F[self.int_idx].sum())
        seen = np.zeros(self.m, bool)
        cand = np.flatnonzero(self.row_has_int)
        if cand.size == 0:
            return F
        guard = 0
        while cnt < target and guard < 10000 and not seen[cand].all():
            guard += 1
            r0 = int(cand[rng.integers(cand.size)])
            if seen[r0]:
                continue
            queue = [r0]
            seen[r0] = True
            qi = 0
            while qi < len(queue) and cnt < target:
                r = queue[qi]
                qi += 1
                cols = A.indices[A.indptr[r]:A.indptr[r + 1]]
                ic = cols[isint[cols]]
                new = ic[~F[ic]]
                F[new] = True
                cnt += int(new.size)
                for j in ic:
                    rs = C.indices[C.indptr[j]:C.indptr[j + 1]]
                    for r2 in rs[~seen[rs]][:BFS_FANOUT]:
                        seen[r2] = True
                        queue.append(int(r2))
        return F

    def free_set(self, x_inc: np.ndarray, spec: dict, aux: np.ndarray | None) -> np.ndarray:
        kind = spec["kind"]
        ints = self.int_idx
        rng = np.random.default_rng([int(spec.get("seed", 0)), 0x5B31])
        if kind == "N1":
            F = np.zeros(self.n, bool)
            F[ints[np.rint(np.asarray(aux, float)[ints]) != x_inc[ints]]] = True
            return F
        if kind == "N2":
            F = np.zeros(self.n, bool)
            F[ints[np.rint(np.asarray(aux, float)[ints]) != x_inc[ints]]] = True
            self.last_padded = bool(F[ints].sum() < float(spec["share"]) * ints.size)
            if self.last_padded:
                F = self.block(float(spec["share"]), rng, base=F)
            return F
        if kind == "N3":
            return self.block(float(spec["share"]), rng)
        if kind == "N4":
            return self.isint.copy()
        raise ValueError(f"unknown neighbourhood {kind!r}")

    # ------------------------------------------------------------------------------------------------- a solve
    def solve(self, x: np.ndarray, spec: dict, aux: np.ndarray | None = None) -> dict:
        """One request. D-050: an N2 spec with `slices` k > 1 runs up to k tries of T/k, try i with seed + 500,000 x i
        (new padding block, new HiGHS seed), until one returns a point; after a try that proved Infeasible on an
        unpadded F the rest are skipped (the same F again). One reply: the point's try, or "Time limit reached" if any
        try timed out, with `tries` = [(status, seconds, has_point)] and `win_try`."""
        k = int(spec.get("slices", 1)) if spec.get("kind") == "N2" else 1
        if k <= 1:
            return self._solve_once(x, spec, aux)
        tries, rep, tot_s, tot_c, tot_n = [], None, 0.0, 0.0, 0
        for i in range(k):
            sp = dict(spec, seed=int(spec.get("seed", 0)) + 500_000 * i)
            self.last_padded = None
            rep = self._solve_once(x, sp, aux, limit=self.T / k)
            tries.append([rep["status"], rep["seconds"], bool(rep["has_point"])])
            tot_s += float(rep["seconds"] or 0.0); tot_c += float(rep["cpu"] or 0.0); tot_n += max(0, int(rep["nodes"]))
            if rep["has_point"] or rep["status"] == "after_deadline":
                break
            if rep["status"] == "Infeasible" and self.last_padded is False:
                break
        win = next((i for i, t in enumerate(tries) if t[2]), None)
        out = dict(rep, seed=spec.get("seed"), seconds=round(tot_s, 6), cpu=round(tot_c, 6), nodes=tot_n,
                   tries=tries, win_try=win, limit=round(self.T, 6))
        if win is None and any(t[0] == "Time limit reached" for t in tries):
            out["status"] = "Time limit reached"
        return out

    def _solve_once(self, x: np.ndarray, spec: dict, aux: np.ndarray | None = None, limit: float | None = None) -> dict:
        hs, h, st = self.hs, self.h, self.stats
        st["requests"] += 1
        x_inc = np.asarray(x, dtype=np.float64).copy()
        x_inc[self.int_idx] = np.rint(x_inc[self.int_idx])
        x_inc = np.clip(x_inc, self.lb, self.ub)
        inc_key = self.key(x_inc)
        base = dict(kind=spec["kind"], nbh=nbh_label(spec), seed=spec.get("seed"), inc_key=inc_key,
                    n_ints=int(self.int_idx.size))
        if time.monotonic() >= self.deadline:
            st["after_deadline"] += 1
            return dict(base, status="after_deadline", seconds=0.0, cpu=0.0, nodes=0, has_point=False, x=None,
                        obj=None, n_free=0, stats=dict(st))
        F = self.free_set(x_inc, spec, aux)
        fixed = self.int_idx[~F[self.int_idx]]
        n_rows0 = int(h.getNumRow())
        try:
            if fixed.size:
                h.changeColsBounds(int(fixed.size), fixed, x_inc[fixed], x_inc[fixed])
            cut_hi = inc_key - self.sense * self.offset - REL * max(1.0, abs(inc_key))
            h.addRow(-hs.kHighsInf, float(cut_hi), int(self.cnz.size), self.cnz,
                     (self.sense * self.c[self.cnz]).astype(np.float64))
            if spec["kind"] == "N4" and self.bin_idx.size:
                b = self.bin_idx
                at1 = x_inc[b] > 0.5
                h.addRow(-hs.kHighsInf, float(int(spec["k"]) - int(at1.sum())), int(b.size), b,
                         np.where(at1, -1.0, 1.0).astype(np.float64))
            sol = hs.HighsSolution()
            sol.col_value = [float(v) for v in x_inc]
            h.setSolution(sol)
            h.setOptionValue("random_seed", int(spec.get("seed", 0)) % 2147483647)
            L = max(0.0, min(self.T if limit is None else float(limit), self.deadline - time.monotonic()))
            h.setOptionValue("time_limit", float(L))      # per run for a MIP (measured: highspy 1.15.1, nag)
            sleep = self.hooks.get("sleep_s")
            if sleep:
                time.sleep(float(sleep))                  # tests only: a slow request
            t, c = time.perf_counter(), time.process_time()
            h.run()
            dt, dc = time.perf_counter() - t, time.process_time() - c
            ms = h.getModelStatus()
            info = h.getInfo()
            has = int(info.primal_solution_status) == int(hs.SolutionStatus.kSolutionStatusFeasible)
            xo, obj = None, None
            if has:
                xo = np.asarray(h.getSolution().col_value, dtype=np.float64).copy()
                xi = xo[self.int_idx]
                r = np.rint(xi)
                xo[self.int_idx] = np.where(np.abs(xi - r) <= INT_TOL, r, xi)
                xo = np.clip(xo, self.lb, self.ub)
                obj = float(info.objective_function_value)
            status = h.modelStatusToString(ms)
            nodes = int(info.mip_node_count)
        finally:
            if fixed.size:                                # back to the instance: bounds and rows
                h.changeColsBounds(int(fixed.size), fixed, self.lb[fixed], self.ub[fixed])
            k = int(h.getNumRow()) - n_rows0
            if k > 0:
                h.deleteRows(k, np.arange(n_rows0, n_rows0 + k, dtype=np.int32))
        st["solves"] += 1
        st["points"] += int(has)
        st["proved_none"] += int(status == "Infeasible")
        st["time_limit_hits"] += int(status == "Time limit reached")
        st["solve_s_total"] += dt
        st["solve_s_max"] = max(st["solve_s_max"], dt)
        st["solve_cpu_s_total"] += dc
        st["nodes"] += max(0, nodes)
        try:
            import resource
            ru = resource.getrusage(resource.RUSAGE_SELF)
            st["ru_maxrss_mb"] = round(ru.ru_maxrss / 1024, 1)
            st["cpu_s"] = round(ru.ru_utime + ru.ru_stime, 3)
        except (ImportError, OSError):
            pass
        return dict(base, status=status, seconds=round(dt, 6), cpu=round(dc, 6), nodes=nodes, has_point=bool(has),
                    x=xo, obj=obj, n_free=int(F[self.int_idx].sum()), limit=round(L, 6), stats=dict(st))


# ---------------------------------------------------------------------------------------------- the process side
def _submip_main(conn, path: str, digest: str, time_limit: float, deadline: float, hooks: dict | None = None,
                 nice: int = NICE) -> None:
    """Entry point of the spawned worker: read, check the digest, "ready", one reply per request until the pipe closes."""
    try:
        try:
            if nice:
                os.nice(int(nice))
        except OSError:
            pass
        solver = SubMIPSolver(path, digest, time_limit, deadline, hooks)
        if not solver.digest_ok:
            conn.send(("failed", "model digest mismatch: the worker's column names / integrality differ from the "
                                 "EA's", ""))
            return
        conn.send(("ready", dict(solver.ready_info(), t_sent=time.monotonic())))
        while True:
            msg = conn.recv()
            if not isinstance(msg, tuple) or not msg or msg[0] == "stop":
                return
            if msg[0] == "solve":
                _, req_id, x, spec, aux = msg
                rep = solver.solve(x, spec, aux)
                rep["t_sent"] = time.monotonic()
                conn.send(("result", int(req_id), rep))
    except (EOFError, BrokenPipeError, ConnectionError):
        return
    except BaseException as e:  # noqa: BLE001 — anything else goes back to the EA as a failure
        try:
            conn.send(("failed", repr(e)[:1000], traceback.format_exc()[-8000:]))
        except Exception:  # noqa: BLE001
            pass
    finally:
        try:
            conn.close()
        except OSError:
            pass


class SubMIPWorker(lpdec.LPDecoder):
    """The sub-MIP worker as seen from the EA: `LPDecoder`'s lifecycle, IPC, failure and stop rules (states
    not_started / starting / idle / busy / failed / stopped), with its own process target and request.

        w = SubMIPWorker(path, model_digest(prob.names, prob.isint), time_limit=20.0, deadline=t0 + budget).start()
        msgs = w.poll()                      # [("ready", info) | ("result", req_id, reply) | ("failed", err, tb)]
        w.offer(req_id, x_inc, spec, aux)    # False unless idle
        w.stop()                             # True if a request was outstanding (lost); idempotent; joins"""

    def __init__(self, path, digest: str, time_limit: float, deadline: float = math.inf, *,
                 hooks: dict | None = None, nice: int = NICE):
        super().__init__(path, digest, "float64", 1, time_limit, time_limit, 1e-6, deadline, hooks=hooks, nice=nice)

    def start(self) -> "SubMIPWorker":
        if self._proc is not None:
            raise RuntimeError("SubMIPWorker already started")
        ctx = mp.get_context("spawn")
        parent, child = ctx.Pipe(duplex=True)
        proc = ctx.Process(target=_submip_main, name="itrea-submip", daemon=True,
                           args=(child, self.path, self.digest, self.time_limit, self.deadline, self.hooks,
                                 self.nice))
        env = {v: "1" for v in _THREAD_VARS}
        env["CUDA_VISIBLE_DEVICES"] = ""
        saved = {v: os.environ.get(v) for v in env}
        try:
            os.environ.update(env)
            proc.start()
        finally:
            for v, old in saved.items():
                if old is None:
                    os.environ.pop(v, None)
                else:
                    os.environ[v] = old
        child.close()
        self._proc, self._conn, self._t_start = proc, parent, time.monotonic()
        self.pid = proc.pid
        self.state = "starting"
        return self

    def offer(self, req_id: int, x: np.ndarray, spec: dict, aux: np.ndarray | None = None) -> bool:  # type: ignore[override]
        if self.state != "idle":
            return False
        x = np.ascontiguousarray(np.asarray(x, dtype=np.float64))
        aux = None if aux is None else np.ascontiguousarray(np.asarray(aux, dtype=np.float64))
        t = time.perf_counter()
        try:
            self._conn.send(("solve", int(req_id), x, dict(spec), aux))
        except (OSError, EOFError) as e:
            self._fail(f"send failed: {e!r}")
            return False
        dt = time.perf_counter() - t
        ipc = self.ipc
        ipc["offers"] += 1
        ipc["offer_s_total"] += dt
        ipc["offer_s_max"] = max(ipc["offer_s_max"], dt)
        ipc["offer_bytes_max"] = max(ipc["offer_bytes_max"], int(x.nbytes + (0 if aux is None else aux.nbytes)))
        self.state = "busy"
        self.outstanding = int(req_id)
        return True
