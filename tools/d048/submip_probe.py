"""D-048 N phase A: offline neighbourhood sub-MIP probe (CPU, HiGHS MIP, 1 thread, T = 20 s per solve).
Spec: vault D-048 "Search phase" -> "N -- neighbourhood sub-MIP worker" -> "Phase A".

Per instance: the warm incumbent (best row that passes the checker, integers ROUNDED before they are fixed), then
  control   all integers fixed at the incumbent, F empty, NO cutoff, incumbent as MIP start -> must return its value
            (HiGHS "infeasible" or no point = the instance is VOID)
  N1 RINS   x1  F = integers where the incumbent differs from the rounded root LP (root LP here, 60 s; skipped if none)
  N2 agree  x3  F = integers where the incumbent differs from a partner row of the warm file (another integer
            assignment), padded by N3 up to the target share (10 %); skipped when the file has one integer assignment
  N3 block  x6  shares 5 / 10 / 20 %, two draws each: rows grown breadth-first (rows linked by shared integers)
  N4 local branching x2  all integers free + sum |x_j - inc_j| <= k (k = 10, 20) over the binaries
every neighbourhood solve: fixings of the integers outside F, all continuous free, the cutoff row
  s*c.x <= s*inc - 1e-6*max(1,|inc|)   (s = objective sense), incumbent as MIP start.
Counts: feasible improving 1-flips (every integer, +-1 within bounds, continuous held at the incumbent) and 2-flips
(10,000 sampled pairs: half uniform, half sharing a row). Read per solve: presolved rows / cols / integers (HiGHS log),
status, seconds, seconds to the first better point (improving-solution callback), best checked value (check_vector).

    OMP_NUM_THREADS=1 PYTHONPATH=src python tools/d048/submip_probe.py --out traces/bench/d048_submip.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sps

from itrea.analysis.check_solutions import check_vector, read_model
from probe_common import best_checked_row, load_rows, violations

INSTANCES = {
    "nag": "datasets/d045_warm/nag__s3002.sol.json.gz",
    "cdma": "datasets/d045_warm/cdma__s3002.sol.json.gz",
    "neos-4335793-snake": "datasets/d045_warm/neos-4335793-snake__s3002.sol.json.gz",
    "pb-grow22": "datasets/d045_warm/pb-grow22__s3002.sol.json.gz",
    "bts4-cta": "datasets/d047_warm/bts4-cta__s3002.sol.json.gz",
}
BAR = {"cdma": -5.19e15, "neos-4335793-snake": 61.0, "pb-grow22": -4495.0, "nag": 1247.0, "bts4-cta": 743448.0}
REL = 1e-6
TARGET_SHARE = 0.10


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Ctx:
    def __init__(self, name, hs, T, seed):
        self.name, self.hs, self.T = name, hs, T
        self.path = Path("data/miplib-collection/inst") / f"{name}.mps.gz"
        self.M = M = read_model(self.path, "highs")
        base = hs.Highs()
        base.setOptionValue("output_flag", False)
        base.readModel(str(self.path))
        self.lp = base.getLp()
        self.rows = load_rows(INSTANCES[name])
        self.k, self.x_inc, ck, self.seen = best_checked_row(M, self.rows)
        self.ck_inc = ck
        self.int_idx = np.flatnonzero(M.isint).astype(np.int32)
        self.bin_mask = M.isint & (M.lb == 0) & (M.ub == 1)
        self.s = M.sense
        self.inc = self.s * (float(M.c @ self.x_inc) + M.offset)          # internal (minimised) value, c.x + offset
        self.inc_checked = self.s * float(ck["obj_recomputed"]) if ck else None
        self.rng = np.random.default_rng(seed)
        self.csc = M.A.tocsc()
        self.A_row_ints = None

    # ------------------------------------------------------------------------------------------------ a solve
    def solve(self, free, cutoff=True, extra_row=None, label=""):
        """free: boolean mask over ALL columns' integer part (True = integer left free); returns a result dict."""
        hs, M = self.hs, self.M
        h = hs.Highs()
        logf = tempfile.NamedTemporaryFile("w+", suffix=".log", delete=False)
        logf.close()
        h.setOptionValue("log_file", logf.name)
        h.setOptionValue("output_flag", True)
        h.setOptionValue("log_to_console", False)
        h.setOptionValue("threads", 1)
        h.setOptionValue("random_seed", 1)
        h.passModel(self.lp)
        fixed = self.int_idx[~free[self.int_idx]]
        if fixed.size:
            h.changeColsBounds(int(fixed.size), fixed, self.x_inc[fixed], self.x_inc[fixed])
        if cutoff:
            if self.s != 1:
                raise NotImplementedError("the five probe instances are all minimisation")
            nz = np.flatnonzero(M.c != 0).astype(np.int32)
            h.addRow(-hs.kHighsInf, self.inc - M.offset - REL * max(1.0, abs(self.inc)), int(nz.size), nz, M.c[nz])
        if extra_row is not None:
            lo, hi, idx, val = extra_row
            h.addRow(lo, hi, int(len(idx)), np.asarray(idx, np.int32), np.asarray(val, np.float64))
        sol = hs.HighsSolution()
        sol.col_value = [float(v) for v in self.x_inc]
        h.setSolution(sol)
        first = {"t": None, "obj": None}
        t_start = time.perf_counter()
        thr = self.inc - REL * max(1.0, abs(self.inc))

        def cb(e):
            o = e.data_out.objective_function_value
            if first["t"] is None and self.s * o < thr:
                first["t"] = time.perf_counter() - t_start
                first["obj"] = float(o)

        try:
            h.cbMipImprovingSolution.subscribe(cb)
            cb_ok = True
        except Exception:
            cb_ok = False
        h.setOptionValue("time_limit", float(self.T))
        h.run()
        dt = time.perf_counter() - t_start
        ms = h.getModelStatus()
        info = h.getInfo()
        feas = int(info.primal_solution_status) == int(hs.SolutionStatus.kSolutionStatusFeasible)
        out = dict(label=label, status=h.modelStatusToString(ms), seconds=round(dt, 3),
                   mip_nodes=int(info.mip_node_count), has_solution=bool(feas),
                   mip_dual_bound=float(info.mip_dual_bound) if math.isfinite(info.mip_dual_bound) else None,
                   first_better_s=None if first["t"] is None else round(first["t"], 3), callback=cb_ok,
                   n_free_ints=int(free[self.int_idx].sum()), n_ints=int(self.int_idx.size))
        txt = Path(logf.name).read_text()
        os.unlink(logf.name)
        m = re.search(r"Solving MIP model with:\s+(\d+) rows\s+(\d+) cols \((\d+) binary, (\d+) integer, (\d+) implied int\.", txt)
        if m:
            r, c, b, i, im = map(int, m.groups())
            out.update(presolved_rows=r, presolved_cols=c, presolved_ints=b + i + im)
        elif re.search(r"Presolve: Reductions: rows 0\(-\d+\); columns 0\(-\d+\)", txt) or "Presolve : Reductions: rows 0" in txt:
            out.update(presolved_rows=0, presolved_cols=0, presolved_ints=0)
        else:
            m2 = re.search(r"Presolved: (\d+) rows, (\d+) cols", txt)
            if m2:
                out.update(presolved_rows=int(m2.group(1)), presolved_cols=int(m2.group(2)), presolved_ints=None)
        out["presolve_line"] = next((ln.strip() for ln in txt.splitlines() if "Presolve" in ln and ("Reductions" in ln or "nfeasible" in ln)), None)
        out.update(checked_ok=None, checked_value=None, better=False, rel_gain=None)
        if feas:
            x = np.asarray(h.getSolution().col_value, dtype=np.float64).copy()
            x[M.isint] = np.rint(x[M.isint]) if np.max(np.abs(x[M.isint] - np.rint(x[M.isint]))) <= 1e-6 else x[M.isint]
            ck = check_vector(M, x, None)
            val = self.s * float(ck["obj_recomputed"])
            out.update(hs_objective=float(info.objective_function_value), checked_ok=bool(ck["ok"]),
                       checked_value=float(ck["obj_recomputed"]), worst_row_rel=float(ck["worst_row_rel"]),
                       reason=ck["reason"])
            if ck["ok"]:
                gain = (self.inc_checked - val) / max(1.0, abs(self.inc_checked))
                out.update(rel_gain=gain, better=bool(gain > REL))
        return out

    # ------------------------------------------------------------------------------------------ neighbourhoods
    def mask_from(self, idx):
        f = np.zeros(self.M.n, bool)
        f[idx] = True
        return f

    def n3(self, share, base=None):
        """Rows grown breadth-first (rows linked by shared integers) until |F| >= share * #ints."""
        M = self.M
        A, C = M.A, self.csc
        target = max(1, int(round(share * self.int_idx.size)))
        F = np.zeros(M.n, bool) if base is None else base.copy()
        cnt = int(F.sum())
        seen_rows = np.zeros(M.m, bool)
        cand_rows = np.flatnonzero(np.diff(A.indptr) > 0)
        guard = 0
        while cnt < target and guard < 10000:
            guard += 1
            r0 = int(self.rng.choice(cand_rows))
            if seen_rows[r0]:
                continue
            queue = [r0]
            seen_rows[r0] = True
            qi = 0
            while qi < len(queue) and cnt < target:
                r = queue[qi]
                qi += 1
                cols = A.indices[A.indptr[r]:A.indptr[r + 1]]
                ic = cols[M.isint[cols]]
                new = ic[~F[ic]]
                F[new] = True
                cnt += int(new.size)
                for j in ic:
                    rs = C.indices[C.indptr[j]:C.indptr[j + 1]]
                    for r2 in rs[~seen_rows[rs]][:50]:
                        seen_rows[r2] = True
                        queue.append(int(r2))
        return F

    def local_branching_row(self, k):
        b = np.flatnonzero(self.bin_mask)
        at1 = self.x_inc[b] > 0.5
        n1 = int(at1.sum())
        val = np.where(at1, -1.0, 1.0)
        return (-self.hs.kHighsInf, float(k - n1), b.astype(np.int32), val)

    # ------------------------------------------------------------------------------------------------ flips
    def flip_counts(self, n_pairs=10000):
        M, x, A = self.M, self.x_inc, self.csc
        ax = M.A @ x
        tol = REL
        side_scale_l = np.maximum(1.0, np.abs(np.where(np.isfinite(M.rl), M.rl, 0)))
        side_scale_u = np.maximum(1.0, np.abs(np.where(np.isfinite(M.ru, ) , M.ru, 0)))

        def viol(act):
            v = np.maximum(np.where(np.isfinite(M.rl), (M.rl - act) / side_scale_l, 0.0),
                           np.where(np.isfinite(M.ru), (act - M.ru) / side_scale_u, 0.0))
            return np.maximum(v, 0.0)

        v0 = viol(ax)
        allow = np.maximum(v0, tol)                       # a move may not exceed the incumbent's own violation / tolerance
        thr = REL * max(1.0, abs(self.inc))
        moves = []
        for j in self.int_idx:
            for d in (-1.0, 1.0):
                if M.lb[j] <= x[j] + d <= M.ub[j]:
                    moves.append((int(j), d))
        one_total, one_feas, one_imp = len(moves), 0, 0
        feas_moves = []
        for j, d in moves:
            sl = slice(A.indptr[j], A.indptr[j + 1])
            rows, vals = A.indices[sl], A.data[sl]
            act = ax[rows] + vals * d
            vv = np.maximum(np.where(np.isfinite(M.rl[rows]), (M.rl[rows] - act) / side_scale_l[rows], 0.0),
                            np.where(np.isfinite(M.ru[rows]), (act - M.ru[rows]) / side_scale_u[rows], 0.0))
            if np.all(vv <= allow[rows] + 1e-15):
                one_feas += 1
                feas_moves.append((j, d))
                if self.s * M.c[j] * d < -thr:
                    one_imp += 1
        # pairs: half uniform, half sharing a row
        res = dict(one_flip_moves=one_total, one_flip_feasible=one_feas, one_flip_feasible_improving=one_imp)
        if len(moves) < 2:
            return res
        rng = self.rng
        pairs = []
        for _ in range(n_pairs // 2):
            a, b = rng.choice(len(moves), 2, replace=False)
            if moves[a][0] != moves[b][0]:
                pairs.append((moves[a], moves[b], "uniform"))
        rows_ints = [r for r in range(M.m) if (M.isint[M.A.indices[M.A.indptr[r]:M.A.indptr[r + 1]]]).sum() >= 2]
        for _ in range(n_pairs // 2):
            r = int(rng.choice(rows_ints)) if rows_ints else None
            if r is None:
                break
            cols = M.A.indices[M.A.indptr[r]:M.A.indptr[r + 1]]
            ic = cols[M.isint[cols]]
            j1, j2 = rng.choice(ic, 2, replace=False)
            d1, d2 = rng.choice([-1.0, 1.0]), rng.choice([-1.0, 1.0])
            if not (M.lb[j1] <= x[j1] + d1 <= M.ub[j1] and M.lb[j2] <= x[j2] + d2 <= M.ub[j2]):
                d1, d2 = (1 - 2 * x[j1] if M.lb[j1] == 0 and M.ub[j1] == 1 else d1), (1 - 2 * x[j2] if M.lb[j2] == 0 and M.ub[j2] == 1 else d2)
                if not (M.lb[j1] <= x[j1] + d1 <= M.ub[j1] and M.lb[j2] <= x[j2] + d2 <= M.ub[j2]):
                    continue
            pairs.append(((int(j1), d1), (int(j2), d2), "row_sharing"))
        out = {"uniform": [0, 0, 0], "row_sharing": [0, 0, 0]}
        for (j1, d1), (j2, d2), kind in pairs:
            delta = A[:, j1] * d1 + A[:, j2] * d2
            rows, vals = delta.indices, delta.data
            act = ax[rows] + vals
            vv = np.maximum(np.where(np.isfinite(M.rl[rows]), (M.rl[rows] - act) / side_scale_l[rows], 0.0),
                            np.where(np.isfinite(M.ru[rows]), (act - M.ru[rows]) / side_scale_u[rows], 0.0))
            o = out[kind]
            o[0] += 1
            if np.all(vv <= allow[rows] + 1e-15):
                o[1] += 1
                if self.s * (M.c[j1] * d1 + M.c[j2] * d2) < -thr:
                    o[2] += 1
        res.update(two_flip_sampled={k: dict(pairs=v[0], feasible=v[1], feasible_improving=v[2]) for k, v in out.items()})
        return res


def run_instance(name, hs, T, seed):
    t0 = time.time()
    c = Ctx(name, hs, T, seed)
    M = c.M
    r = dict(instance=name, warm_file=INSTANCES[name], n=M.n, m=M.m, n_ints=int(c.int_idx.size),
             n_binaries=int(c.bin_mask.sum()), n_rows_in_file=len(c.rows), incumbent_row=c.k,
             rows_better_but_failing_check=[[i, o] for i, o, ok in c.seen if not ok], bar=BAR[name], solves=[])
    if c.k is None:
        r.update(void=True, void_reason="no warm row passes the checker")
        return r
    r["incumbent_checked_value"] = c.inc_checked * c.s
    r["incumbent_row_violation_abs"], r["incumbent_bound_violation_abs"] = violations(M, c.x_inc)
    distinct = {}
    for i, row in enumerate(c.rows):
        from probe_common import row_to_x
        x = row_to_x(M, row)
        distinct.setdefault(x[c.int_idx].tobytes(), []).append(i)
    r["n_distinct_int_assignments"] = len(distinct)
    log(name, "inc", r["incumbent_checked_value"], "rows", len(c.rows), "distinct", len(distinct))

    # control
    ctl = c.solve(np.zeros(M.n, bool), cutoff=False, label="control")
    ctl["neighbourhood"] = "control"
    r["control"] = ctl
    void = (not ctl["has_solution"]) or ctl["status"] in ("Infeasible", "Unbounded or infeasible") or ctl["checked_ok"] is not True
    r["void"] = bool(void)
    r["void_reason"] = f"control status {ctl['status']}, has_solution {ctl['has_solution']}, checked_ok {ctl['checked_ok']}" if void else None
    log(name, "control", ctl["status"], ctl["seconds"], ctl["checked_value"], "VOID" if void else "ok")
    r["control_value_vs_incumbent_rel"] = (None if ctl["checked_value"] is None else
                                           (c.inc_checked - c.s * ctl["checked_value"]) / max(1.0, abs(c.inc_checked)))

    # root LP
    h = hs.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("solve_relaxation", True)
    h.passModel(c.lp)
    h.setOptionValue("time_limit", 60.0)
    t = time.perf_counter()
    h.run()
    lpd = dict(status=h.modelStatusToString(h.getModelStatus()), seconds=round(time.perf_counter() - t, 3),
               objective=float(h.getInfo().objective_function_value))
    xlp = None
    if h.getModelStatus() == hs.HighsModelStatus.kOptimal:
        xlp = np.asarray(h.getSolution().col_value, dtype=np.float64).copy()
    else:
        lpd["objective"] = None
    r["root_lp"] = lpd
    log(name, "root LP", lpd)

    ints = c.int_idx
    plan = []
    if xlp is not None:
        diff = ints[np.rint(xlp[ints]) != c.x_inc[ints]]
        plan.append(("N1", dict(), c.mask_from(diff), None))
    else:
        r["N1_skipped"] = f"no root LP point ({lpd['status']})"
    # N2
    if len(distinct) > 1:
        groups = list(distinct.values())
        inc_key = c.x_inc[ints].tobytes()
        others = [g for key, g in distinct.items() if key != inc_key]
        pick = c.rng.permutation(len(others))[:3]
        for pi in pick:
            xr = row_to_x(M, c.rows[others[pi][0]])
            diff = ints[xr[ints] != c.x_inc[ints]]
            F = c.mask_from(diff)
            padded = False
            if F[ints].sum() < TARGET_SHARE * ints.size:
                F = c.n3(TARGET_SHARE, base=F)
                padded = True
            plan.append(("N2", dict(partner_row=int(others[pi][0]), partner_diff=int(diff.size), padded=padded), F, None))
        if len(pick) < 3:
            r["N2_note"] = f"only {len(pick)} partner assignments available"
    else:
        r["N2_skipped"] = "one integer assignment in the warm file"
    for share in (0.05, 0.10, 0.20):
        for draw in (0, 1):
            plan.append(("N3", dict(share=share, draw=draw), c.n3(share), None))
    for k in (10, 20):
        plan.append(("N4", dict(k=k), np.ones(M.n, bool), c.local_branching_row(k)))

    for nb, par, F, xr in plan:
        res = c.solve(F, cutoff=True, extra_row=xr, label=nb)
        res["neighbourhood"], res["params"] = nb, par
        r["solves"].append(res)
        log(name, nb, par, res["status"], res["seconds"], "sol" if res["has_solution"] else "-", res["checked_value"],
            "BETTER" if res["better"] else "", f"free={res['n_free_ints']}", f"pre={res.get('presolved_rows')}x{res.get('presolved_cols')}")

    good = [s for s in r["solves"] if s["checked_ok"] and s["better"]]
    r["n_better_solves"] = len(good)
    if good:
        b = min(good, key=lambda s: c.s * s["checked_value"])
        r["best_solve"] = dict(neighbourhood=b["neighbourhood"], params=b.get("params"), seconds=b["seconds"],
                               first_better_s=b["first_better_s"], checked_value=b["checked_value"], rel_gain=b["rel_gain"])
        r["best_checked_value"] = b["checked_value"]
        bar = BAR[name]
        r["reaches_bar"] = bool(c.s * b["checked_value"] <= c.s * bar) if c.s == 1 else bool(b["checked_value"] >= bar)
    else:
        r["best_checked_value"] = None
        r["reaches_bar"] = False
    r["flips"] = c.flip_counts()
    log(name, "flips", r["flips"])
    r["wall_s"] = round(time.time() - t0, 1)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="traces/bench/d048_submip.json")
    ap.add_argument("--instances", default=",".join(INSTANCES))
    ap.add_argument("--T", type=float, default=20.0)
    ap.add_argument("--seed", type=int, default=3002)
    a = ap.parse_args()
    import highspy as hs

    out = Path(a.out)
    res = json.loads(out.read_text()) if out.exists() else {}
    res.setdefault("meta", dict(hs_version=hs.Highs().version(), T=a.T, seed=a.seed, tol_rel=REL, target_share=TARGET_SHARE))
    for name in a.instances.split(","):
        res[name] = run_instance(name, hs, a.T, a.seed)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=1))
    log("done")


if __name__ == "__main__":
    main()
