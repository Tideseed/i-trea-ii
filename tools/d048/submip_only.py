"""D-048 N phase B, arm 3 ("no-EA arm"): the engine's sub-MIP worker loop without the EA — the attribution arm.

Spec: vault D-048 "Search phase" -> "N -- neighbourhood sub-MIP worker" -> "Phase B", run plan arm (3): the same worker
(`itrea.ea.submip.SubMIPSolver`, the same `Planner`: round robin N1, N2, N3, N4, share adaptation) fed by the warm
incumbent (the best warm row that PASSES the checker, integers rounded) and re-centred on its own improvements, for the
same budget (default 180 s, counted from before the model read: the read, the root LP and every solve are on the
clock). N1 uses the root LP solved here (one thread, at most `--root-lp-limit` s, on the clock); N2 uses cuOpt's other
warm rows (another integer assignment), round robin over them (N2(a): partners cuOpt made; there is no population, so
no N2(b)). A gain this arm also makes is "an LNS step on cuOpt's incumbents"; I-TREA II's share is what arm 2 adds.

Every returned point is checked with the D-037 checker (`check_vector`, 1e-6); only a checked point that beats the
current incumbent by more than 1e-6 relative re-centres the search. Output JSON: meta, the starting incumbent, the
root LP, one record per solve (neighbourhood, status, seconds, |F|, checked value, better), the timeline of the best
checked value over time (`timeline`: [t, value, source]) and the best.

    OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES= nice -n 19 taskset -c 10-14 PYTHONPATH=src:tools/d048 \\
        python tools/d048/submip_only.py --instance nag --warm datasets/d045_warm/nag__s3002.sol.json.gz \\
        --out traces/bench/d048_submip_only_nag.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from probe_common import best_checked_row, load_rows, row_to_x  # noqa: E402

from itrea.analysis.check_solutions import check_vector, read_model  # noqa: E402
from itrea.ea import submip as S  # noqa: E402

INST_DIR = Path("data/miplib-collection/inst")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def root_lp(path: str, limit: float):
    import highspy as hs
    h = hs.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("threads", 1)
    h.setOptionValue("solve_relaxation", True)
    h.readModel(str(path))
    h.setOptionValue("time_limit", float(max(0.0, limit)))
    t = time.perf_counter()
    h.run()
    st = h.modelStatusToString(h.getModelStatus())
    rec = dict(status=st, seconds=round(time.perf_counter() - t, 3), limit=round(limit, 3))
    if h.getModelStatus() == hs.HighsModelStatus.kOptimal:
        rec["objective"] = float(h.getInfo().objective_function_value)
        return np.asarray(h.getSolution().col_value, dtype=np.float64).copy(), rec
    return None, rec


def run(mps: str, warm: str, seconds: float, T: float, share: float, root_limit: float, out: Path | None = None,
        seed_offset: int = 0, only_n2a: bool = False, n2_slices: int = 1) -> dict:
    t0 = time.monotonic()
    deadline = t0 + seconds

    def now():
        return round(time.monotonic() - t0, 3)

    solver = S.SubMIPSolver(mps, None, T, deadline)
    M = read_model(mps, "highs")
    if list(M.names) != list(solver.names):
        raise RuntimeError("the checker's model order differs from the worker's")
    rows = load_rows(warm)
    k, x_inc, ck, seen = best_checked_row(M, rows)
    res = dict(meta=dict(mps=str(mps), warm=str(warm), seconds=seconds, T=T, share0=share, root_lp_limit=root_limit, seed_offset=seed_offset, only_n2a=only_n2a, n2_slices=n2_slices,
                         rel=S.REL, constants=S.constants()),
               n=solver.n, m=solver.m, n_ints=int(solver.int_idx.size), n_bin=int(solver.bin_idx.size),
               read_s=round(solver.read_s, 3), rows_in_file=len(rows),
               rows_failing_check_before_incumbent=[[i, o] for i, o, ok in seen if not ok], solves=[], timeline=[])
    if k is None:
        res.update(void=True, void_reason="no warm row passes the checker")
        return res
    sense = solver.sense
    val = float(ck["obj_recomputed"])                      # user-sense objective, checked
    inc_key = sense * val
    res.update(incumbent_row=k, start_value=val)
    res["timeline"].append([now(), val, "warm"])
    log("start", val, "rows", len(rows))

    # partners: cuOpt's other warm rows with another integer assignment (deduplicated)
    ints = solver.int_idx
    partners, keys = [], set()
    for r in rows:
        x = row_to_x(M, r)
        kb = x[ints].tobytes()
        if kb in keys:
            continue
        keys.add(kb)
        partners.append(x)
    res["n_distinct_int_assignments"] = len(partners)
    pturn = [0]

    def partner():
        for _ in range(len(partners)):
            x = partners[pturn[0] % len(partners)]
            pturn[0] += 1
            if np.any(x[ints] != x_inc[ints]):
                return x, "a"
        return None

    xlp, res["root_lp"] = root_lp(mps, min(root_limit, deadline - time.monotonic()))
    log("root LP", res["root_lp"])
    planner = S.Planner(T, share, bool(solver.bin_idx.size), seed_offset=seed_offset, n2_slices=n2_slices)
    sweep = [(dict(kind="N2", share=share, partner="a", seed=1 + i + 1_000_000 * seed_offset), x)
             for i, x in enumerate(partners) if np.any(x[ints] != x_inc[ints])] if only_n2a else None
    while time.monotonic() < deadline:
        planner.recenter(inc_key)
        if sweep is not None:              # D-048 phase C check: N2a once per cuOpt partner, from the warm incumbent
            if not sweep:
                break
            got = sweep.pop(0)
        else:
            got = planner.next(xlp is not None, partner)
        if got is None:
            res["exhausted"] = now()
            log("exhausted: the whole model was searched under the cutoff")
            break
        spec, aux = got
        if isinstance(aux, str):
            aux = xlp
        rep = solver.solve(x_inc, spec, aux)
        planner.update(spec, rep)
        rec = {kk: rep.get(kk) for kk in ("nbh", "status", "seconds", "cpu", "nodes", "n_free", "limit")}
        rec.update({kk: spec[kk] for kk in ("share", "k", "partner", "seed", "slices") if kk in spec}, t_end=now(),
                   **{kk: rep[kk] for kk in ("tries", "win_try") if kk in rep},
                   checked_ok=None, checked_value=None, better=False)
        if rep["has_point"]:
            ckv = check_vector(M, rep["x"], None)
            rec.update(checked_ok=bool(ckv["ok"]), checked_value=float(ckv["obj_recomputed"]),
                       worst_row_rel=float(ckv["worst_row_rel"]))
            if ckv["ok"]:
                kv = sense * float(ckv["obj_recomputed"])
                if kv < inc_key - S.REL * max(1.0, abs(inc_key)):
                    rec["better"] = True
                    x_inc, inc_key, val = rep["x"].copy(), kv, float(ckv["obj_recomputed"])
                    res["timeline"].append([now(), val, rec["nbh"]])
        res["solves"].append(rec)
        log(rec["nbh"], {kk: spec[kk] for kk in ("share", "k") if kk in spec}, rec["status"], rec["seconds"],
            rec["checked_value"], "BETTER" if rec["better"] else "")
        if out is not None:
            out.write_text(json.dumps(dict(res, best_value=val), indent=1))
    res.update(best_value=val, gain_rel=(res["start_value"] - val) * sense / max(1.0, abs(res["start_value"])),
               n_better=sum(1 for s in res["solves"] if s["better"]), share_log=planner.share_log, wall_s=now(),
               solver_stats=solver.stats)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--instance", help="MIPLIB name under data/miplib-collection/inst (or give --mps)")
    ap.add_argument("--mps")
    ap.add_argument("--warm", required=True, help="the warm file (<role>.sol.json.gz: a {name: value} row or a list)")
    ap.add_argument("--seconds", type=float, default=180.0)
    ap.add_argument("--T", type=float, default=20.0)
    ap.add_argument("--share", type=float, default=0.1)
    ap.add_argument("--root-lp-limit", type=float, default=60.0)
    ap.add_argument("--seed-offset", type=int, default=0, help="D-048 phase C: shifts every sub-MIP seed by 1e6 x offset")
    ap.add_argument("--only-n2a", action="store_true", help="D-048 phase C: one N2a solve per cuOpt partner, no re-centring of partners")
    ap.add_argument("--n2-slices", type=int, default=1, help="D-050: N2 as this many re-seeded tries of T / slices")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.seconds > 180.0 and not a.only_n2a:
        ap.error("--seconds is at most 180 (the arm's budget; the --only-n2a check may run longer)")
    mps = a.mps or str(INST_DIR / f"{a.instance}.mps.gz")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    res = run(mps, a.warm, a.seconds, a.T, a.share, a.root_lp_limit, out, a.seed_offset, a.only_n2a, a.n2_slices)
    out.write_text(json.dumps(res, indent=1))
    log("done", res.get("best_value"), "from", res.get("start_value"))


if __name__ == "__main__":
    main()
