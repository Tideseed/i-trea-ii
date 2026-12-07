"""D-042 stage 3c reading (rule: D-042 § 8 addendum 4 item 5, fixed 2026-11-27 before the runs).

FERC unit commitment x {A9, A6F} x seed 3002 x 300 s (set d042-s3c). From datasets/incumbents_checked.parquet (D-037
checker; run `python -m itrea.analysis.build_runs` first): only incumbents with ok=True count, at their RECOMPUTED
objective. Per instance:
  reference z* = best checked objective over both arms (A9's processes and A6F's cuOpt) up to 300 s;
  P(300) = Berthold primal integral / T (itrea.analysis.metrics.primal_integral) of each arm's portfolio (best held by
  any of its processes) against z*;
  d = (P_A6F - P_A9) / max(P_A6F, P_A9, 0.2)   (bounded d, eps floor 0.2, as D-039 § 4.4);
  win = d >= 0.3 AND A9's final checked objective is no more than 0.1 % worse than A6F's.
Kill if wins < 2 of 3 (screening ends; W1 + the v1 report are the output). Pass -> seed 3003 + one A6m run per winner.
Also printed: which process holds A9's best, cuOpt's own final inside A9, EA generations, failed-incumbent counts.

    python tools/d042_s3c.py [--checked datasets/d042_s3c_checked.parquet]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from itrea.analysis.metrics import best_steps, primal_integral  # noqa: E402

SET, SEED, T = "d042-s3c", 3002, 300.0
NAMES = ("ferc__2015-06-01_lw", "ferc__2015-01-01_hw", "ferc__2015-11-02_lw")
D_MIN, WORSE_MAX, EPS = 0.3, 0.001, 0.2


def run_id(name: str, arm: str) -> str | None:
    hits = sorted(p.name for p in (ROOT / "traces/raw" / SET).glob(f"{name}__{arm}@d042__s{SEED}__300s__*") if p.is_dir())
    return hits[-1] if hits else None


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--checked", default=str(ROOT / "datasets/incumbents_checked.parquet"),
                    help="checked-incumbent table: build_runs' cache, or check_solutions --out on traces/raw/d042-s3c")
    inc = pd.read_parquet(ap.parse_args().checked)
    if "sense" not in inc.columns:
        inc["sense"] = 1
    wins, rows = 0, []
    for n in NAMES:
        ids = {a: run_id(n, a) for a in ("A9", "A6F")}
        if None in ids.values():
            print(f"{n}: missing run {ids}")
            return 2
        sub = {a: inc[inc.run_id == r] for a, r in ids.items()}
        if any(s.empty for s in sub.values()):
            print(f"{n}: no checked rows yet for {[a for a, s in sub.items() if s.empty]} (run build_runs first)")
            return 2
        sense = int(sub["A9"].sense.iloc[0] or 1)
        ok = {a: s[s.ok & (s.t <= T)] for a, s in sub.items()}
        allv = pd.concat([ok["A9"].obj_recomputed, ok["A6F"].obj_recomputed])
        zs = None if allv.empty else float((sense * allv).min() * sense)
        P, final = {}, {}
        for a in ("A9", "A6F"):
            pts = list(zip(ok[a].t, ok[a].obj_recomputed))
            st = best_steps(sorted(pts), sense)
            P[a] = primal_integral(st, zs, sense, T).value if zs is not None else 1.0
            final[a] = st[-1][1] if st else None
        d = (P["A6F"] - P["A9"]) / max(P["A6F"], P["A9"], EPS)
        not_worse = (final["A9"] is not None and final["A6F"] is not None
                     and sense * (final["A9"] - final["A6F"]) <= WORSE_MAX * abs(final["A6F"]))
        win = d >= D_MIN and not_worse
        wins += win
        a9 = ok["A9"]
        holder = None if a9.empty else a9.loc[(sense * a9.obj_recomputed).idxmin(), "role"]
        cu_in = a9[a9.role == "cuopt"]
        try:
            gens = json.loads((ROOT / "traces/raw" / SET / ids["A9"] / "ea.summary.json").read_text()).get("generations")
        except FileNotFoundError:
            gens = None
        rows.append(dict(instance=n, WIN=win, d=round(d, 4), P_A9=round(P["A9"], 4), P_A6F=round(P["A6F"], 4),
                         z_ref=zs, final_A9=final["A9"], final_A6F=final["A6F"], a9_best_by=holder,
                         cuopt_in_A9=None if cu_in.empty else float((sense * cu_in.obj_recomputed).min() * sense),
                         ea_generations=gens,
                         failed={a: int((sub[a].checked & ~sub[a].ok).sum()) for a in sub},
                         n_checked={a: int(sub[a].checked.sum()) for a in sub}))
    for r in rows:
        print(json.dumps(r, default=str))
    print(f"wins {wins} of {len(NAMES)} -> {'PASS (seed 3003 + A6m on the winners)' if wins >= 2 else 'KILL'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
