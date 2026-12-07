"""Derive D-021's instance sets (ITX-1) and write `datasets/mipfeas_strata.csv` — the file prereg-v2 hashes.

Inputs (read only): MIPfeas's 233 (data/miplib/benchmark-v2.test minus its =inf=), the development and class-probe
tables (datasets/dev_set.csv, datasets/classprobe_set.csv), GAMS's October 2026 archive (D-035,
data/mipfeas/gams-2026-10-30: primalintegral.csv, optimal_objective.csv, the SCIP 10.1.0 traces of the instances
without a screening run), September's (data/mipfeas/gams-2026-09-16: its primalintegral.csv, for the 26.08 columns
beside), MIPLIB's solu file and the run table with the screening (`--runs`: the main checkout's datasets/runs.parquet;
the screening's set screen1). The rules are in `itrea.analysis.itx_strata`. Prints every count beside D-035's and
D-021's and each difference from D-035's (reported, never forced), the panel's shortfall, and the file's sha256 — and
what D-035 says is printed beside (`beside_lines`): the "no solution" instances, the 26.08 H_cu (75 / 65 unseen) and
its overlap with the October one (in both / only old / only new, on the 233 and on the decision set), the two
GAMS-classed W_SCIP rows' class under September's SCIP 10.0.1 row (the Intel 285K trace) beside the October SCIP
10.1.0 one, and the SCIP lab's 26 held-out instances' overlap with H_cu-unseen and W_SCIP-unseen (§ Disclosure). CPU
only, seconds; run it pinned and single-threaded:

    CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 taskset -c 10-14 python tools/derive_mipfeas_strata.py \
        --runs datasets/runs.parquet [--out datasets/mipfeas_strata.csv] [--check]

`--check` re-derives and compares with the existing file (exit 1 if it differs), writing nothing.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd

from itrea import paths
from itrea.analysis import itx_strata as S
from itrea.analysis.mipfeas import GAMS_DIR, GAMS_DIR_2610, read_pi, read_z
from itrea.benchmarks import references as R
from itrea.experiments import make_jobs as MJ


def build(runs_path: str | Path, gams_dir: str | Path = GAMS_DIR_2610, data: Path | None = None,
          gams_dir_2608: str | Path = GAMS_DIR) -> pd.DataFrame:
    data = Path(data or paths.DATA)
    names = MJ.mipfeas_233(data)
    pi, z = read_pi(gams_dir), read_z(gams_dir)
    p300 = S.screening_p300(pd.read_parquet(runs_path), names)
    fallback = {n: S.scip10_p300(gams_dir, n, z[n]) for n in names if n not in p300}
    solu = R.read_solu(data / "miplib" / "solu.txt")
    return S.derive(names, MJ.development_names(), pi, z, p300, fallback, solu, pi_2608=read_pi(gams_dir_2608))


def scip10_class_2608(df: pd.DataFrame, gams_dir_2608: str | Path = GAMS_DIR) -> dict[str, float | None]:
    """D-035 § Rules: the two GAMS-classed W_SCIP rows' Berthold P(300) under September's SCIP 10 row (SCIP 10.0.1 on
    the Intel 285K, `SCIP10_RUN_2608`), against September's z* — printed beside, never used. None where the trace is
    not on disk."""
    z8 = read_z(gams_dir_2608)
    out: dict[str, float | None] = {}
    for n in df.loc[df["w_source"] == "gams-scip10", "name"]:
        try:
            out[str(n)] = S.scip10_p300(gams_dir_2608, n, z8[n], run=S.SCIP10_RUN_2608)
        except (OSError, KeyError, ValueError):
            out[str(n)] = None
    return out


def beside_lines(df: pd.DataFrame, sept_class: dict[str, float | None] | None = None) -> list[str]:
    """The lines D-035 says the derivation prints beside the counts (§ Rules, § Disclosure), from a strata table: the
    "no solution" instances, the 26.08 H_cu's overlap with the October one by name, the GAMS-classed W_SCIP rows'
    class under the October SCIP 10.1.0 row and (with `sept_class`, `scip10_class_2608`) under September's SCIP 10.0.1
    row, and the SCIP lab's held-out instances against H_cu-unseen and W_SCIP-unseen."""
    def names(mask) -> str:
        return ", ".join(sorted(df.loc[mask, "name"])) or "none"
    b = {c: df[c].astype(bool) for c in S.BOOL_COLUMNS}
    h, h8, un, dec = b["H_cu"], b["H_cu_2608"], b["unseen"], b["decide"]
    nosol = h & (df["p_cuopt"].astype(float) >= S.NO_SOLUTION)
    lab = df["name"].isin(set(S.SCIP_LAB_HELDOUT))
    out = [f"H_cu, no solution only (GAMS's cuOpt found none): {int(nosol.sum())} — {names(nosol)}; "
           f"decision set {int((nosol & dec).sum())}",
           f"H_cu at P >= 0.5 or none (H_cu_p05): {int(b['H_cu_p05'].sum())}, decision set "
           f"{int((b['H_cu_p05'] & dec).sum())}",
           f"26.08 H_cu (H_cu_2608): {int(h8.sum())} / {int((h8 & un).sum())} unseen / {int((h8 & dec).sum())} "
           f"decision; "
           f"overlap with the October H_cu on the 233: in both {int((h & h8).sum())}, only old {int((h8 & ~h).sum())}, "
           f"only new {int((h & ~h8).sum())} ({names(h & ~h8)}); on the decision set: in both "
           f"{int((h & h8 & dec).sum())}, only old {int((h8 & ~h & dec).sum())}, only new {int((h & ~h8 & dec).sum())} "
           f"({names(h & ~h8 & dec)})"]
    for _, r in df[df["w_source"] == "gams-scip10"].iterrows():
        n = str(r["name"])
        line = (f"W_SCIP from GAMS's SCIP 10.1.0 trace (October, GB10): {n} P(300) {r['p300_scip']:.4f} -> "
                f"{'in' if r['W_SCIP'] else 'not in'} W_SCIP")
        if sept_class is not None:
            p8 = sept_class.get(n)
            line += ("; September's SCIP 10.0.1 row (Intel 285K): trace not on disk" if p8 is None else
                     f"; September's SCIP 10.0.1 row (Intel 285K): P(300) {p8:.4f} -> "
                     f"{'W' if p8 >= S.W_MIN else 'not W'} (beside, not used)")
        out.append(line)
    out.append(f"SCIP lab's held-out instances (D-035 § Disclosure; {len(S.SCIP_LAB_HELDOUT)}, "
               f"{int(lab.sum())} in the 233): in H_cu-unseen {int((lab & h & un).sum())} of {int((h & un).sum())} — "
               f"{names(lab & h & un)}; in W_SCIP-unseen {int((lab & b['W_SCIP'] & un).sum())} of "
               f"{int((b['W_SCIP'] & un).sum())} — {names(lab & b['W_SCIP'] & un)}; in neither "
               f"{int((lab & ~((h | b['W_SCIP']) & un)).sum())}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", required=True, help="the run table holding the screening (set screen1)")
    ap.add_argument("--gams-dir", default=str(GAMS_DIR_2610), help="the October 2026 archive (D-035)")
    ap.add_argument("--gams-dir-2608", default=str(GAMS_DIR), help="September's archive (the 26.08 columns beside)")
    ap.add_argument("--data", type=Path, default=paths.DATA)
    ap.add_argument("--out", type=Path, default=S.STRATA_CSV)
    ap.add_argument("--check", action="store_true", help="compare with --out instead of writing it")
    a = ap.parse_args(argv)
    df = build(a.runs, a.gams_dir, a.data, a.gams_dir_2608)
    got = S.counts(df)
    print("count                                    derived  D-035  D-021 (26.08)")
    diffs = []
    for k, v in got.items():
        want, old = S.D035_COUNTS.get(k), S.D021_COUNTS.get(k)
        mark = "" if want is None or want == v else "   <- differs from D-035"
        if mark:
            diffs.append(f"{k}: derived {v}, D-035 {want}")
        print(f"{k:<41}{v:>7}  {'' if want is None else want:>5}  {'' if old is None else old}{mark}")
    for g in ("p05", "p01"):
        short = S.PANEL_PER_GROUP - got[f"panel {g}"]
        if short > 0:
            print(f"panel group {g}: {got[f'panel {g}']} of {S.PANEL_PER_GROUP} (shortfall {short}; all taken, "
                  f"no draw: D-035 § Addendum 2026-11-03)")
    for line in beside_lines(df, scip10_class_2608(df, a.gams_dir_2608)):
        print(line)
    print("panel: " + ", ".join(f"{r['name']} ({r['panel_group']})" for _, r in df[df['panel']].iterrows()))
    print("E-sample: " + ", ".join(f"{r['name']} (q{r['e_quartile']})" for _, r in df[df['e_sample']].iterrows()))
    if a.check:
        with tempfile.TemporaryDirectory() as td:
            sha = S.write_strata(df, Path(td) / "strata.csv")
            same = a.out.exists() and (Path(td) / "strata.csv").read_bytes() == a.out.read_bytes()
        print(f"re-derived sha256 {sha}; {a.out} {'is identical' if same else 'DIFFERS'}")
        return 0 if same else 1
    sha = S.write_strata(df, a.out)
    print(f"{a.out}: {len(df)} rows, sha256 {sha}")
    if diffs:
        print("differences from D-035's counts (reported, not forced): " + "; ".join(diffs))
    return 0


if __name__ == "__main__":
    sys.exit(main())
