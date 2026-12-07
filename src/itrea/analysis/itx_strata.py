"""D-021 (ITX-1): the instance sets of the external benchmark, fixed before any v1 run in
`datasets/mipfeas_strata.csv` (hashed in prereg-v2) — derived by `tools/derive_mipfeas_strata.py`, read here by the job
writers (`make-jobs itx-v1 | itx-a0`) and the analysis (`itrea itx-report`).

**Source since D-035 (2026-11-03; Berk: "Keep the rule, n = 31"):** D-021's rules unchanged, on GAMS's October 2026
archive (`data/mipfeas/gams-2026-10-30`: every solver on a GB10 machine; cuOpt 26.10 with Threads 24, the CPU solvers
with Threads 10). `p_cuopt` / `H_cu` / `H_cu_p05` read its column `cuopt` (cuOpt 26.10), the two GAMS-classed W_SCIP
rows its SCIP 10.1.0 trace, `p_scip10` its `scip` column. The 26.08 reading is kept beside in the last two columns:
`p_cuopt_2608` (September's published `cuopt-gb10`) and `H_cu_2608` (D-021's H_cu on it). A panel group with fewer than
10 instances takes all of them, with no draw (D-035 § Addendum 2026-11-03 (the panel shortfall reading); the shortfall
is printed by the tool). Below, "GAMS's cuOpt" means the October column unless a 26.08 figure is named. A table from
before D-035 (`datasets/mipfeas_strata_2608.csv`) reads with `attrs["cuopt_source"]` "26.08", the D-035 table "26.10".

Per instance of MIPfeas's 233 (`make_jobs.mipfeas_233`: MIPLIB 2017's benchmark-v2.test minus its 7 =inf=):
- `dev` / `unseen`: the development (D-010) and class-probe (D-014) instances among the 233 (15 of the 17 in
  datasets/dev_set.csv and datasets/classprobe_set.csv) are not unseen (R2: run and reported, never decided on);
- `p_cuopt`: GAMS's published `pt_gams` of cuOpt 26.10 on the GB10 (October `primalintegral.csv`, column cuopt; 2 = no
  solution); **H_cu** = p_cuopt >= 0.1 or no solution (R3), `H_cu_p05` = p_cuopt >= 0.5 or none (reported beside);
- `p300_scip`: Berthold's P(300) of our screening (screen1: arm SCREEN, seed 900, 300 s, one X925 core; the one
  completed run per instance in datasets/runs.parquet), `w_source` "screen1"; the two instances without a completed
  screening run — satellites2-40 (its screening run failed) and supportcase22 (never a candidate) — are classed by
  GAMS's SCIP 10 row instead: Berthold P(300) of GAMS's SCIP 10.1.0 trace (the GB10, October archive; the Intel 285K
  SCIP 10.0.1 trace until D-035), against GAMS's z*, `w_source` "gams-scip10"; **W_SCIP** = p300_scip >= 0.5 (D-013);
  `p_scip10` = GAMS's published `pt_gams` of SCIP 10.1.0 on the GB10 (context);
- `W_only` = W_SCIP and not H_cu; `E` = neither (both flags are set for every instance; the decision sets read them on
  the unseen ones);
- `does_not_fit`: M3's fixed list of instances cuOpt cannot run at F's caps (eilA101-2, nw04, supportcase6; excluded
  from both arms); `decide` = unseen and not on the list (215);
- `ref_kind` (MIPLIB solu: opt | best_known), `z_star` (GAMS's optimal_objective.csv) and `r12` (R12's stop applies:
  ref_kind opt);
- the fixed samples (R4), one `numpy.default_rng(20261012)` stream in this order: the **E-sample** — E unseen and not on
  the list, in primalintegral.csv's row order (alphabetical), stable-sorted by p_cuopt and cut into 4 quartiles with
  `numpy.array_split` (`e_quartile` 1–4), 10 per quartile by `rng.choice(quartile, 10, replace=False)`, each pick
  sorted (D-020's sample pattern) — then the **repeatability panel**: H_cu unseen not on the list, in the same order,
  stable-sorted by p_cuopt; 10 of those with p_cuopt >= 0.5 or none (`panel_group` "p05"), then 10 of those with
  0.1 <= p_cuopt < 0.5 ("p01"), each by `rng.choice(group, 10, replace=False)`, sorted; a group with fewer than 10
  takes all of them without a draw (D-035 § Addendum 2026-11-03: on the October column p05 has 5, so the stream makes
  the E-sample draws and then p01's);
- `tier` (R31): T1 = H_cu unseen; T2 = W-only unseen + the E-sample; T3 = the rest of E unseen + the development
  instances; "" = on the does-not-fit list; `t4` / `t5` = the panel (T4: A9 and A6F at seed 2001; T5: live A2F);
- `exposed` (R33): the instances whose A6F outcome on cuOpt 26.08 was seen before prereg-v2 — D-020's 30-instance
  calibration sample (`mipfeas.SAMPLE`, M4) and M3's memory probe (`make_jobs.ITX_M3_INSTANCES`), two fixed constants
  (`exposed_names`): 37 instances, 34 unseen, 31 in the decision set. `itrea itx-report` gives every decision with and
  without them (`decide` and not `exposed`: 184). Any further pre-tag run that exposes an unseen instance joins the
  list before prereg-v2 hashes the file.

D-035's counts (`D035_COUNTS`, the October column) are what the tool checks; D-021's (`D021_COUNTS`, the 26.08 column)
are kept as the record (D-021's: before M3's list H_cu 75 / 65 unseen, H_cu_p05 34 / 30, W_SCIP 74 / 62 unseen, W-only
17, E 136; after it H_cu-unseen 64, the decision set 215; R33: 27 unseen calibration instances, 6 of them in
H_cu-unseen). The tool reports any difference from D-035's instead of forcing it. GAMS's published values are read
with the round-trip float parser (`mipfeas.read_pi`), so `p_cuopt` / `p_cuopt_2608` / `p_scip10` are exactly the
published decimals. The CSV is deterministic (sorted by name, fixed columns, %.17g floats, booleans as 0 / 1) and its
sha256 is printed and named in prereg-v2.
"""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd

from itrea.paths import DATASETS

STRATA_CSV = DATASETS / "mipfeas_strata.csv"
STRATA_CSV_2608 = DATASETS / "mipfeas_strata_2608.csv"   # D-021's table of 2026-10-12 (26.08), kept: jobs/itx-a0*.jsonl
STRATA_SEED = 20261012
DOES_NOT_FIT = ("eilA101-2", "nw04", "supportcase6")      # D-021 M3 (2026-10-11): cuOpt's cap at F, both arms out
H_CU_MIN, H_CU_P05, W_MIN = 0.1, 0.5, 0.5
E_PER_QUARTILE, PANEL_PER_GROUP = 10, 10
NO_SOLUTION = 2.0
CUOPT_COL = "cuopt"                       # D-035: October primalintegral.csv, cuOpt 26.10 on the GB10
CUOPT_COL_2608 = "cuopt-gb10"             # September's: cuOpt 26.08 on the GB10 (D-021; `p_cuopt_2608`)
SCIP10_RUN = "gb10_scip-soplex-10-1-0"    # D-035: the W_SCIP fallback trace (SCIP 10.1.0, GB10, October archive)
SCIP10_RUN_2608 = "intel-core-ultra-9-285k_scip-soplex-10-0-1"     # D-021's (September archive)
CUOPT_SOURCE, CUOPT_SOURCE_2608 = "26.10", "26.08"   # read_strata's attrs["cuopt_source"]: what p_cuopt holds
TIERS = ("T1", "T2", "T3")
COLUMNS = ("name", "instance", "dev", "unseen", "ref_kind", "z_star", "r12", "p_cuopt", "H_cu", "H_cu_p05",
           "p300_scip", "w_source", "p_scip10", "W_SCIP", "W_only", "E", "does_not_fit", "decide", "e_quartile",
           "e_sample", "panel", "panel_group", "tier", "t4", "t5", "exposed", "p_cuopt_2608", "H_cu_2608")
BOOL_COLUMNS = ("dev", "unseen", "r12", "H_cu", "H_cu_p05", "W_SCIP", "W_only", "E", "does_not_fit", "decide",
                "e_sample", "panel", "t4", "t5", "exposed", "H_cu_2608")
FLOAT_COLUMNS = ("z_star", "p_cuopt", "p300_scip", "p_scip10", "p_cuopt_2608")
# D-021's stated counts (R3, R31, R33, M3 addendum) — the tool compares the derived ones with these
D021_COUNTS = {"the 233": 233, "unseen": 218, "H_cu": 75, "H_cu unseen": 65, "H_cu_p05": 34, "H_cu_p05 unseen": 30,
               "W_SCIP": 74, "W_SCIP unseen": 62, "W-only unseen": 17, "E unseen": 136,
               "H_cu unseen after the list": 64, "decide (unseen after the list)": 215,
               "calibration sample unseen": 27, "calibration sample in H_cu unseen": 6}
# D-035's counts (2026-11-03, the October column; § Rules' "printed beside" and § Result's figures): the tool compares
# the derived ones with these
D035_COUNTS = {"the 233": 233, "unseen": 218, "H_cu": 33, "H_cu unseen": 31, "H_cu_p05": 6, "H_cu_p05 unseen": 5,
               "W_SCIP": 74, "W_SCIP unseen": 62, "W-only unseen": 40, "E unseen": 147,
               "H_cu unseen after the list": 31, "decide (unseen after the list)": 215, "E unseen after the list": 144,
               "H_cu no solution, decide": 1, "calibration sample unseen": 27,
               "H_cu_2608": 75, "H_cu_2608 unseen": 65, "H_cu_2608 unseen after the list": 64,
               "H_cu, also in H_cu_2608": 32, "H_cu_2608, left H_cu": 43, "H_cu, new since 26.08": 1,
               "scip-lab held-out": 26, "scip-lab held-out in H_cu unseen": 14,
               "scip-lab held-out in W_SCIP unseen": 26}
# D-035 § Disclosure: the SCIP lab's 26 held-out instances (a private side project's `sets/heldout.csv`, commit 08a8708 of
# 2026-10-31; I-TREA II's screening instances where SCIP 10.0.2 alone found no solution in 300 s, never used in
# development), run there on 2026-10-31 with SCIP master alone. Their overlap with H_cu-unseen and W_SCIP-unseen is
# printed by the tool; whether they count as "seen" is prereg-v2's to state (no set changes here).
SCIP_LAB_HELDOUT = ("academictimetablesmall", "bab2", "bab6", "brazil3", "cmflsp50-24-8-8", "dws008-01", "ex10",
                    "germanrr", "gfd-schedulen180f7d50m30k18", "highschool1-aigio", "irish-electricity",
                    "neos-1354092", "neos-3216931-puriri", "neos-3555904-turama", "neos-4532248-waihi",
                    "neos-5049753-cuanza", "neos-5104907-jarama", "neos-5114902-kasavu", "ns1116954", "ns1952667",
                    "peg-solitaire-a3", "physiciansched3-3", "rail02", "s250r10", "square47", "supportcase19")


def calibration_names() -> tuple[str, ...]:
    """D-020's 30-instance calibration sample (M4 runs A6F on it on 26.08 before prereg-v2)."""
    from itrea.analysis.mipfeas import SAMPLE
    return tuple(SAMPLE)


def exposed_names() -> tuple[str, ...]:
    """R33: the instances whose A6F outcome was seen before prereg-v2 — the calibration sample (M4) and M3's memory
    probe (`make_jobs.ITX_M3_INSTANCES`) — sorted."""
    from itrea.experiments.make_jobs import ITX_M3_INSTANCES
    return tuple(sorted(set(calibration_names()) | set(ITX_M3_INSTANCES)))


def screening_p300(runs: pd.DataFrame, names) -> dict[str, float]:
    """Berthold's P(300) of the screening run per instance (screen1, SCREEN, seed 900, 300 s, completed and not
    block-void); an instance with two such runs is an error (never one picked)."""
    r = runs[(runs["set"].astype(str) == "screen1") & (runs["arm"].astype(str) == "SCREEN") &
             (runs["seed"].astype(int) == 900) & np.isclose(runs["budget"].astype(float), 300.0) &
             (runs["status"].astype(str) == "completed")]
    if "block_void" in r.columns:
        r = r[~r["block_void"].astype(bool)]
    if "synthetic" in r.columns:
        r = r[~r["synthetic"].astype(bool)]
    r = r[r["instance"].astype(str).isin(set(names))]
    dup = r["instance"][r["instance"].duplicated()].tolist()
    if dup:
        raise ValueError(f"several completed screening runs for {sorted(set(dup))[:5]}")
    return {str(n): float(p) for n, p in zip(r["instance"], r["pt"])}


def scip10_p300(gams_dir: str | Path, name: str, z: float, run: str = SCIP10_RUN) -> float:
    """Berthold's P(300) of GAMS's SCIP 10 trace of one instance (`run`: SCIP 10.1.0 on the GB10 in the October
    archive, D-035; `SCIP10_RUN_2608` = SCIP 10.0.1 on the Intel 285K in September's), against GAMS's z* (minimisation,
    as every MIPfeas instance)."""
    from itrea.analysis import metrics as M
    from itrea.analysis.mipfeas import read_gams_trc, trc_path, trc_points
    steps = M.best_steps(trc_points(read_gams_trc(trc_path(gams_dir, name, run))), 1)
    return float(M.primal_integral(steps, z, 1, 300.0).value)


def derive(names233, dev_names, pi: pd.DataFrame, z: dict[str, float], p300: dict[str, float],
           p300_fallback: dict[str, float], solu: dict, instance_paths: dict[str, str] | None = None,
           does_not_fit=DOES_NOT_FIT, seed: int = STRATA_SEED, exposed=None,
           pi_2608: pd.DataFrame | None = None) -> pd.DataFrame:
    """The strata table (module docstring). `pi`: the October primalintegral.csv indexed by name, in the file's row
    order (columns cuopt, scip); `p300`: the screening's P(300); `p300_fallback`: GAMS SCIP 10.1.0's P(300) for
    instances without a screening run (every instance must have one of the two, else ValueError); `solu`: MIPLIB's
    solu entries; `exposed`: R33's exposed names (default `exposed_names()`); `pi_2608`: September's
    primalintegral.csv (column cuopt-gb10) for the 26.08 columns beside (NaN / False without it)."""
    exposed = set(exposed_names() if exposed is None else exposed)
    names233 = list(names233)
    the233 = set(names233)
    if len(the233) != 233:
        raise ValueError(f"{len(the233)} names, not MIPfeas's 233")
    missing = sorted(the233 - set(pi.index))
    if missing:
        raise ValueError(f"no published P for {missing[:5]}")
    order = [n for n in pi.index if n in the233]           # primalintegral.csv's row order
    devs = set(dev_names) & the233
    rows = {}
    for n in order:
        pc = float(pi.loc[n, CUOPT_COL])
        pc8 = float(pi_2608.loc[n, CUOPT_COL_2608]) if pi_2608 is not None and n in pi_2608.index else math.nan
        if n in p300:
            pw, src = p300[n], "screen1"
        elif n in p300_fallback:
            pw, src = p300_fallback[n], "gams-scip10"
        else:
            raise ValueError(f"{n}: no screening run and no SCIP 10 fallback")
        e = solu.get(n)
        kind = getattr(e, "kind", "") if e is not None else ""
        h = pc >= H_CU_MIN or pc >= NO_SOLUTION
        w = pw >= W_MIN
        rows[n] = dict(name=n, instance=(instance_paths or {}).get(n, f"data/miplib/inst/{n}.mps.gz"),
                       dev=n in devs, unseen=n not in devs, ref_kind=kind, z_star=float(z[n]) if n in z else math.nan,
                       r12=kind == "opt", p_cuopt=pc, H_cu=h, H_cu_p05=pc >= H_CU_P05, p300_scip=pw, w_source=src,
                       p_scip10=float(pi.loc[n, "scip"]) if "scip" in pi.columns else math.nan, W_SCIP=w,
                       W_only=w and not h, E=not (w or h), does_not_fit=n in set(does_not_fit),
                       decide=(n not in devs) and n not in set(does_not_fit), e_quartile=0, e_sample=False,
                       panel=False, panel_group="", tier="", t4=False, t5=False, exposed=n in exposed,
                       p_cuopt_2608=pc8, H_cu_2608=bool(pc8 >= H_CU_MIN or pc8 >= NO_SOLUTION))
    rng = np.random.default_rng(seed)

    def by_p(sel) -> np.ndarray:
        """The selected names in the file's order, stable-sorted by GAMS's cuOpt P."""
        lst = [n for n in order if sel(rows[n])]
        return np.array(sorted(lst, key=lambda n: rows[n]["p_cuopt"]), dtype=object) if lst else np.array([], object)
    e_pool = by_p(lambda r: r["E"] and r["decide"])
    for q, part in enumerate(np.array_split(e_pool, 4), start=1):
        for n in part:
            rows[n]["e_quartile"] = q
        if len(part) < E_PER_QUARTILE:
            raise ValueError(f"E quartile {q} has {len(part)} instances, fewer than {E_PER_QUARTILE}")
        for n in sorted(rng.choice(part, E_PER_QUARTILE, replace=False).tolist()):
            rows[n]["e_sample"] = True
    h_pool = by_p(lambda r: r["H_cu"] and r["decide"])
    groups = (("p05", lambda n: rows[n]["p_cuopt"] >= H_CU_P05),
              ("p01", lambda n: H_CU_MIN <= rows[n]["p_cuopt"] < H_CU_P05))
    for g, sel in groups:
        grp = np.array([n for n in h_pool if sel(n)], dtype=object)
        # D-035 § Addendum 2026-11-03 (the panel shortfall reading): a group with fewer than PANEL_PER_GROUP takes
        # all of them, with no draw (no generator call), so the next group draws next (the tool prints the shortfall)
        if len(grp) < PANEL_PER_GROUP:
            pick = grp.tolist()
        else:
            pick = rng.choice(grp, PANEL_PER_GROUP, replace=False).tolist()
        for n in sorted(pick):
            rows[n].update(panel=True, panel_group=g, t4=True, t5=True)
    for r in rows.values():
        if r["does_not_fit"]:
            continue
        if r["dev"]:
            r["tier"] = "T3"
        elif r["H_cu"]:
            r["tier"] = "T1"
        elif r["W_only"] or r["e_sample"]:
            r["tier"] = "T2"
        else:
            r["tier"] = "T3"
    df = pd.DataFrame([rows[n] for n in sorted(rows)], columns=list(COLUMNS))
    return df


def counts(df: pd.DataFrame) -> dict[str, int]:
    """The set sizes D-021 and D-035 state (D021_COUNTS' and D035_COUNTS' keys: with D-035's "printed beside" — no
    solution, the 26.08 H_cu and its overlap, the scip-lab's held-out instances) and the tiers', from a strata table."""
    b = {c: df[c].astype(bool) for c in BOOL_COLUMNS}
    un, fit = b["unseen"], ~b["does_not_fit"]
    out = {"the 233": len(df), "unseen": int(un.sum()), "H_cu": int(b["H_cu"].sum()),
           "H_cu unseen": int((b["H_cu"] & un).sum()), "H_cu_p05": int(b["H_cu_p05"].sum()),
           "H_cu_p05 unseen": int((b["H_cu_p05"] & un).sum()), "W_SCIP": int(b["W_SCIP"].sum()),
           "W_SCIP unseen": int((b["W_SCIP"] & un).sum()), "W-only unseen": int((b["W_only"] & un).sum()),
           "E unseen": int((b["E"] & un).sum()), "H_cu unseen after the list": int((b["H_cu"] & un & fit).sum()),
           "decide (unseen after the list)": int(b["decide"].sum()),
           "E unseen after the list": int((b["E"] & un & fit).sum()), "E-sample": int(b["e_sample"].sum()),
           "panel": int(b["panel"].sum()), "does not fit": int(b["does_not_fit"].sum()),
           "development among the 233": int(b["dev"].sum()), "R12-eligible (=opt=)": int(b["r12"].sum()),
           "W_SCIP from GAMS's SCIP 10": int(((df["w_source"] == "gams-scip10")).sum())}
    ex = b["exposed"]
    cal = df["name"].isin(set(calibration_names()))
    out.update({"exposed": int(ex.sum()), "exposed unseen": int((ex & un).sum()),
                "exposed in the decision set": int((ex & b["decide"]).sum()),
                "decide without the exposed": int((b["decide"] & ~ex).sum()),
                "H_cu decide without the exposed": int((b["H_cu"] & b["decide"] & ~ex).sum()),
                "calibration sample unseen": int((cal & un).sum()),
                "calibration sample in H_cu unseen": int((cal & un & b["H_cu"]).sum())})
    # D-035 § Rules, printed beside H_cu: "no solution" only (GAMS's cuOpt found none, p_cuopt = 2)
    nosol = b["H_cu"] & (df["p_cuopt"].astype(float) >= NO_SOLUTION)
    out.update({"H_cu no solution": int(nosol.sum()), "H_cu no solution, decide": int((nosol & b["decide"]).sum())})
    if "H_cu_2608" in df.columns:                             # D-035: the 26.08 reading beside, and the overlap
        h8, h = df["H_cu_2608"].astype(bool), b["H_cu"]
        out.update({"H_cu_2608": int(h8.sum()), "H_cu_2608 unseen": int((h8 & un).sum()),
                    "H_cu_2608 unseen after the list": int((h8 & b["decide"]).sum()),
                    "H_cu, also in H_cu_2608": int((h8 & h).sum()), "H_cu_2608, left H_cu": int((h8 & ~h).sum()),
                    "H_cu, new since 26.08": int((~h8 & h).sum()),
                    "H_cu decide, also in H_cu_2608": int((h8 & h & b["decide"]).sum()),
                    "H_cu decide, new since 26.08": int((~h8 & h & b["decide"]).sum()),
                    "H_cu_2608 decide, left H_cu": int((h8 & ~h & b["decide"]).sum())})
    lab = df["name"].isin(set(SCIP_LAB_HELDOUT))              # D-035 § Disclosure
    out.update({"scip-lab held-out": int(lab.sum()),
                "scip-lab held-out in H_cu unseen": int((lab & b["H_cu"] & un).sum()),
                "scip-lab held-out in W_SCIP unseen": int((lab & b["W_SCIP"] & un).sum())})
    for t in TIERS:
        out[t] = int((df["tier"] == t).sum())
    for g in ("p05", "p01"):
        out[f"panel {g}"] = int((df["panel_group"] == g).sum())
    return out


def write_strata(df: pd.DataFrame, path: str | os.PathLike = STRATA_CSV) -> str:
    """Write the table deterministically (booleans 0 / 1, %.17g floats); returns the file's sha256."""
    out = df[list(COLUMNS)].copy()
    for c in BOOL_COLUMNS:
        out[c] = out[c].astype(bool).astype(int)
    out = out.sort_values("name", kind="mergesort").reset_index(drop=True)
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    out.to_csv(tmp, index=False, float_format="%.17g", lineterminator="\n")
    os.replace(tmp, p)
    return file_sha256(p)


def file_sha256(path: str | os.PathLike) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_strata(path: str | os.PathLike = STRATA_CSV) -> pd.DataFrame:
    """The committed strata table (column `name`), booleans as bool, floats exactly as written (round trip)."""
    df = pd.read_csv(path, dtype={"name": str, "instance": str, "ref_kind": str, "w_source": str,
                                  "panel_group": str, "tier": str}, keep_default_na=False,
                     float_precision="round_trip",
                     na_values={c: ["", "nan"] for c in FLOAT_COLUMNS})
    legacy = "p_cuopt_2608" not in df.columns and "H_cu_2608" not in df.columns
    if legacy:
        # a table from before D-035 (`datasets/mipfeas_strata_2608.csv`, the one the A0 job files were written from):
        # its own p_cuopt / H_cu are the 26.08 ones
        df["p_cuopt_2608"], df["H_cu_2608"] = df["p_cuopt"], df["H_cu"]
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    for c in BOOL_COLUMNS:
        df[c] = df[c].astype(int).astype(bool)
    df["e_quartile"] = df["e_quartile"].astype(int)
    out = df[list(COLUMNS)].copy()
    # which GAMS cuOpt column `p_cuopt` holds: "26.08" (a table from before D-035, or one written back from it, where
    # p_cuopt equals p_cuopt_2608 on every row) or "26.10" (D-035's October column, which differs on 232 of 233)
    same = bool(((out["p_cuopt"] == out["p_cuopt_2608"]) | (out["p_cuopt"].isna() & out["p_cuopt_2608"].isna())).all())
    out.attrs["cuopt_source"] = CUOPT_SOURCE_2608 if (legacy or same) else CUOPT_SOURCE
    return out


def names_where(df: pd.DataFrame, **flags) -> list[str]:
    """Names (sorted) whose boolean columns equal the given values, e.g. names_where(df, decide=True, H_cu=True)."""
    m = pd.Series(True, index=df.index)
    for k, v in flags.items():
        m &= (df[k] == v)
    return sorted(df.loc[m, "name"].tolist())
