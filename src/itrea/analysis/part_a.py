"""Part A's confirmatory reading (D-036 § 2–3, D-038, D-039), one look at a time.

Inputs: `datasets/runs.parquet` (sets `pa-look<k>` = {A9@pa, A6F@pa} and `pa-look<k>-a0` = A0@pa), the frozen pool
`datasets/hard_pool.csv` (test side, `look1`, `w_scip`, `w_cuopt`, `stratum`, `p_degenerate`) and the frozen references
(every part-A run must carry `ref_frozen`).

Rules, each from the record named:
- **Completeness (D-039 § 4.2–4.3):** every (instance, seed) of the look has exactly one valid run of each of A9, A6F,
  A0 (`completed`, or `failed` = a crash kept and truncated, D-002 §6; voided attempts are not in runs.parquet). A
  missing one is allowed only for a block the pool skipped after two voids, listed explicitly from the pool log's
  `blocks_skipped_cause` (`skipped=`), and is then reported "n of N". Any other gap → `IncompleteLook`, no reading.
- **Validity:** every arm hashes to its registered run hash (`RUN_HASHES`); references frozen; harness = the resolved
  `ext` dict; split test; seeds 1000 / 1001; T = 300 s; no kept run with `block_void` / `gpu_void` / `pre_t0`, NaN P,
  unchecked or missing incumbents; no run in the look's sets outside the look; pool and reference files pinned by hash.
- **P-test membership (D-039 § 2, D-002 §4/§6):** a weak instance enters the P test only if it is not in the feasibility
  stratum and not P-degenerate; the others are read on time to first feasible (descriptive).
- **d (D-039 § 4.4):** `stats.effect_d` with the floor **ε = 0.2** (D-021 part A), seeds averaged on common seeds; an
  instance leaves a comparison only if both arms have P = 1 on all seeds (`stats.instance_effects`).
- **Endpoints:** SCIP side = A9 vs A0 on W_SCIP (P-testable) — **the confirmable claim**; cuOpt side = A9 vs A6F on
  W_cuOpt (P-testable) — read by the same rule, labelled descriptive (D-039 § 2: n = 3, smallest exact p 1/8).
- **Per-endpoint rule (D-036 § 3):** *supported* = one-sided exact Wilcoxon signed-rank p ≤ 0.025 (exact by enumeration
  of the 2^k sign patterns over the non-zero d, average ranks for ties) AND the one-sided 97.5 % percentile-bootstrap
  lower bound of mean d > 0 (10,000 resamples, seed 20261005); *arm worse* = whole 95 % interval below 0; *negative* =
  whole 95 % interval below +0.05; *inconclusive* otherwise. (Order: arm worse, supported, negative, inconclusive.)
- **Guard (D-036 § 3):** point mean d ≥ −0.05 against A0 and against A6F over every P-testable look instance.
- **Joint verdict:** intersection–union of the two endpoints (D-036 § 2), declared unreachable in advance (D-038).
- **Enlargement (D-036 § 3):** look 2 runs iff at least one endpoint is inconclusive and neither is negative / arm worse.
- **Sensitivities (D-039 § 5):** SCIP side without PGLib; without the development instances' group / family mates.

    PYTHONPATH=src python -m itrea.analysis.part_a --look 1 [--write-verdict]
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from itrea.analysis import stats as S
from itrea.paths import DATASETS

EPS_FLOOR = 0.2                 # D-039 § 4.4 (D-021 part A: 60 γ-seconds / 300 s)
ALPHA_ONE_SIDED = 0.025         # D-036 § 3, per endpoint per look
GUARD = -0.05
SEEDS = (1000, 1001)
BUDGET = 300.0
A9_RUN_HASH = "f345de0ab936"    # AGENTS.md: A9 run hash of frozen-v2 under ext
A6F_RUN_HASH = "82a371305f88"   # A6F under ext (D-030 / W_cuOpt labels)
A0_RUN_HASH = "87a5b2ec8ab0"    # pair.run_hash of jobs/pa-look1-a0.jsonl's A0@pa (Fable 5.2 reader review M2)
RUN_HASHES = {"A9@pa": A9_RUN_HASH, "A6F@pa": A6F_RUN_HASH, "A0@pa": A0_RUN_HASH}
POOL_SHA256 = "d6268dfe9e82cb1377b1d417eb9ba2ec2ee87e7f90782a81ddfd3c3b505dd6dc"   # hard_pool.csv at prereg-v2
REFERENCE_SHA256 = "d128af2ed812bb99c54baab4894cd3174b3ed11b0f8662e29a662b4aa76bd313"   # frozen 2026-11-18 (D-039 § 1)


def _ext_harness() -> str:
    from itrea.experiments import pair
    return json.dumps(pair.resolve_harness("ext"), sort_keys=True, default=str)   # build_runs' serialisation
ARMS = {"A9": "A9@pa", "A6F": "A6F@pa", "A0": "A0@pa"}
DEV_MATES = ("ca__Scenario400_reserves_0", "ca__Scenario400_reserves_5", "rail02")   # D-039 § 5
KEPT_STATUSES = ("completed", "failed")   # D-002 §6: a crashed run is kept, truncated at the crash (P to T)


class IncompleteLook(RuntimeError):
    pass


# ------------------------------------------------------------------------------------------------ statistics
def wilcoxon_one_sided_exact(d) -> dict:
    """One-sided (greater) Wilcoxon signed-rank on the non-zero d, exact by enumerating every sign pattern (average
    ranks for tied |d|). p = P(W+ >= observed) under H0. Refuses k > 22 (4M patterns)."""
    d = np.asarray(d, dtype=np.float64)
    d = d[np.isfinite(d)]
    nz = d[d != 0.0]
    k = int(nz.size)
    if k == 0:
        return dict(n=int(d.size), n_nonzero=0, w_plus=math.nan, p=1.0, method="none")
    if k > 22:
        raise ValueError(f"exact enumeration refused at k = {k}")
    ranks = pd.Series(np.abs(nz)).rank(method="average").to_numpy()
    w_obs = float(ranks[nz > 0].sum())
    signs = np.array(list(itertools.product((0.0, 1.0), repeat=k)))
    w_all = signs @ ranks
    p = float(np.mean(w_all >= w_obs - 1e-12))
    return dict(n=int(d.size), n_nonzero=k, w_plus=w_obs, p=p, method="exact-enumeration")


def decide_one_sided(p: float, lo975: float, lo95: float, hi95: float) -> str:
    """D-036 § 3's words: arm worse, supported, negative, inconclusive (in that order)."""
    if any(isinstance(v, float) and math.isnan(v) for v in (p, lo975, lo95, hi95)):
        return S.INCONCLUSIVE
    if hi95 < 0:
        return S.ARM_WORSE
    if p <= ALPHA_ONE_SIDED and lo975 > 0:
        return S.SUPPORTED
    if hi95 < S.MARGIN:
        return S.NEGATIVE
    return S.INCONCLUSIVE


def read_endpoint(eff: pd.DataFrame) -> dict:
    """eff: stats.instance_effects output. Excluded rows (both P = 1) leave; returns the reading."""
    use = eff[~eff["excluded"].astype(bool)]
    d = use["d"].to_numpy(dtype=float)
    w = wilcoxon_one_sided_exact(d)
    b95 = S.bootstrap_mean(d, level=0.95)          # [2.5 %, 97.5 %]: lo = the one-sided 97.5 % lower bound
    verdict = decide_one_sided(w["p"], b95["lo"], b95["lo"], b95["hi"])
    return dict(n=int(len(use)), n_excluded_both_p1=int(eff["excluded"].astype(bool).sum()), mean_d=b95["mean"],
                lo95=b95["lo"], hi95=b95["hi"], wilcoxon=w, verdict=verdict,
                per_instance=use[["instance", "n_seeds", "p_arm", "p_ctrl", "d"]].round(6).to_dict("records"))


# ------------------------------------------------------------------------------------------------ data
def skipped_from_status(paths) -> set[tuple[str, str]]:
    """(set, block) of every block a pool gave up, from its status JSON files' `skipped` list (never free text)."""
    out = set()
    for p in paths:
        d = json.loads(Path(p).read_text())
        for s in d.get("skipped") or []:
            out.add((str(s["set"]), str(s["block"])))
    return out


def load(look: int, runs: pd.DataFrame, pool: pd.DataFrame, skipped: set[tuple[str, str]] = frozenset()
         ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(valid part-A runs of the look, the look's test rows, validity report). Raises IncompleteLook."""
    if look != 1:
        raise IncompleteLook("look 2 is not implemented yet: it reads all 32 over both looks' sets, after a look-1 "
                             "verdict with enlarge_to_look2 (Fable 5.2 reader review L1)")
    test = pool[pool["side"] == "test"].copy()
    if len(test) != 32 or int(test["look1"].astype(bool).sum()) != 27:
        raise IncompleteLook(f"pool has {len(test)} test / {int(test['look1'].astype(bool).sum())} look-1 rows, "
                             f"not 32 / 27")
    rows = test[test["look1"].astype(bool) == (look == 1)]
    sets = {f"pa-look{look}", f"pa-look{look}-a0"}
    r = runs[runs["set"].isin(sets) & ~runs["synthetic"].fillna(False).astype(bool)].copy()
    rep: dict = dict(look=look, instances=int(len(rows)), runs=int(len(r)))
    bad = r[r["harness"].astype(str) != _ext_harness()]
    if len(bad):
        raise IncompleteLook(f"{len(bad)} part-A run(s) without harness ext")
    out_look = sorted(set(r["instance"].astype(str)) - set(rows["instance"].astype(str)))
    if out_look:
        raise IncompleteLook(f"runs in the look's sets on instances outside look {look}: {out_look[:5]}")
    if not (r["split"].astype(str) == "test").all():
        raise IncompleteLook("part-A runs with a split other than test")
    if not r["seed"].isin(SEEDS).all() or not (r["budget"].astype(float) == BUDGET).all():
        raise IncompleteLook("part-A runs outside seeds 1000/1001 or T = 300 s")
    valid = r[r["status"].astype(str).isin(KEPT_STATUSES)]
    flags = [c for c in ("block_void", "gpu_void", "pre_t0") if c in valid.columns]
    for c in flags:
        if valid[c].fillna(False).astype(bool).any():
            raise IncompleteLook(f"a kept part-A run carries {c}")
    if valid["pt"].isna().any():
        raise IncompleteLook("a kept part-A run has no P (NaN pt)")
    if "n_inc_unchecked" in valid and (valid["n_inc_unchecked"].fillna(0).astype(int) != 0).any():
        raise IncompleteLook("a kept part-A run has unchecked incumbents (D-037)")
    if "incumbents_missing" in valid and (valid["incumbents_missing"].fillna("").astype(str) != "").any():
        raise IncompleteLook("a kept part-A run has missing incumbent records")
    if not valid["ref_frozen"].fillna(False).astype(bool).all():
        raise IncompleteLook("a part-A run has no frozen reference: freeze datasets/reference.csv first (D-039 § 1)")
    for lab, h in RUN_HASHES.items():
        hs = set(valid.loc[valid["arm"] == lab, "run_hash"].astype(str))
        if hs and hs != {h}:
            raise IncompleteLook(f"{lab}: run hash {sorted(hs)} != registered {h}")
    missing, skip_used = [], []
    for inst in rows["instance"].astype(str):
        for sd in SEEDS:
            for lab in ARMS.values():
                gv = valid[(valid["instance"] == inst) & (valid["seed"] == sd) & (valid["arm"] == lab)]
                if len(gv) > 1:
                    raise IncompleteLook(f"{inst} s{sd} {lab}: {len(gv)} kept runs")
                if len(gv) == 0:
                    set_ = f"pa-look{look}" + ("-a0" if lab == ARMS["A0"] else "")
                    blk = f"{inst}__s{sd}__{set_}"
                    if (set_, blk) in skipped:
                        others = valid[(valid["set"] == set_) & (valid["block"].astype(str) == blk)]
                        if len(others):         # a skipped block keeps none of its arms
                            raise IncompleteLook(f"{blk} is listed as skipped but has kept runs")
                        skip_used.append(f"{inst} s{sd} {lab}")
                    else:
                        missing.append(f"{inst} s{sd} {lab}")
    if missing:
        raise IncompleteLook(f"look {look} incomplete: {len(missing)} (instance, seed, arm) without a valid run, "
                             f"e.g. {missing[:5]} (D-039 § 4.2: no reading of an incomplete look)")
    rep["skipped_twice_void"] = skip_used
    rep["kept_failed"] = int((valid["status"].astype(str) == "failed").sum())
    return valid, rows, rep


def ptestable(rows: pd.DataFrame) -> pd.Series:
    return (rows["stratum"].astype(str) != "miplib_feas") & ~rows["p_degenerate"].fillna(False).astype(bool)


def effects(valid: pd.DataFrame, names, arm: str, ctrl: str) -> pd.DataFrame:
    sub = valid[valid["instance"].isin(set(names))].copy()
    sub["arm_key"] = sub["arm"].astype(str)
    return S.instance_effects(sub, ARMS[arm], ARMS[ctrl], value="pt", arm_col="arm_key", floor=EPS_FLOOR)


def time_to_first(valid: pd.DataFrame, names) -> list[dict]:
    """Descriptive time to first feasible (censored at T) per non-P-testable weak instance, per arm (seed medians)."""
    out = []
    for n in sorted(names):
        g = valid[valid["instance"] == n]
        row = dict(instance=n)
        for k, lab in ARMS.items():
            x = g[g["arm"] == lab]
            t = np.where(x["t_first_event"].fillna(False).astype(bool), x["t_first"].astype(float), BUDGET)
            row[f"t_first_{k}"] = float(np.median(t)) if len(t) else math.nan
        out.append(row)
    return out


def read_look(look: int, runs: pd.DataFrame, pool: pd.DataFrame, skipped: set[tuple[str, str]] = frozenset()
              ) -> dict:
    valid, rows, rep = load(look, runs, pool, skipped)
    pt = ptestable(rows)
    names_pt = set(rows.loc[pt, "instance"].astype(str))
    w_scip = set(rows.loc[rows["w_scip"].astype(bool), "instance"].astype(str))
    w_cu = set(rows.loc[rows["w_cuopt"].astype(bool), "instance"].astype(str))
    pg = set(rows.loc[rows["stratum"].astype(str) == "pglib", "instance"].astype(str))
    scip = read_endpoint(effects(valid, w_scip & names_pt, "A9", "A0"))
    cuopt = read_endpoint(effects(valid, w_cu & names_pt, "A9", "A6F"))
    cuopt["label"] = "descriptive (D-039 § 2: too few P-testable W_cuOpt for the exact test to reject)"
    guard = {}                       # D-039 addendum: decided on the P-testable look instances; all-instance printed
    for ctrl in ("A0", "A6F"):
        e = effects(valid, names_pt, "A9", ctrl)
        e = e[~e["excluded"].astype(bool)]
        m = float(e["d"].mean()) if len(e) else math.nan
        ea = effects(valid, set(rows["instance"].astype(str)), "A9", ctrl)
        ea = ea[~ea["excluded"].astype(bool)]
        guard[ctrl] = dict(n=int(len(e)), mean_d=m, ok=bool(m >= GUARD) if not math.isnan(m) else False,
                           all_instances=dict(n=int(len(ea)), mean_d=float(ea["d"].mean()) if len(ea) else math.nan))
    decisions = [scip["verdict"], cuopt["verdict"]]
    enlarge = (S.INCONCLUSIVE in decisions) and not any(v in (S.NEGATIVE, S.ARM_WORSE) for v in decisions)
    sens = dict(
        scip_without_pglib=read_endpoint(effects(valid, (w_scip & names_pt) - pg, "A9", "A0")),
        scip_without_dev_mates=read_endpoint(effects(valid, (w_scip & names_pt) - set(DEV_MATES), "A9", "A0")))
    for v in sens.values():
        v.pop("per_instance", None)
    return dict(validity=rep, scip_side=scip, cuopt_side=cuopt, guard=guard,
                joint=S.intersection_union(decisions) + " (declared unreachable in advance, D-038)",
                scip_component_claim=scip["verdict"], enlarge_to_look2=bool(look == 1 and enlarge),
                not_p_testable_weak=time_to_first(valid, (w_scip | w_cu) - names_pt), sensitivities=sens,
                rules=dict(eps_floor=EPS_FLOOR, alpha_one_sided=ALPHA_ONE_SIDED, guard=GUARD,
                           boot=dict(n=S.N_BOOT, seed=S.BOOT_SEED)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="part A reading of one look (D-036, D-038, D-039)")
    ap.add_argument("--look", type=int, choices=(1, 2), required=True)
    ap.add_argument("--runs", default=str(DATASETS / "runs.parquet"))
    ap.add_argument("--pool", default=str(DATASETS / "hard_pool.csv"))
    ap.add_argument("--write-verdict", action="store_true", help="write datasets/look<k>_verdict.json")
    ap.add_argument("--pool-status", nargs="*", default=[], help="the look's pool status JSON files (their "
                                                                   "`skipped` blocks are the only excused gaps)")
    a = ap.parse_args(argv)
    try:
        import hashlib
        if hashlib.sha256(Path(a.pool).read_bytes()).hexdigest() != POOL_SHA256:
            raise IncompleteLook(f"{a.pool} is not the pool registered at prereg-v2 ({POOL_SHA256[:12]})")
        ref = DATASETS / "reference.csv"
        if REFERENCE_SHA256 is None or not ref.exists() or \
                hashlib.sha256(ref.read_bytes()).hexdigest() != REFERENCE_SHA256:
            raise IncompleteLook("datasets/reference.csv is missing or not the frozen one (D-039 § 1)")
        res = read_look(a.look, pd.read_parquet(a.runs), pd.read_csv(a.pool), skipped_from_status(a.pool_status))
        res["inputs"] = dict(pool_sha256=POOL_SHA256, reference_sha256=REFERENCE_SHA256)
    except IncompleteLook as e:
        print(f"no reading: {e}")
        return 2
    js = json.dumps(res, indent=1, default=float)
    print(js)
    if a.write_verdict:
        out = Path(DATASETS / f"look{a.look}_verdict.json")
        if out.exists():
            print(f"refused: {out} exists (a verdict is written once)")
            return 2
        out.write_text(js + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
