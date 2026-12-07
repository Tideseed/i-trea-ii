"""D-024 (b): part B stage 1's single futility-only hint, read ONCE when stage 1 is complete.

Stage 1 on D-035's strata (cuOpt 26.10) = the 15 instances of `make_jobs.v1_stage1_mask` on the registered strata file
(sha256 `STRATA_SHA256`; the panel, which holds the one H_cu-unseen instance without a cuOpt solution), × {A9, A6F} at
seed 2000, harness `itx1`, T = 600 s, set `itx-t1`, variant `v1c2610` (`jobs/itx-t1-stage1.jsonl`).

**Hint** = ratio of means of call-clock `pt_gams`, A9 / A6F, over the 15 ≤ 0.95. Decided **with** the R33-exposed
instances; reported with and without them, and with the pairs that hold a `failed` run excluded beside it.

Run selection = stage 2's (`itx_report.select` with `registered_values()`: status completed / failed, not block-void,
the registered itx1 harness and A9's frozen-v2 base hash, intact incumbents), so stage 1's pairs are the ones stage 2
pools (D-024 (c), (e)). A9 failures are A9 outcomes (R29): a kept `failed` run enters with its `pt_gams` (2.0 when it
found nothing). One run hash, prereg tag and split `ext` per arm. The void log `traces/raw/itx-t1/void.jsonl` must hold
no moved-aside stage-1 run whose status before was completed / failed (a silent redraw, R29).

**INCOMPLETE** = a stage-1 block the pool skipped after its requeue (exact `(set, block)` from the pool status files):
only the skipped blocks are printed, no ratio (D-024 names no consequence; Berk decides). Any other gap refuses.

**Read once:** the reader refuses if `datasets/itx_stage1_hint.json` exists, and writes it on its first reading
(verdict HINT / NO HINT / INCOMPLETE). An INCOMPLETE verdict also consumes the file: removing it for a later complete
reading is Berk's step, recorded with a date. cuOpt 26.10 is enforced by the pool (`--expect-cuopt` / the job's
`cuopt` field) and the variant label; runs.parquet has no cuOpt-version column. The reader must be committed before it
reads (its `git_rev` is HEAD). A0 coverage (`itx-a0`, A0@v1 seed 2000) is reported, not gated.

Consequence (D-024 (c)–(e)): HINT → stage 2 (the rest of T1 and T2); NO HINT → v1's external minimum is not evaluated
for this configuration and the 15 join the exposed list. Futility-only: a hint is not a result. D-024's simulated
P(hint) figures were for n = 25 (26.08 strata); here n = 15 (D-039 addendum 2, 2026-11-18).

    PYTHONPATH=src python -m itrea.analysis.itx_hint --pool-status logs/pool-status-1117b.json logs/pool-status-1118a-stage1.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from itrea.paths import DATASETS, ROOT

SET, SEED, BUDGET, VARIANT = "itx-t1", 2000, 600.0, "v1c2610"
ARMS = {"A9": f"A9@{VARIANT}", "A6F": f"A6F@{VARIANT}"}
HINT_RATIO = 0.95
OUT = DATASETS / "itx_stage1_hint.json"
STRATA_SHA256 = "04b421521d12966054961216c2cf4eaa567e3216209c85ac335c576ced08dab8"   # D-035 / D-036 § 4
JOB_FILE = ROOT / "jobs" / "itx-t1-stage1.jsonl"
VOID_LOG = ROOT / "traces" / "raw" / SET / "void.jsonl"


class NoReading(RuntimeError):
    pass


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def stage1_names() -> list[str]:
    """The 15, from the registered strata file; must equal the job file's names."""
    from itrea.analysis.itx_strata import STRATA_CSV, read_strata
    from itrea.experiments import make_jobs as mj
    if _sha(STRATA_CSV) != STRATA_SHA256:
        raise NoReading(f"{STRATA_CSV} is not the registered strata file ({STRATA_SHA256[:12]})")
    df = read_strata(STRATA_CSV)
    names = sorted(df.loc[mj.v1_stage1_mask(df), "name"].astype(str))
    jobs = sorted({json.loads(l)["name"] for l in JOB_FILE.read_text().splitlines() if l.strip()})
    if len(names) != 15 or names != jobs:
        raise NoReading(f"stage-1 set mismatch: strata {len(names)}, job file {len(jobs)}")
    return names


def exposed_names() -> set[str]:
    from itrea.analysis.itx_strata import STRATA_CSV, read_strata
    df = read_strata(STRATA_CSV)
    return set(df.loc[df["exposed"].astype(bool), "name"].astype(str))


REDRAW_REASONS = ("rerun-failed", "split block")   # moves that redraw a kept outcome (R29); a registered void
                                                    # cause moving a finished sibling aside is an ordinary requeue


def _stage1_block(d: dict, names: list[str]) -> bool:
    blocks = {f"{n}__s{SEED}__{SET}" for n in names}
    return str(d.get("block", "")) in blocks and str(d.get("arm", "")) in ARMS.values()


def silent_redraws(void_log: Path, names: list[str]) -> list[str]:
    """Moved-aside stage-1 runs (exact block and arm) whose status before was completed / failed AND whose move was
    a redraw (`--rerun-failed`, a split-block resume), which R29 forbids."""
    if not void_log.exists():
        return []
    out = []
    for line in void_log.read_text().splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if _stage1_block(d, names) and str(d.get("status_before")) in ("completed", "failed") \
                and str(d.get("reason", "")).startswith(REDRAW_REASONS):
            out.append(f"{d.get('run_id')}: {d.get('reason')}")
    return out


def requeues(void_log: Path, names: list[str]) -> list[dict]:
    if not void_log.exists():
        return []
    rows = [json.loads(l) for l in void_log.read_text().splitlines() if l.strip()]
    return [dict(run_id=d.get("run_id"), cause=str(d.get("reason", "")).split(":")[0],
                 reason=str(d.get("reason", ""))[:120], status_before=d.get("status_before"), at=d.get("at"))
            for d in rows if _stage1_block(d, names)]


def read_hint(runs: pd.DataFrame, names: list[str], exposed: set[str], skipped_blocks: set[str],
              registered: dict | None) -> dict:
    """skipped_blocks: exact block ids '<name>__s2000__itx-t1' the pool skipped."""
    from itrea.analysis.itx_report import select
    sel, why = {}, {}
    for k, lab in ARMS.items():
        sel[k], why[k] = select(runs[runs["set"] == SET], lab, SEED, BUDGET, registered=registered)
    rows, incomplete, refusals = [], [], []
    for n in names:
        blk = f"{n}__s{SEED}__{SET}"
        have = {k: (n in sel[k]) for k in ARMS}
        if blk in skipped_blocks:
            if any(have.values()):
                refusals.append(f"{blk} is listed as skipped but has a kept arm")
            incomplete.append(blk)
            continue
        for k in ARMS:
            if not have[k]:
                refusals.append(f"{n} {ARMS[k]}: no valid run ({'; '.join(why[k].get(n, [])) or 'not run'})")
        if all(have.values()):
            row = dict(instance=n, exposed=n in exposed)
            for k in ARMS:
                r = sel[k][n]
                row[k] = float(r["pt_gams"])
                row[f"{k}_status"] = str(r["status"])
                row[f"{k}_run_id"] = str(r["run_id"])
                if not math.isfinite(row[k]):
                    refusals.append(f"{n} {ARMS[k]}: pt_gams not finite")
            rows.append(row)
    extra = sorted(b for b in skipped_blocks if b.split("__s")[0] not in names)
    if extra:
        refusals.append(f"skipped blocks outside stage 1: {extra}")
    if refusals:
        raise NoReading("; ".join(refusals[:5]))
    prov = {}
    for k, lab in ARMS.items():
        rs = pd.DataFrame([sel[k][n] for n in names if n in sel[k]])
        for c in ("run_hash", "prereg_tag", "split"):
            vals = sorted(set(rs[c].astype(str))) if len(rs) else []
            if len(vals) > 1:
                raise NoReading(f"{lab}: more than one {c}: {vals}")
            prov[f"{k}_{c}"] = vals[0] if vals else None
        prov[f"{k}_base_hash"] = sorted(set(rs["base_hash"].astype(str))) if len(rs) else []
        prov[f"{k}_git_rev"] = sorted(set(rs["git_rev"].astype(str))) if len(rs) else []
        if prov[f"{k}_split"] not in (None, "ext"):
            raise NoReading(f"{lab}: split {prov[f'{k}_split']}, not ext")
    if incomplete:
        return dict(verdict="INCOMPLETE", skipped_blocks=incomplete, provenance=prov,
                    note="no ratio is printed on an incomplete stage 1; the consequence is Berk's (D-024 names none)")
    t = pd.DataFrame(rows)

    def ratio(sub: pd.DataFrame) -> dict:
        m9, m6 = float(sub["A9"].mean()), float(sub["A6F"].mean())
        if not (m6 > 0):
            raise NoReading("mean A6F pt_gams is not positive: the ratio is undefined")
        return dict(n=int(len(sub)), mean_pt_gams_A9=m9, mean_pt_gams_A6F=m6, ratio=m9 / m6,
                    a9_better=int((sub["A9"] < sub["A6F"]).sum()), a9_worse=int((sub["A9"] > sub["A6F"]).sum()),
                    ties=int((sub["A9"] == sub["A6F"]).sum()))

    w = ratio(t)
    no_fail = t[(t["A9_status"] != "failed") & (t["A6F_status"] != "failed")]
    return dict(rule=f"ratio of means of call-clock pt_gams A9/A6F over the {len(names)} <= {HINT_RATIO} "
                     f"(D-024 (b), decided with the exposed instances)",
                verdict="HINT" if w["ratio"] <= HINT_RATIO else "NO HINT", with_exposed=w,
                without_exposed=ratio(t[~t["exposed"]]) if (~t["exposed"]).any() else None,
                without_failed_pairs=ratio(no_fail) if len(no_fail) else None,
                kept_failed={k: int((t[f"{k}_status"] == "failed").sum()) for k in ARMS},
                provenance=prov, per_instance=t.round(6).to_dict("records"))


def a0_coverage(runs: pd.DataFrame, names: list[str]) -> str:
    a = runs[(runs["arm"].astype(str).str.startswith("A0@")) & (runs["seed"] == SEED)
             & runs["instance"].isin(names) & runs["status"].astype(str).isin(("completed", "failed"))]
    return f"{a['instance'].nunique()} of {len(names)}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="D-024 (b) stage-1 hint (read once)")
    ap.add_argument("--runs", default=str(DATASETS / "runs.parquet"))
    ap.add_argument("--pool-status", nargs="*", default=[], help="pool status files; their skipped blocks only")
    a = ap.parse_args(argv)
    if OUT.exists():
        print(f"refused: {OUT} exists (the hint is read once)")
        return 2
    from itrea.analysis.itx_report import registered_values
    skipped = set()
    for p in a.pool_status:
        for s in json.loads(Path(p).read_text()).get("skipped") or []:
            if s.get("set") == SET:
                skipped.add(str(s["block"]))
    try:
        names = stage1_names()
        redraw = silent_redraws(VOID_LOG, names)
        if redraw:
            raise NoReading(f"moved-aside stage-1 runs that had completed or failed (R29): {redraw[:3]}")
        runs = pd.read_parquet(a.runs)
        res = read_hint(runs, names, exposed_names(), skipped, registered_values())
    except NoReading as e:
        print(f"no reading: {e}")
        return 2
    res["requeues"] = requeues(VOID_LOG, names)
    res["a0_coverage"] = a0_coverage(runs, names)
    res["inputs"] = dict(runs_sha256=_sha(a.runs), strata_sha256=STRATA_SHA256, job_file_sha256=_sha(JOB_FILE),
                         void_log_sha256=_sha(VOID_LOG) if VOID_LOG.exists() else None,
                         pool_status={p: _sha(p) for p in a.pool_status},
                         git_rev=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True,
                                                text=True).stdout.strip(),
                         read_at=datetime.now().astimezone().isoformat(timespec="seconds"))
    js = json.dumps(res, indent=1, default=str, allow_nan=False)
    OUT.write_text(js + "\n")                      # written before printing: the reading is recorded once
    print(js)
    return 0


if __name__ == "__main__":
    sys.exit(main())
