"""D-039 § 1: freeze datasets/reference.csv for the 32 test instances of the frozen pool before any part-A run.

MIPLIB: the .solu value. PGLib / ML4CO: the best D-037-checked objective of the runs OUTSIDE part A on that instance
(SCREEN seeds 900/901, A6F@wcu seed 902, A6F@ref seed 903). Refuses if any test instance has no value or if a part-A
run (set pa-*) already exists in runs.parquet.

    PYTHONPATH=src python tools/part_a_references.py [--runs datasets/runs.parquet] [--out datasets/reference.csv]
"""
from __future__ import annotations

import argparse
import sys

import pandas as pd

from itrea.benchmarks import references as R

REF_ARMS = ("SCREEN", "A6F@wcu", "A6F@ref")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="datasets/runs.parquet")
    ap.add_argument("--pool", default="datasets/hard_pool.csv")
    ap.add_argument("--out", default="datasets/reference.csv")
    a = ap.parse_args(argv)
    runs = pd.read_parquet(a.runs)
    if runs["set"].astype(str).str.startswith("pa-").any():
        print("refused: part-A runs already exist; the references must be frozen before them (D-039)")
        return 2
    pool = pd.read_csv(a.pool)
    test = pool[pool["side"] == "test"]
    sense = runs.dropna(subset=["sense"]).groupby("instance")["sense"].first() if "sense" in runs else pd.Series()
    inst = pd.DataFrame(dict(instance=test["instance"].astype(str), set=test["set"].astype(str),
                             sense=test["instance"].map(sense).fillna(1).astype(int)))
    keep = runs[runs["arm"].isin(REF_ARMS) & (runs["status"].astype(str) == "completed")].copy()
    for c in ("block_void", "gpu_void"):                   # D-039 § 1: a voided top-up falls back to the other runs
        if c in keep:
            keep = keep[~keep[c].fillna(False).astype(bool)]
    if "synthetic" in keep:
        keep = keep[~keep["synthetic"].fillna(False).astype(bool)]
    ref = R.freeze_references(inst, keep, R.read_solu(), ref_arms=REF_ARMS)
    ref.loc[ref["source"].str.contains("A6F@ref"), "kind"] = "reference_run"
    missing = sorted(set(inst["instance"]) - set(ref["instance"]))
    if missing:
        print(f"refused: no reference for {missing}")
        return 2
    R.write_reference_csv(ref, a.out)
    print(f"{len(ref)} references -> {a.out}; kinds {ref['kind'].value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
