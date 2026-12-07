"""D-040 reading: cuOpt alone on A9's 3-thread A725 footprint (A6@d040) against cuOpt alone on F (A6F, stage 1) and cuOpt
inside A9 (stage 1), same instance and seed 2000, from the raw run directories (cuopt.events.jsonl first `incumbent` t;
cuopt.summary.json presolve_s / nodes). Applies D-040's reading rule and prints one verdict.

    python tools/d040_report.py
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "traces" / "raw"
NAMES = ("supportcase19", "neos-3216931-puriri", "dws008-01")
ARMS = {"A6": ("d040-a6", "A6@d040"), "A6F": ("itx-t1", "A6F@v1c2610"), "A9": ("itx-t1", "A9@v1c2610")}
FOOTPRINT_BOUND = 2.1           # D-040: the markshare2 node-rate bound of the smaller footprint
T = 600.0


def run_dir(set_: str, label: str, name: str) -> Path | None:
    hits = sorted(p for p in (RAW / set_).glob(f"{name}__{label}__s2000__600s__*") if p.is_dir())
    return hits[-1] if hits else None


def first_incumbent(d: Path) -> float:
    f = d / "cuopt.events.jsonl"
    if not f.exists():
        return math.nan
    ts = [json.loads(l)["t"] for l in f.read_text().splitlines() if l.strip() and json.loads(l).get("kind") == "incumbent"]
    return min(ts) if ts else math.inf


def summary(d: Path) -> dict:
    f = d / "cuopt.summary.json"
    s = json.loads(f.read_text()) if f.exists() else {}
    rj = json.loads((d / "run.json").read_text())
    return dict(status=rj.get("status"), presolve_s=s.get("presolve_s"), nodes=s.get("nodes"),
                settings=s.get("settings"))


def main() -> int:
    rows, missing = [], []
    for n in NAMES:
        row = dict(instance=n)
        for k, (set_, label) in ARMS.items():
            d = run_dir(set_, label, n)
            if d is None:
                missing.append(f"{n} {label}")
                continue
            row[f"t_first_{k}"] = first_incumbent(d)
            row[f"{k}"] = summary(d)
        rows.append(row)
    if missing:
        print(f"no reading: missing runs {missing}")
        return 2
    for r in rows:
        if r["A6"]["status"] != "completed":
            print(f"no reading: {r['instance']} A6 status {r['A6']['status']}")
            return 2
    cleared = all(r["t_first_A6"] <= FOOTPRINT_BOUND * r["t_first_A6F"] for r in rows)
    dws = next(r for r in rows if r["instance"] == "dws008-01")
    footprint = any(math.isinf(r["t_first_A6"]) for r in rows) or dws["t_first_A6"] > 300.0
    verdict = ("footprint cleared: the EA's GPU co-running is the cause" if cleared and not footprint else
               "footprint is the cause: A6F is an unequal-resource baseline for cuOpt's own stream" if footprint else
               "not isolated")
    for r in rows:
        print(f"{r['instance']:22s} first cuOpt incumbent (s): A6F {r['t_first_A6F']:.2f} | A6 (3 thr, A725) "
              f"{r['t_first_A6']:.2f} | inside A9 {r['t_first_A9']:.2f}   presolve_s A6F {r['A6F']['presolve_s']} "
              f"A6 {r['A6']['presolve_s']} A9 {r['A9']['presolve_s']}   threads A6 "
              f"{(r['A6']['settings'] or {}).get('num_cpu_threads')}")
    print(f"D-040 verdict: {verdict}")
    print(json.dumps(dict(verdict=verdict, rows=rows), default=lambda v: None if (isinstance(v, float) and
                                                                                      math.isinf(v)) else str(v)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
