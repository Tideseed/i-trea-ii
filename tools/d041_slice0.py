"""D-041 slice 0: offline supply replay on part B stage 1's A9 runs (traces/raw/itx-t1, already read).

For each of the 15 A9 runs: the EA's own (`source: self`) incumbent stream (ea.events.jsonl) against cuOpt's own stream
(cuopt.events.jsonl, kind incumbent), both as best-so-far in the problem's sense (run.json problem.sense: +1 minimise,
-1 maximise). The share of [0, T] during which the EA's best is strictly better than cuOpt's best (cuOpt with no incumbent
counts as +inf) is the EA's "supply" to a two-way cuOpt. Rule (D-041 § 3): go on with A10 if the share is >= 10 % on
>= 4 of 15 instances; otherwise stop A10 and write the A10s addendum. An UPPER bound: SCIP seeded the EA in these runs.

    python tools/d041_slice0.py [--json]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN_GLOB = "*__A9@v1c2610__s2000__600s__*"
T = 600.0
SHARE_MIN, N_MIN = 0.10, 4


def stream(path: Path, source: str | None = None) -> list[tuple[float, float]]:
    out = []
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        e = json.loads(line)
        if e.get("kind") != "incumbent" or e.get("obj") is None:
            continue
        if source is not None and e.get("source") != source:
            continue
        out.append((float(e["t"]), float(e["obj"])))
    return sorted(out)


def best_so_far(events: list[tuple[float, float]], sense: int) -> list[tuple[float, float]]:
    """Step function (t, best value in minimisation units)."""
    out, b = [], math.inf
    for t, o in events:
        v = sense * o
        if v < b:
            b = v
            out.append((t, b))
    return out


def share_better(ea: list[tuple[float, float]], cu: list[tuple[float, float]], t_end: float = T) -> float:
    """Share of [0, t_end] where the EA's best (minimisation units) is strictly below cuOpt's best."""
    times = sorted({0.0, t_end} | {t for t, _ in ea if t < t_end} | {t for t, _ in cu if t < t_end})

    def at(steps, t):
        v = math.inf
        for s, b in steps:
            if s <= t:
                v = b
            else:
                break
        return v

    tot = 0.0
    for a, b in zip(times, times[1:]):
        if at(ea, a) < at(cu, a):
            tot += b - a
    return tot / t_end


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    rows = []
    for d in sorted((ROOT / "traces" / "raw" / "itx-t1").glob(RUN_GLOB)):
        if not d.is_dir():
            continue
        rj = json.loads((d / "run.json").read_text())
        sense = int((rj.get("problem") or {}).get("sense") or 1)
        ea = best_so_far(stream(d / "ea.events.jsonl", "self"), sense)
        cu = best_so_far(stream(d / "cuopt.events.jsonl"), sense)
        rows.append(dict(instance=rj.get("name") or d.name.split("__")[0], share=round(share_better(ea, cu), 4),
                         ea_self_incumbents=len(ea), cuopt_incumbents=len(cu),
                         ea_best=(sense * ea[-1][1]) if ea else None, cuopt_best=(sense * cu[-1][1]) if cu else None))
    n_go = sum(r["share"] >= SHARE_MIN for r in rows)
    verdict = "GO (A10)" if n_go >= N_MIN else "STOP A10 (write the A10s addendum)"
    if a.json:
        print(json.dumps(dict(n_runs=len(rows), n_share_ge_10pct=n_go, verdict=verdict, rows=rows), indent=1))
    else:
        for r in rows:
            print(f"{r['instance']:26s} share {r['share']:.3f}  EA self inc {r['ea_self_incumbents']:3d}  cuOpt inc "
                  f"{r['cuopt_incumbents']:3d}  EA best {r['ea_best']}  cuOpt best {r['cuopt_best']}")
        print(f"{n_go} of {len(rows)} with share >= {SHARE_MIN:.0%} -> {verdict}")
    return 0 if len(rows) == 15 else 2


if __name__ == "__main__":
    sys.exit(main())
