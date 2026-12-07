"""D-042 stage 3b block 1 reading (rule: D-042 § 8 addendum 3). Raw streams; per instance: A9's best at 300 s and its
source (EA self / SCIP / cuOpt inside A9), EA generations and first-generation time, cuOpt's own best inside A9 vs
A6F (1b, seeds 3002 / 3003) and presolve, EA incumbents from cuOpt seeds, lp_decode counters. Win = A9 best beats
A6F on every 1b seed by > 1 % of cuOpt's value, or A9 has a solution where cuOpt alone has none. Kill if < 2 of 6.
    python tools/d042_s3b.py
"""
from __future__ import annotations

import glob
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ["fastxgemm-n3r23s5t6", "pb-grow22", "neos-4335793-snake", "cdma", "nag", "xmas10-2"]


def events(p):
    p = Path(p)
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def best(ev, s, T=300.0):
    inc = [e for e in ev if e.get("kind") == "incumbent" and e.get("obj") is not None and e["t"] <= T]
    return min(inc, key=lambda e: s * e["obj"]) if inc else None


def main():
    wins = 0
    for n in NAMES:
        ds = sorted(glob.glob(str(ROOT / f"traces/raw/d042-s3b/{n}__A9@*s3002__300s__*")))
        if not ds:
            print(n, "missing"); continue
        d = ds[-1]
        rj = json.loads(Path(d, "run.json").read_text())
        s = int((rj.get("problem") or {}).get("sense") or 1)
        st = {r: best(events(f"{d}/{r}.events.jsonl"), s) for r in ("cuopt", "solver", "ea")}
        ea_self = best([e for e in events(f"{d}/ea.events.jsonl") if e.get("source") == "self"], s)
        cands = [(r, e) for r, e in st.items() if e]
        top = min(cands, key=lambda t: s * t[1]["obj"]) if cands else None
        ctl = []
        for seed in (3002, 3003):
            for c in glob.glob(str(ROOT / f"traces/raw/d042-s1b/{n}__A6F@d042__s{seed}__300s__*")):
                b = best(events(f"{c}/cuopt.events.jsonl"), s)
                ctl.append(None if b is None else b["obj"])
        if top is None:
            win = False
        elif all(c is None for c in ctl):
            win = True
        else:
            win = all(c is None or s * top[1]["obj"] < s * c - 0.01 * abs(c) for c in ctl)
        wins += win
        try:
            es = json.loads(Path(d, "ea.summary.json").read_text())
        except FileNotFoundError:
            es = {}
        gens = [e for e in events(f"{d}/ea.events.jsonl") if e.get("kind") == "gen"]
        try:
            cs = json.loads(Path(d, "cuopt.summary.json").read_text())
        except FileNotFoundError:
            cs = {}
        lp = es.get("lp") if isinstance(es.get("lp"), dict) else {}
        print(json.dumps(dict(
            instance=n, status=rj.get("status"), WIN=win, a9_best=top and top[1]["obj"], a9_best_by=top and top[0],
            a9_best_t=top and round(top[1]["t"], 1), a9_best_source=top and top[1].get("source"),
            ea_self_best=ea_self and ea_self["obj"], ea_self_t=ea_self and round(ea_self["t"], 1),
            scip_best=st["solver"] and st["solver"]["obj"], cuopt_in_a9=st["cuopt"] and st["cuopt"]["obj"],
            a6f_1b=ctl, cuopt_presolve_a9=cs.get("presolve_s"), ea_generations=es.get("generations"),
            ea_first_gen_t=gens[0]["t"] if gens else None, ea_inc_from_cuopt=es.get("cuopt_injected"),
            n_ea_incumbents=es.get("n_incumbents"), lp_decode={k: lp.get(k) for k in list(lp)[:8]})))
    print(f"wins {wins} of {len(NAMES)} -> {'PASS (block 2)' if wins >= 2 else 'KILL'}")


if __name__ == "__main__":
    main()
