"""D-042 stage 1a reading rule (fixed in D-042 § Today before the runs) and the stage-1b job writer.

Reads traces/raw/d042-s1a/<name>__A6F@d042__s3001__120s__*/ (run.json, cuopt.events.jsonl) — raw incumbent stream as
cuOpt reported it (the D-037 checker runs later in build-runs; a class that rests on an incumbent the checker drops is
re-read then). Classes: N no solution in 120 s; L first solution > 30 s; G gap to best known >= 10 % at 120 s (FERC: no
reference -> first-to-last improvement >= 10 %); else easy. A failed run leaves.

    python tools/d042_s1.py            # print the table + verdict JSON
    python tools/d042_s1.py --write-1b # also write jobs/d042-s1b.jsonl (<= 6 survivors x seeds 3002, 3003 x 300 s)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import d042_jobs as J  # noqa: E402

BEST = {"polygonpack5-15": -55494687.65, "fastxgemm-n3r23s5t6": 174, "ns2124243": 77459.99, "nag": 930,
        "xmas10-2": -497, "gmut-76-50": -14171893.78, "sct1": -187.53, "milo-v12-6-r1-75-1": 1153756.40,
        "cdma": -2.48e16, "ger50-17-trans-pop-3t": 4038.44, "pb-grow22": -449536, "gasprod1-1": 291.18,
        "bppc6-02": 116, "tbfp-bigm": 24.16, "neos-3209462-rhin": 12, "gmut-75-50": -14180699.05,
        "neos-4335793-snake": 27, "adult-regularized": 7022.95, "amaze22012-07-04i": 0, "neos-3237086-abava": 0}
T, L_S, G_MIN = 120.0, 30.0, 0.10


def gap(z, zs):
    return abs(z - zs) / max(abs(z), abs(zs), 1e-9)


def read(name):
    hits = sorted(p for p in (ROOT / "traces/raw/d042-s1a").glob(f"{name}__A6F@d042__s3001__120s__*") if p.is_dir())
    if not hits:
        return dict(instance=name, cls="missing")
    d = hits[-1]
    rj = json.loads((d / "run.json").read_text())
    if rj.get("status") != "completed":
        return dict(instance=name, cls="failed", status=rj.get("status"))
    s = int((rj.get("problem") or {}).get("sense") or 1)
    inc = []
    f = d / "cuopt.events.jsonl"
    if f.exists():
        for l in f.read_text().splitlines():
            if l.strip():
                e = json.loads(l)
                if e.get("kind") == "incumbent" and e.get("obj") is not None and e["t"] <= T:
                    inc.append((e["t"], e["obj"]))
    inc.sort()
    row = dict(instance=name, n_inc=len(inc), t_first=inc[0][0] if inc else None)
    if not inc:
        row["cls"] = "N"
        return row
    zb = min((o for _, o in inc), key=lambda o: s * o)
    row["final"] = zb
    if name in BEST:
        row["gap"] = round(gap(zb, BEST[name]), 4)
        g = row["gap"] >= G_MIN
    else:
        row["improve"] = round(gap(zb, inc[0][1]), 4)
        g = row["improve"] >= G_MIN
    row["cls"] = "L" if inc[0][0] > L_S else ("G" if g else "easy")
    if row["cls"] == "L" and g:
        row["also_G"] = True
    return row


def pick(rows):
    surv = [r for r in rows if r["cls"] in ("N", "L", "G")]
    if len(surv) <= 6:
        return surv
    group = {n: k for k, n in enumerate(J.MIPLIB)}   # one per group = one per drawn instance already
    n_ = [r for r in surv if r["cls"] == "N"]
    l_ = sorted((r for r in surv if r["cls"] == "L"), key=lambda r: -r["t_first"])
    g_ = sorted((r for r in surv if r["cls"] == "G"), key=lambda r: -(r.get("gap") or r.get("improve") or 0))
    out = (n_ + l_ + g_)[:6]
    if not any(r["instance"] in J.UC for r in out):
        uc = [r for r in n_ + l_ + g_ if r["instance"] in J.UC]
        if uc:
            out = out[:5] + uc[:1]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-1b", action="store_true")
    a = ap.parse_args(argv)
    rows = [read(n) for n in J.MIPLIB + J.UC]
    for r in rows:
        print(json.dumps(r))
    hard = [r["instance"] for r in rows if r["cls"] in ("N", "L", "G")]
    sel = pick(rows)
    print(json.dumps(dict(n=len(rows), hard_for_cuopt=len(hard), hard=hard, selected_1b=[r["instance"] for r in sel])))
    if a.write_1b and sel:
        from itrea import paths
        from itrea.experiments import make_jobs as mj
        path = {n: p for n, p in [(n, f"data/miplib-collection/inst/{n}.mps.gz") for n in J.MIPLIB] +
                [(n, f"data/pglib_uc/mps/{n}.mps.gz") for n in J.UC]}
        jobs, k = [], 0
        for seed in (3002, 3003):
            for r in sel:
                n = r["instance"]
                jobs.append(mj.job(path[n], "d042-s1b", "A6F", seed, 300.0, name=n, stratum="d042", split="dev",
                                   block=f"{n}__s{seed}__d042-s1b", variant="d042", harness="itx1", cuopt="26.10",
                                   priority=k))
                k += 1
        mj.write_jobs(jobs, paths.ROOT / "jobs" / "d042-s1b.jsonl")
        print(f"{len(jobs)} stage-1b jobs written")
    return 0 if all(r["cls"] != "missing" for r in rows) else 2


if __name__ == "__main__":
    sys.exit(main())
