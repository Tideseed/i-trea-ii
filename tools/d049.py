"""D-049 profile screen (2026-12-05): instances shaped like fastxgemm / hgms30 (continuous >= 20 x integers): jobs and readers.

    python tools/d049.py jobs1     # stage 1: A6F 120 s, seed 3001, the 13 of tools/d049_select.py -> jobs/d049-1.jsonl
    python tools/d049.py read1     # after a checked table datasets/d049_1_checked.parquet: hard + stalled + >= 5 distinct
                                   #   checked incumbents -> keep (<= 5, on-profile first) -> datasets/d049_keep.json
    python tools/d049.py jobs2a    # stage 2a: A6F 300 s, seeds 3002 / 3003, kept -> jobs/d049-2a.jsonl
    python tools/d049.py warm      # after datasets/d049_2a_checked.parquet: warm files (all distinct checked cuOpt
                                   #   incumbents t <= 120 s, same seed) -> datasets/d049_warm/
    python tools/d049.py jobs2b    # stage 2b: A5 + frozen-v2-f1 + warm, 180 s -> jobs/d049-2b.jsonl
    python tools/d049.py read2     # after datasets/d049_2b_checked.parquet: D-047's rule
Energy files with '+' in the name are used through data/oeb/ (links / HiGHS-written MPS copies).
"""
from __future__ import annotations

import gzip
import json
import subprocess
import sys

import numpy as np

from itrea import paths
from itrea.experiments import make_jobs as mj

ROOT = paths.ROOT
OEB = {"ethos-fine-multi-regional-7tp-12seg-8-84ts": "data/oeb/ethos-fine-multi-regional-7tp-12seg-8-84ts.mps.gz",
       "ethos-fine-multi-regional-7tp-8-168ts": "data/oeb/ethos-fine-multi-regional-7tp-8-168ts.mps.gz",
       "pypsa-power+ely+battery-ucgas-mod-1-1h": "data/oeb/pypsa-power-ely-battery-ucgas-mod-1-1h.mps.gz",
       "pypsa-power+ely+battery-ucgas-1-1h": "data/oeb/pypsa-power-ely-battery-ucgas-1-1h.mps.gz"}


def selected() -> list[dict]:
    """The frozen stage-1 selection (datasets/d049_selected.json, written from jobs/d049-1.jsonl on 2026-12-03): the
    selector excludes instances already run here, so it cannot be re-run after stage 1."""
    snap = ROOT / "datasets" / "d049_selected.json"
    if snap.exists():
        return json.load(open(snap))
    out = subprocess.run([sys.executable, str(ROOT / "tools/d049_select.py"), "--json"], capture_output=True, text=True,
                         check=True, cwd=ROOT).stdout
    d = json.loads(out)
    rows = d if isinstance(d, list) else d["selected"]
    for r in rows:
        r["file"] = OEB.get(r["name"], r["path"])
        r["key"] = r["name"].replace("+", "-")
    return rows


def _job(r, seed, arm, budget, set_, var, k, **kw):
    return mj.job(r["file"], set_, arm, seed, budget, name=r["key"], stratum="d049", split="dev",
                  block=f"{r['key']}__{var}__s{seed}__{set_}", variant=var, harness="itx1", cuopt="26.10", priority=k,
                  **kw)


def _checked(set_):
    import pandas as pd
    return pd.read_parquet(ROOT / "datasets" / f"d049_{set_}_checked.parquet")


def _best(g, sense, T):
    h = g[g.ok.astype(bool) & (g.t <= T) & (g.role == "cuopt")] if "role" in g else g[g.ok.astype(bool) & (g.t <= T)]
    return (float((sense * h.obj_recomputed).min() * sense), h) if len(h) else (None, h)


def gap(z, ref):
    return abs(z - ref) / max(abs(z), abs(ref), 1e-9)


def jobs1():
    j = [_job(r, 3001, "A6F", 120.0, "d049-1", "d049", k) for k, r in enumerate(selected())]
    mj.write_jobs(j, ROOT / "jobs" / "d049-1.jsonl")
    print(len(j), "stage-1 jobs")


def read1():
    chk = _checked("1")
    keep, rows = [], []
    for r in selected():
        g = chk[chk.run_id.str.startswith(f"{r['key']}__A6F@d049__s3001__120s")]
        sense = int(g.sense.iloc[0]) if len(g) else 1
        b120, h = _best(g, sense, 120.0)
        b60, _ = _best(g, sense, 60.0)
        n_dist = int(h.obj_recomputed.round(6).nunique()) if len(h) else 0
        if b120 is None:
            cls = "no solution"
        else:
            gp = gap(b120, r["ref"])
            moving = b60 is None or sense * (b60 - b120) > 0.01 * abs(b120)
            cls = "keep" if (gp >= 0.10 and not moving and n_dist >= 5) else (
                "easy" if gp < 0.10 else ("moving" if moving else "few incumbents"))
        rows.append(dict(name=r["name"], key=r["key"], on_profile=r["on_profile"], group=r["group"], cls=cls,
                         best120=b120, best60=b60, gap=None if b120 is None else round(gap(b120, r["ref"]), 4),
                         n_distinct=n_dist))
        print(json.dumps(rows[-1]))
    cand = [x for x in rows if x["cls"] == "keep"]
    cand.sort(key=lambda x: (not x["on_profile"], -x["gap"]))
    keep = cand[:5]
    json.dump(keep, open(ROOT / "datasets" / "d049_keep.json", "w"), indent=1)
    print("kept:", [x["name"] for x in keep])


def _kept():
    names = {x["name"] for x in json.load(open(ROOT / "datasets" / "d049_keep.json"))}
    return [r for r in selected() if r["name"] in names]


def jobs2a():
    j, k = [], 0
    for s in (3002, 3003):
        for r in _kept():
            j.append(_job(r, s, "A6F", 300.0, "d049-2a", "d049", k)); k += 1
    mj.write_jobs(j, ROOT / "jobs" / "d049-2a.jsonl")
    print(len(j), "stage-2a jobs")


def warm():
    from itrea.analysis import check_solutions as C
    chk = _checked("2a")
    out = ROOT / "datasets" / "d049_warm"
    out.mkdir(exist_ok=True)
    for r in _kept():
        m = C.read_model(ROOT / r["file"], "highs")
        for s in (3002, 3003):
            g = chk[chk.run_id.str.startswith(f"{r['key']}__A6F@d049__s{s}__300s") & chk.ok.astype(bool)
                    & (chk.role == "cuopt") & (chk.t <= 120.0)]
            rows, seen = [], set()
            if len(g):
                rid = g.run_id.iloc[0]
                with np.load(ROOT / "traces/raw/d049-2a" / rid / "cuopt.incumbents.npz") as zf:   # read each array
                    z = {kk2: zf[kk2] for kk2 in ("names", "ptr", "idx", "val")}                  # once (O(n^2) else)
                names = [str(x) for x in z["names"]]
                nm = C.NameMap(m, names)
                for kk in sorted(g.k.astype(int)):
                    x = np.zeros(len(names))
                    a, b = int(z["ptr"][kk]), int(z["ptr"][kk + 1])
                    x[z["idx"][a:b]] = z["val"][a:b]
                    xm = np.clip(nm.to_model(x), m.lb, m.ub)
                    key = xm.round(9).tobytes()
                    if key not in seen:
                        seen.add(key)
                        rows.append({m.names[j]: float(xm[j]) for j in np.flatnonzero(xm)})
            with gzip.open(out / f"{r['key']}__s{s}.sol.json.gz", "wt") as f:
                json.dump(rows, f)
            print(r["key"], s, "warm rows", len(rows))


def jobs2b():
    j, k = [], 0
    for s in (3002, 3003):
        for r in _kept():
            p = ROOT / "datasets" / "d049_warm" / f"{r['key']}__s{s}.sol.json.gz"
            if not p.exists() or not json.loads(gzip.open(p, "rt").read()):
                print("no warm rows, skipped:", r["key"], s)
                continue
            j.append(_job(r, s, "A5", 180.0, "d049-2b", "d049f1f5", k, config="configs/frozen-v2-f1-b3-r5-cold.yaml",
                          overrides={"seeding.warm_start": f"datasets/d049_warm/{r['key']}__s{s}.sol.json.gz"}))
            k += 1
    mj.write_jobs(j, ROOT / "jobs" / "d049-2b.jsonl")
    print(len(j), "stage-2b jobs")


def read2():
    a, b = _checked("2a"), _checked("2b")
    wins = {}
    for r in _kept():
        for s in (3002, 3003):
            ga = a[a.run_id.str.startswith(f"{r['key']}__A6F@d049__s{s}__300s")]
            gb = b[b.run_id.str.startswith(f"{r['key']}__A5@d049f1f5__s{s}__180s")]
            sense = int(ga.sense.iloc[0]) if len(ga) else 1
            ca, _ = _best(ga, sense, 300.0)
            hb = gb[gb.ok.astype(bool) & (gb.t <= 180.0)]
            eb = float((sense * hb.obj_recomputed).min() * sense) if len(hb) else None
            win = ca is not None and eb is not None and sense * eb < sense * ca - 0.01 * abs(ca)
            wins.setdefault(r["name"], []).append(win)
            print(json.dumps(dict(name=r["name"], group=r["group"], seed=s, cuopt_300=ca, itrea=eb, win=win)))
    both = [n for n, w in wins.items() if len(w) == 2 and all(w)]
    groups = {r["group"] for r in _kept() if r["name"] in both}
    verdict = "PASS" if len(both) >= 3 and len(groups) >= 3 else ("NARROW" if both else "FAIL")
    print("wins at both seeds:", both, "groups:", sorted(groups), "->", verdict)


if __name__ == "__main__":
    {"jobs1": jobs1, "read1": read1, "jobs2a": jobs2a, "warm": warm, "jobs2b": jobs2b, "read2": read2}[sys.argv[1]]()
