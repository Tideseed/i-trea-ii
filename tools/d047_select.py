"""D-047 (draft, Fable 5.2, 2026-12-02): choose the wider screen — hard problems outside fastxgemm where the relay
(cuOpt's incumbents -> A5 on configs/frozen-v2-f1.yaml) could plausibly help. Read-only, CPU, deterministic (no
sampling: every tie is broken by name; SEED is kept only for the record and is unused).

    .venv/bin/python tools/d047_select.py            # print the list and the evidence lines
    .venv/bin/python tools/d047_select.py --json     # the same as JSON (for a job writer)
    .venv/bin/python tools/d047_select.py --evidence # recompute the "cuOpt seen" annotations from the files on disk

The rule uses instance METADATA only (sizes, status, group, published CPU-solver times). What cuOpt was seen to do on an
instance or a sibling is printed as an annotation (column `cuopt_seen`) with one exception stated in D-047: an Open
Energy Benchmark instance that cuOpt 26.10 already solved or brought under a 10 % gap in the energy lab is dropped
(it cannot pass stage 1). Stage 1 of D-047 does the gating.

Profile (from D-045 "Next step": what fastxgemm has and nag / snake / cdma / pb-grow22 lack):
  P1  a small combinatorial core beside a large continuous part: continuous share >= 0.5, continuous >= 500,
      20 <= binaries + integers <= 30,000  -> LP decode (integers fixed, HiGHS re-solves the rest) has leverage;
  P2  small enough for generations: <= 120,000 variables, <= 1,500,000 nonzeros (memory beside the model, and
      fastxgemm at 20 k variables already spent 34 s of 180 s on generation 0);
  P3  a solution exists and a reference value is known (gap readable); not tagged infeasible / no_solution /
      feasibility / indicator (HiGHS, which the EA and the checker read with, cannot read indicator rows: D-042's
      amaze22012-07-04i); >= 1,000 variables.
Pools:
  M   MIPLIB 2017 collection on disk, status hard or open (D-042's proxy for "hard"), OUTSIDE the benchmark set
      (data/miplib/inst = the confirmatory population, D-021 / D-036), never in a job file of this repository, not in
      a group D-042..D-046 already ran (fastxgemm, ger50, milo, gasprod, sct, gmut, bppc, polygonpack, pb-, the neos
      pseudo-application groups 93 and 98, ...), not a name-sibling of a run instance in the group "–" (xmas10).
  E   Open Energy Benchmark MILPs on disk (~/energy-bench-work, metadata.yaml): hard for a CPU solver in the
      published results (Gurobi 13.0.0, HiGHS 1.12.0 or SCIP 10.0.0 timed out at 1 h or needed >= 100 s).
  U   PGLib-UC: no instance passes; the evidence lines say why (printed, never selected).
Choice: every instance needs a DOMAIN label (the hand-written table below — a judgement, stated as such; unlabelled
groups such as the neos pseudo-applications are not chosen). Rank inside a domain by continuous / (binaries + integers),
descending, name ascending. Energy domains: up to 2 per group or framework (Open Energy Benchmark: hardest for a CPU
solver first, P1 read from the file); an energy pick with continuous / integers < 5 or > 5,000 integer variables is
kept as an OFF-PROFILE PROBE (unit commitment has a large binary core by nature) and is marked. Other domains: on
profile only, the best-ranked one per domain, at most N_OTHER = 8 domains in rank order. At most 2 per group everywhere ("–" is not a group).
"""
from __future__ import annotations

import csv
import glob
import json
import os
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261202  # unused: the rule has no sampling step
META = Path.home() / "scip-lab-work/data/miplib-collection-meta/collection_table.csv"
COLL = ROOT / "data/miplib-collection/inst"
BENCH = ROOT / "data/miplib/inst"
OEB = Path.home() / "energy-bench-work"
MAX_NNZ, MAX_VARS, MIN_VARS, MIN_CONT, MIN_SHARE, INT_LO, INT_HI = 1_500_000, 120_000, 1_000, 500, 0.5, 20, 30_000
N_OTHER = 8  # non-energy domains taken, in rank order
RUN_SETS = ("d042", "d044", "d045", "d046")
# siblings of run instances under another group name: xmas10 (xmas10-2, D-042: no cuOpt solution in 3 seeds);
# germany50-UUM (the germany50 network of ger50-17-trans-pop-3t, D-042 stage 1a: easy for cuOpt)
NAME_SIBLINGS = {"xmas10", "germany50-UUM"}
ON_RATIO, ON_INTS = 5.0, 5_000  # "on profile": continuous / integers >= 5 and <= 5,000 integer variables

# group or instance -> (domain, energy?). Judgement, from the MIPLIB submitter notes and the variable names.
DOMAIN = {
    "uccase": ("unit commitment", True),
    "hgms": ("hydro generator maintenance scheduling", True),  # rows NUMBER_ACTIVE_TURBINES_*, mass_*, COMPLETED_TASKS_*
    "minutedispatchstrategy": ("power dispatch (label from the name only, to confirm)", True),
    "cmflsp": ("lot sizing (capacitated, multi-family)", False),
    "bg512142": ("lot sizing (multi-item)", False), "dg012142": ("lot sizing (multi-item)", False),
    "network_design": ("telecom network design (germany50)", False),
    "dano": ("telecom network design (ATM, Bienstock)", False),
    "momentum": ("UMTS radio network planning", False),
    "snip10x10-35r1budget17": ("stochastic network interdiction", False),
    "stockholm": ("road congestion pricing", False),
    "cta": ("statistical table protection (CTA)", False),
    "atm20-100": ("cash logistics (ATM replenishment)", False),
    "vrp": ("vehicle routing", False), "pb-": ("vehicle routing", False),
    "supplynetworkplanning": ("supply network planning", False),
    "n37": ("fixed-charge network flow", False),
    "supportvectormachine": ("machine learning (SVM with ramp loss)", False),
    "r4l4-02-tree-bounds-50": ("ring / tree network design", False),
}
# What cuOpt was seen to do (annotation only). Sources: data/mipfeas/gams-2026-10-30 trace files (cuOpt 26.10 on a
# Spark, whole machine, 600 s); datasets/runs.parquet (A6F@pa / @wcu, 300 s); ~/energy-bench-work/results (cuOpt 26.10,
# run to optimality, 3,600 s limit).
SEEN = {
    "uccase": "sibling uccase9 (benchmark set): gap 21 % at 120 s and at 300 s, 18 % at 600 s — STALL SEEN on the sibling",
    "supplynetworkplanning": "sibling snp-02-004-104: gap 14 % at 120 s, 10 % at 300 s, 7 % at 600 s (slow, not stalled)",
    "cmflsp": "sibling cmflsp50-24-8-8: primal integral 0.11, gap < 5 % at 120 s (not hard on the sibling)",
    "momentum": "sibling momentum1: first solution at 122 s, optimal by 300 s",
}


def _f(x):
    try:
        return float(str(x).rstrip("*"))
    except ValueError:
        return None


def ever_run():
    names, groups_src = set(), set()
    for f in glob.glob(str(ROOT / "jobs" / "*.jsonl")):
        d04x = os.path.basename(f).startswith(RUN_SETS)
        for line in open(f):
            try:
                j = json.loads(line)
            except ValueError:
                continue
            n = j.get("name") or Path(str(j.get("instance", ""))).name.split(".")[0]
            names.add(n)
            if d04x:
                groups_src.add(n)
    return names, groups_src


def miplib():
    rows = list(csv.DictReader(open(META)))
    ran, ran_d04x = ever_run()
    bench = {p.name[:-7] for p in BENCH.glob("*.mps.gz")}
    closed = {r["group"] for r in rows if r["instance"] in ran_d04x and r["group"] != "–"} | {"fastxgemm"}
    out, why = [], {}
    for r in rows:
        n, g = r["instance"], r["group"]
        v, b, i, c, nz = (_f(r[k]) or 0 for k in ("variables", "binaries", "integers", "continuous", "nonzeros"))
        ints = b + i
        tags = set(r["tags"].split())
        checks = (
            ("not on disk", (COLL / f"{n}.mps.gz").is_file()),
            ("status", r["status"] in ("hard", "open")),
            ("benchmark set", n not in bench),
            ("run before", n not in ran),
            ("group already screened", g not in closed and n not in NAME_SIBLINGS),
            ("tags", not tags & {"infeasible", "no_solution", "feasibility", "indicator"}),
            ("no reference", _f(r["objective"]) is not None),
            ("size", nz <= MAX_NNZ and MIN_VARS <= v <= MAX_VARS),
            ("profile", v > 0 and c / max(v, 1) >= MIN_SHARE and c >= MIN_CONT and INT_LO <= ints <= INT_HI),
        )
        bad = [k for k, ok in checks if not ok]
        if bad:
            why[n] = bad[0]
            continue
        dom = DOMAIN.get(g) or DOMAIN.get(n)
        out.append(dict(name=n, pool="MIPLIB", group=g, status=r["status"], domain=dom[0] if dom else None,
                        energy=bool(dom and dom[1]), vars=int(v), bins=int(b), ints=int(i), cont=int(c), nnz=int(nz),
                        ratio=c / ints, ref=_f(r["objective"]), path=f"data/miplib-collection/inst/{n}.mps.gz",
                        cuopt_seen=SEEN.get(g, "never run")))
    return out


def energy():
    import yaml
    meta = yaml.safe_load(open(OEB / "meta/metadata.yaml"))["problems"]
    disk = {urllib.parse.unquote(f).rsplit(".", 2)[0]: f for f in os.listdir(OEB / "data/instances")}
    cpu, ref = {}, {}
    for r in csv.DictReader(open(OEB / "meta/benchmark_results.csv")):
        k = r["bench-size"]
        if (r["Solver"], r["Solver Version"]) in (("gurobi", "13.0.0"), ("highs", "1.12.0"), ("scip", "10.0.0")):
            t = 3600.0 if r["Status"] != "ok" else float(r["Runtime (s)"])
            cpu.setdefault(k, {})[r["Solver"]] = t
        if r["Solver"] == "gurobi" and r["Status"] == "ok" and r["Objective Value"]:
            ref[k] = float(r["Objective Value"])  # any Gurobi version that finished
    out = []
    for k, v in meta.items():
        if v.get("Problem class") != "MILP" or k not in disk:
            continue
        nz, nv = v.get("Num. nonzeros") or 0, v.get("Num. variables") or 0
        t = cpu.get(k, {})
        if nz > MAX_NNZ or nv > MAX_VARS or not t or max(t.values()) < 100.0:
            continue
        seen, drop = "never run", False
        rf = OEB / "results" / f"{k}.json"
        if rf.is_file():
            d = json.load(open(rf))
            gap = d.get("duality_gap")
            seen = f"energy lab, cuOpt 26.10: {d.get('termination')} after {d.get('runtime', 0):.0f} s, gap {gap}"
            drop = d.get("termination") == "Optimal" or (gap is not None and gap < 0.10)
        fw = v.get("Modelling framework") or k.split("-")[0]
        out.append(dict(name=k, pool="OEB", group=fw, status="CPU max %.0f s" % max(t.values()), energy=True,
                        domain="energy system design: " + ", ".join(v.get("MILP features") or []), vars=int(nv),
                        bins=None, ints=None, cont=None, nnz=int(nz), ratio=None, hard_s=max(t.values()),
                        ref=ref.get(k), path=str(OEB / "data/instances" / disk[k]), cuopt_seen=seen, dropped=drop))
    return out


def profile(path):
    """bins / ints / cont by a HiGHS read (also the readability check that amaze22012-07-04i failed in D-042)."""
    import highspy
    import numpy as np
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    if h.readModel(str(ROOT / path if not os.path.isabs(path) else path)) == highspy.HighsStatus.kError:
        return None
    lp = h.getLp()
    integ = np.array([int(x) != 0 for x in lp.integrality_], dtype=bool)
    lb, ub = np.array(lp.col_lower_), np.array(lp.col_upper_)
    b = int((integ & (lb == 0) & (ub == 1)).sum())
    return lp.num_col_, b, int(integ.sum()) - b, lp.num_col_ - int(integ.sum())


def evidence():
    """Recompute the cuOpt annotations (SEEN, the PGLib lines) from the files on disk. Needs pandas."""
    import pandas as pd
    z = pd.read_csv(ROOT / "datasets/mipfeas_strata.csv").set_index("name").z_star
    print("GAMS archive (data/mipfeas/gams-2026-10-30, cuOpt 26.10 on a Spark): gap to z* at 120 / 300 / end, t_first")
    for n in ("uccase9", "snp-02-004-104", "cmflsp50-24-8-8", "momentum1", "irish-electricity", "buildingenergy"):
        inc = []
        for line in open(ROOT / f"data/mipfeas/gams-2026-10-30/trc_files/{n}_gb10_cuopt-26-10.trc"):
            p = [x.strip() for x in line.split(",")]
            if len(p) >= 6 and p[1] in ("I", "E") and p[4] not in ("na", ""):
                inc.append((float(p[3]), float(p[4])))
        def g(t):
            c = [v for tt, v in inc if tt <= t]
            return None if not c else round(abs(c[-1] - z[n]) / max(abs(c[-1]), abs(z[n]), 1e-9), 4)
        print(f"  {n}: {g(120)} / {g(300)} / {g(1e9)}, first {inc[0][0]:.1f} s" if inc else f"  {n}: no solution")
    r = pd.read_parquet(ROOT / "datasets/runs.parquet")
    u = r[r.instance.astype(str).str.contains("ca__|irish-electricity") & r.arm.isin(["A6F@pa", "A6F@wcu"])]
    print("runs.parquet, cuOpt alone (A6F@pa / @wcu, 300 s): final gap min / median / max, runs")
    print(u.groupby("instance").final_gap.agg(["min", "median", "max", "size"]).round(5).to_string())
    s = r[r.instance.astype(str).str.contains("rts_gmlc") & (r.arm == "SCREEN")]
    print(f"rts_gmlc, SCIP alone (SCREEN, 300 s): final gap max {s.final_gap.max():.4f}, first solution "
          f"{s.t_first.min():.1f}-{s.t_first.max():.1f} s, {len(s)} runs")


def choose():
    m, e = miplib(), energy()
    picks, per_group = [], {}

    def take(r):
        g = r["group"]
        if g != "–" and per_group.get(g, 0) >= 2:
            return False
        per_group[g] = per_group.get(g, 0) + 1
        picks.append(r)
        return True

    lab = sorted((r for r in m if r["domain"]), key=lambda r: (-r["ratio"], r["name"]))
    for r in lab:                       # energy domains: up to 2 per group
        if r["energy"]:
            take(r)
    for r in sorted((r for r in e if not r["dropped"]), key=lambda r: (-r["hard_s"], r["name"])):
        if per_group.get(r["group"], 0) >= 2:
            r["note"] = "over the cap"
            continue
        p = profile(r["path"])          # the metadata has no integer counts: P1 is read from the file
        if p is None or not (INT_LO <= p[1] + p[2] <= INT_HI and p[3] >= MIN_SHARE * p[0]):
            r["note"] = "not readable" if p is None else f"profile: {p[1] + p[2]} integer variables"
            continue
        _, r["bins"], r["ints"], r["cont"] = p
        take(r)                         # Open Energy Benchmark: up to 2 per framework, hardest for CPU first
    done = set()
    for r in lab:                       # other domains: the best-ranked one per domain, N_OTHER domains
        if not r["energy"] and r["ratio"] >= ON_RATIO and r["bins"] + r["ints"] <= ON_INTS \
                and r["domain"] not in done and len(done) < N_OTHER and take(r):
            done.add(r["domain"])
    return picks, m, e


def main():
    if "--evidence" in sys.argv:
        return evidence()
    picks, m, e = choose()
    for r in picks:
        r["readable"] = profile(r["path"]) is not None
        ni = r["bins"] + r["ints"]
        r["ratio"] = r["cont"] / ni
        r["on_profile"] = r["ratio"] >= ON_RATIO and ni <= ON_INTS
        r["format"] = "mps" if ".mps" in r["path"] else "lp (needs an MPS copy: cuOpt is read through ParseMps)"
    if "--json" in sys.argv:
        print(json.dumps(picks, indent=1))
        return
    print(f"MIPLIB candidates passing P1-P3 + pool M: {len(m)} ({sum(1 for r in m if r['domain'])} with a domain label); "
          f"Open Energy Benchmark MILPs hard for a CPU solver: {len(e)} ({sum(1 for r in e if r['dropped'])} dropped)")
    print("\n# | instance | pool / group | domain | vars / bins / ints / cont | cont:int | nnz | reference | cuOpt seen")
    for k, r in enumerate(picks, 1):
        print(f"{k} | {r['name']} | {r['pool']} / {r['group']} | {'ENERGY: ' if r['energy'] else ''}{r['domain']} | "
              f"{r['vars']:,} / {r['bins']:,} / {r['ints']:,} / {r['cont']:,} | {r['ratio']:.1f} "
              f"{'on profile' if r['on_profile'] else 'OFF-PROFILE PROBE'} | {r['nnz']:,} | {r['ref']} | "
              f"{r['cuopt_seen']} | {r['format']}{'' if r['readable'] else ' | NOT READABLE BY HiGHS'}")
    print("\nOpen Energy Benchmark, dropped or over the per-framework cap:")
    chosen = {r["name"] for r in picks}
    for r in e:
        if r["name"] not in chosen:
            print(f"  {r['name']} ({r['status']}): {'DROPPED — ' + r['cuopt_seen'] if r['dropped'] else r.get('note', '')}")
    print("\nMIPLIB, passing but not chosen (no domain label, or not the best of its domain / over the group cap):")
    print("  " + ", ".join(sorted(r["name"] for r in m if r["name"] not in chosen)))
    print("""
PGLib-UC (data/pglib_uc/mps), none selected:
  ca__* (20 cases, 1.08 M nonzeros, 146,400 binaries of 305,664): cuOpt alone ends within 0.001-0.4 % of the reference
      at 300 s on six cases (runs.parquet, A6F@pa / @wcu, 3 seeds) — SEEN NOT HARD; also over the 120,000-variable limit.
  ferc__* (24 cases, 2.0-2.2 M nonzeros): over the nonzero limit; D-042 stage 1a: cuOpt still improving at 120 s (not
      stalled); stage 3c: A9 won 0 of 3 with 27-34 EA generations in 300 s.
  rts_gmlc__* (12 cases, 171 k nonzeros, 16,128 binaries of 44,544): cuOpt never run; SCIP alone reaches <= 1.1 % in
      300 s with a first solution at 7-11 s (runs.parquet, SCREEN) — not hard.
MIPLIB energy instances in the benchmark set (confirmatory population, not usable in a development screen without a
dated deviation): uccase9 (STALL SEEN, above), irish-electricity (A6F 300 s: gap 17 % median of 3 seeds, 2 % best),
buildingenergy (gap < 5 % at 120 s).""")


if __name__ == "__main__":
    main()
