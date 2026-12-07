# D-047 Wider screen — where does I-TREA II help cuOpt (draft, Fable 5.2, 2026-12-02)

**Status:** draft by Claude Code (Anthropic Claude Fable 5.2) as advisor, read-only (no runs, no GPU, no downloads).
Development (D-010), aim D-043. Gated by D-046's PASS. Not run; the coordinator writes the job writer and commits.

**Why.** D-046: with Rank 1 sized on the population (`configs/frozen-v2-f1.yaml`) and a warm start from all of cuOpt's
distinct checked incumbents at t ≤ 120 s, the EA lowered cuOpt's stalled value on 8 of 8 (instance, seed) pairs of
fastxgemm, and on none of nag, snake, cdma, pb-grow22. Berk (2026-12-02): fastxgemm encodes fast matrix multiplication,
where dedicated methods are far better, so the evidence has to come from other domains; "choose us hard problems that
i-trea-ii might make a difference"; "maybe not just miplib but also some energy problems as well".

## 1. Selection (`tools/d047_select.py`, deterministic, metadata only)

The rule is the profile D-045 § "Next step" found (what fastxgemm has and the other four lack), written before any
run:
- **P1 small combinatorial core, large continuous part:** continuous share ≥ 0.5, 20 ≤ binaries + integers ≤ 30,000
  → LP decode has leverage, and a feasible child needs few coordinated integer moves.
- **P2 small enough for generations:** 1,000–120,000 variables, ≤ 1.5 M nonzeros (memory beside the model; fastxgemm
  at 20 k variables already spent 34 s of 180 s on generation 0).
- **P3 readable:** a solution and a reference value exist; not tagged infeasible / no_solution / feasibility /
  indicator (HiGHS cannot read indicator rows).
- **Pools:** MIPLIB 2017 collection on disk, status hard / open, **outside the benchmark set** (`data/miplib/inst` is
  the confirmatory population), never in a job file here, not in a group D-042..D-046 ran; Open Energy Benchmark
  MILPs on disk (`~/energy-bench-work`, 24 MILPs) that a CPU solver in the published results needed ≥ 100 s or
  timed out on; PGLib-UC (none passes, below).
- **Choice:** only instances with a domain label (hand-written table in the script: a judgement); rank inside a
  domain by continuous / (binaries + integers). **On profile** = that ratio ≥ 5 and ≤ 5,000 integer variables
  (fastxgemm: 48 and 414). Other domains: on profile only, the best-ranked instance per domain. Energy: up to 2
  per group or framework, and an energy instance off the profile is kept as a marked **off-profile probe** (unit
  commitment has a large binary core by nature; nag and cdma had such cores and did not move). At most 2 per group.
- **One use of earlier cuOpt results as a filter (stated):** an Open Energy Benchmark instance that cuOpt 26.10
  already solved or brought under 10 % in the energy lab is dropped. Everything else cuOpt was seen to do is an
  annotation (`--evidence` recomputes it from the files on disk); stage 1 gates.

| # | instance | source / group | domain | variables / binaries + integers / continuous | profile | cuOpt seen |
|---|---|---|---|---|---|---|
| 1 | hgms30 | MIPLIB / hgms | **energy:** hydro generator maintenance scheduling | 23,797 / 547 / 23,250 | on | never run |
| 2 | ethos-fine-multi-regional-7tp-12seg-8-84ts | OEB / ETHOS.FINE | **energy:** multi-regional system design, fixed costs | 33,215 / 52 / 33,163 | on | never run (SCIP 10 times out at 1 h, HiGHS 1,215 s) |
| 3 | ethos-fine-multi-regional-7tp-8-168ts | OEB / ETHOS.FINE | **energy:** same, 168 time steps | 55,979 / 52 / 55,927 | on | never run (Gurobi 13, HiGHS, SCIP all time out at 1 h) |
| 4 | uccase10 | MIPLIB / uccase | **energy:** unit commitment | 110,818 / 16,800 / 94,018 | probe | sibling uccase9: gap 21 % at 120 s and 300 s, 18 % at 600 s (GAMS archive, cuOpt 26.10 on a Spark) — a stall, on the sibling only |
| 5 | hgms-det | MIPLIB / hgms | **energy:** hydro, deterministic | 1,322 / 547 / 775 | probe | never run |
| 6 | minutedispatchstrategy | MIPLIB / – | **energy:** power dispatch (label from the name only, to confirm) | 41,761 / 20,156 / 21,605 | probe | never run |
| 7 | pypsa-power+ely+battery-ucgas-mod-1-1h | OEB / PyPSA | **energy:** capacity expansion with unit commitment | 113,889 / 26,284 / 87,605 | probe | never run; LP file |
| 8 | pypsa-power+ely+battery-ucgas-1-1h | OEB / PyPSA | **energy:** same without modularity | 113,885 / 26,280 / 87,605 | probe | never run; LP file |
| 9 | snip10x10-35r1budget17 | MIPLIB / – | stochastic network interdiction | 47,611 / 63 / 47,548 | on | never run |
| 10 | bts4-cta | MIPLIB / cta | statistical table protection | 75,400 / 2,260 / 73,140 | on | never run |
| 11 | dano3mip | MIPLIB / dano | telecom network design | 13,873 / 552 / 13,321 | on | never run |
| 12 | stockholm | MIPLIB / – | road congestion pricing | 20,644 / 962 / 19,682 | on | never run |
| 13 | cmflsp60-36-2-6 | MIPLIB / cmflsp | lot sizing | 42,192 / 2,232 / 39,960 | on | sibling cmflsp50-24-8-8: 1.2 % at 120 s (not hard) |

13 instances: 8 energy (3 on profile, 5 probes) and 5 other, all on profile; 8 on profile in total. All are readable
by HiGHS (checked by the script). **A cuOpt stall has been seen on none of the 13 directly**, only on uccase9, the
sibling of row 4. References: the MIPLIB table's objective; for the Open Energy Benchmark, Gurobi's objective in the
published results. For the group counts below, an instance of the group "–" is its own group and an Open Energy
Benchmark framework is a group. germany50-UUM is left out as the germany50 network of ger50-17-trans-pop-3t (D-042
stage 1a: easy for cuOpt).

**Energy sets looked at and not chosen (evidence in the script's output):**
- PGLib-UC `ca__*`: cuOpt alone ends within 0.001–0.4 % of the reference at 300 s on six cases (three seeds):
  seen not hard; 146,400 binaries of 305,664.
- PGLib-UC `ferc__*`: 2.0–2.2 M nonzeros (over the limit); cuOpt was still improving at 120 s (D-042 stage 1a), and
  A9 won 0 of 3 there (stage 3c).
- PGLib-UC `rts_gmlc__*`: cuOpt never run; SCIP alone reaches ≤ 1.1 % in 300 s: not hard.
- Open Energy Benchmark: OEMOF-offset-diesel-genset (cuOpt within 0.5 % in the energy lab) and
  OEMOF-house-without-nonconvex-investment (cuOpt optimal in 49 s) dropped; of the other 18 MILPs on disk, 16 are solved
  by every CPU solver in under 100 s, one PyPSA case has only 5 integer variables and one is over the framework cap.
- **uccase9** (the only energy instance where a cuOpt stall is on record), irish-electricity (cuOpt alone at 300 s:
  17 % median of three seeds, 2 % best) and buildingenergy are in the benchmark set = the confirmatory population.
  Using them in a development screen needs Berk's dated deviation; not assumed here.

**Open points for the coordinator before stage 1:**
1. The four Open Energy Benchmark files are outside the repository; job files carry repository-relative paths
   (`make_jobs._rel`), so they need links under `data/` (e.g. `data/oeb/`), with names free of `+` and `%2B`.
   Rows 7–8 are also `.lp.gz` and cuOpt is read through `ParseMps`: they need an MPS copy written by HiGHS on CPU
   (no download). Without it they leave and the screen has 11.
2. `tools/d046.py` builds paths for the MIPLIB collection only; the D-047 job writer takes the `path` column of
   `tools/d047_select.py --json`.

## 2. Stage 1 — is it hard for cuOpt, and is there a warm start (one window, about 40 min)

13 runs: A6F (cuOpt alone, 5 threads on F), cuOpt 26.10, harness `itx1`, split `dev`, set `d047-s1`, seed 3001, 120 s;
checked with `tools/d042_fastcheck.py`. Run time 26 min; with start-up and checks about 40 min.

Classes, read on checked incumbents:
- **N** no solution in 120 s → reported as its own class; not in stage 2. This departs from the brief ("gap ≥ 10 %
  or no solution"): the chain starts from cuOpt's incumbents and has none there, and the EA alone found no solution
  on xmas10-2 either (D-042 stage 3). A cold-start arm would be a different experiment.
- **Kept** = all three: gap to the reference ≥ 10 % at 120 s; **stall proxy**: no gain of more than 1 % between 60 s
  and 120 s; **warm supply**: ≥ 5 distinct checked incumbents at t ≤ 120 s (pb-grow22 had one and Rank 1 stayed 1).
- Else **easy** (gap < 10 %), **improving** (fails the stall proxy) or **thin** (fails the supply): reported, not run.
- If more than 5 are kept: on-profile ones first, in the selection's rank order (continuous / integers, descending),
  then probes in the same order; at most 2 per group; 5 in all.
- **If fewer than 3 on-profile instances are kept, or the kept on-profile ones span fewer than 3 groups: PASS is
  out of reach** — stage 2 still runs on what is kept, and its best possible verdict is NARROW. If none is kept:
  NOT READABLE, no verdict on the aim; the report is the stage-1 table.

## 3. Stage 2 — the relay against cuOpt alone (one window of about 2 h for ≤ 5 instances)

Per kept instance, seeds 3002 and 3003, the D-046 chain:
1. A6F 300 s (control, comparator, and the warm rows).
2. `tools/d042_fastcheck.py`; warm file = all distinct checked cuOpt incumbents at t ≤ 120 s of the same seed's run.
3. A5 + `configs/frozen-v2-f1.yaml` + that warm file, 180 s; checked.

Run time per instance 16 min (2 × 300 s + 2 × 180 s); 5 instances = 80 min of budget, about 1.6 h at the 1.2× that
D-044 and D-046 took, about 2 h with the check and a fan rest. More than one window is not planned.

Rules, fixed now:
- **Counts** only if hard in its own control at both seeds: gap ≥ 10 % at 300 s. "Stalled" (no gain > 1 % from
  120 s to 300 s) is reported beside each pair; a pair where cuOpt kept improving still counts, against the
  300 s value.
- **Win** = the EA's best checked value at 180 s is more than 1 % better than cuOpt alone's best checked value at
  300 s, same instance and seed.
- **Mechanism check per EA run (read first):** one `warm_start` event with the file's row count; generation 0's best
  = the best warm value; Rank 1 = 26 by generation 10; at least one material better child (> 1e-6 relative);
  final never worse than the warm value. A run that fails it is a loss and is listed as "mechanism not in place".
- **PASS:** ≥ 3 instances win at both seeds, from ≥ 3 groups (probes count: a win is a win). Stated beside it: how
  many are energy. **NARROW:** 1 or 2 instances win at both seeds → named, no general claim. **FAIL:** none, with
  at least 2 on-profile instances counted → outside fastxgemm the relay with FJ repair has no effect on this
  profile; the next step is a different repair, not a wider screen. No win with fewer than 2 on-profile instances
  counted: NOT READABLE for the profile (the probes alone do not test it).
- Beside the rule, per run: generations, feasible and better children, LP-decode incumbents, the share of the gain
  by LP decode (D-045's table), so that a NARROW or FAIL says why.
- No tuning between stages; no third seed; no re-reading with another bar.

## 4. Prediction (written before any run)

Stage 1 keeps 3–5 of 13: I expect cuOpt to be within 10 % on dano3mip, cmflsp60-36-2-6, hgms-det and both PyPSA
cases, and hard on hgms30, uccase10, snip10x10-35r1budget17 and at least one ETHOS.FINE case. Stage 2:
wins at both seeds on 1–2 instances (most likely hgms30 or an ETHOS.FINE case: 52–547 binaries beside 23–56 k
continuous variables, the fastxgemm profile), **NARROW more likely than PASS**. uccase10 is the weakest of the
hard ones for the EA: 16,800 binaries (a unit-commitment core, the kind of core on which FJ repair did not finish on nag and cdma).

## 5. Box time and rules

Stage 1 about 40 min; stage 2 about 2 h; two daytime serving windows on two days (or one day if stage 1 ends before
noon), each under a box-window lease that stops flashnext-tf, on Berk's OK for the window; CPU steps (MPS copies,
job files, warm files, checks' reading) outside the windows. Caps as in D-046's chain.

## Preparation (2026-12-02 evening)
- Berk 12-02 (verbatim): "have fable 5.2 choose us hard problems that i-trea-ii might make a digference" → "maybe not just
  miplib but also some energy problems as wellb". 13 chosen, 8 energy.
- `data/oeb/`: links to the two ETHOS.FINE MPS files; HiGHS-written MPS copies of the two PyPSA `.lp.gz` (names without
  `+`; cols 113,889 / 113,885, rows 219,009 / 219,005). `tools/d047.py` (jobs1 / read1 / jobs2a / warm / jobs2b / read2)
  implements the stages and the rule above.
- Day 1 (`logs/chain-1203a.sh`, 2026-12-03 07:30, serving window to 10:15): stage 1 (13 × A6F 120 s) → check → read1 →
  stage 2a (cuOpt alone 300 s, 2 seeds, ≤ 5 kept) → check. Day 2: warm → stage 2b → read2.

**Result (2026-12-03):** FAIL by the rule (Development log § "D-047 stage 2"); hgms30 and stockholm single-seed wins noted beside.

## Result (added 2026-12-07)
**FAIL by the rule; two single-seed wins (development).** Numbers and dates: [[Development log]] § "D-047 stage 1 …", "D-047 stage 2 …". Search line closed by [[D-051 Search line stops — checkpoint 2026-12-07]].
