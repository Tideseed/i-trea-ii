# D-040 Is it the footprint or the EA — cuOpt alone on A9's 3-thread A725 footprint, three stage-1 instances (2026-11-18, Claude Code on the Fable 5.2 advisor's decision, under Berk's delegation)

**Status:** decided 2026-11-18 ~11:50, before the runs. Development diagnostic, not confirmatory; changes no registered rule
and no configuration (frozen-v2 unchanged either way). Precedent: D-027.

## Why
Part B stage 1 read NO HINT (A9 / A6F mean pt_gams 1.73 over 15). The diagnosis (three read-only investigators + a
skeptic, `~/.local/state/itrea/fable-review-20261117/diag-1118.json`) found no harness or launch defect: cuOpt inside A9
runs, by design, on 3 A725 threads (cores 1–3) while A6F has 5 threads on F, and it shares the GPU with the EA's
continuous kernels (no MPS, backoff off). cuOpt's first incumbent is later inside A9 on 13 of 14 comparable instances.
The two causes are confounded on cuOpt 26.10; no 3-thread cuOpt-alone run exists on 26.10.

## The runs
Arm **A6** (cuOpt alone, cores 1–3, `--cpu-threads 3`, no EA, no SCIP), harness `itx1`, T = 600 s, seed 2000, cuOpt
26.10, split `dev`, set `d040-a6`, variant `d040`, in this order: supportcase19 (A6F first incumbent 2.88 s, A9 none),
neos-3216931-puriri (12.3 s, none), dws008-01 (39.2 s, 416.6 s). All three are stage-1 instances (now exposed); none is in
part A's 32. `tools/d040_jobs.py` → `jobs/d040-a6.jsonl`.

## Reading rule (fixed now; read from the raw cuopt.summary.json / cuopt.events.jsonl, not build-runs)
Per instance, A6's first cuOpt incumbent time t6 against A6F's tF (stage 1, same seed):
- t6 ≤ 2.1 × tF on all three → **footprint cleared**: the EA's GPU co-running is the cause (2.1× = the markshare2 node-rate
  bound of the smaller footprint).
- none in 600 s, or t6 > 300 s on dws008-01 → **footprint is the cause**: A6F is an unequal-resource baseline for cuOpt's
  own stream.
- anything else → **not isolated**; no further runs today.
The result does not gate part A.

## Outcome (2026-11-18 12:24, `python tools/d040_report.py`; pool 20261118-115336-207697: 3 completed, 0 failed, 0 void)
| instance | first cuOpt incumbent: A6F (5 thr, F) | A6 (3 thr, A725, alone) | inside A9 | presolve_s A6F / A6 / A9 |
|---|---|---|---|---|
| supportcase19 | 2.88 s | none in 600 s | none | — / 12.7 / 24.1 |
| neos-3216931-puriri | 12.3 s | none in 600 s | none | 4.5 / 3.4 / 62.8 |
| dws008-01 | 39.2 s | 54.2 s (1.4×) | 416.6 s (10.6×) | 7.5 / 9.9 / 125.7 |

**By the rule: "footprint is the cause"** (none in 600 s on two instances). Stated beside it, because the rule assumed a
single cause and the data show two:
- The **footprint** (3 A725 threads instead of 5 threads on F) alone loses cuOpt's early hit on supportcase19 and puriri.
- The **EA's GPU co-running** is what slows cuOpt inside A9 beyond that: presolve is about the same alone on 3 threads as
  on 5 (3.4–12.7 s vs 4.5–7.5 s) but 2–19× longer inside A9 (24–126 s), and on dws008-01 the 3-thread footprint costs
  1.4× while A9 costs 10.6×.
- One seed per cell; the two "none" cells are single search paths.
Reading for the record: under D-021's equal-footprint rule (A6F = cuOpt alone on all of F) the stage-1 comparison is the
registered and fair one — I-TREA II splits the same hardware among three solvers, and on cuOpt-hard instances that split
(fewer, slower cores for cuOpt plus a shared GPU) costs more than SCIP and the EA add.
