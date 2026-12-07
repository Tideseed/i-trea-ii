# P1 Part A look 1 — SCIP side supported; cuOpt side inconclusive (descriptive); guard passed; look 2 runs (2026-11-25)

**Question.** D-036 § 2–3 / D-038 / D-039: on part A's look 1 (run order 1–27 of `pool-v1`'s test side, seeds 1000 / 1001,
T = 300 s), does A9 (frozen-v2) lift (i) SCIP's weak instances against SCIP alone (A0) — part A's only confirmable claim —
and (ii) cuOpt's weak instances against cuOpt alone (A6F) — descriptive (D-039 § 2) — and does the guard hold?
**Verdict.** **SCIP side: SUPPORTED** — mean d = **0.741 [0.568, 0.875]**, one-sided exact Wilcoxon
p = 0.00049, n = 11 (D-036 § 3 rule: p ≤ 0.025 and the 97.5 % lower bound > 0). **cuOpt side: inconclusive**
(n = 3, mean d 0.299 [-0.100, 0.643], p 0.250; descriptive by D-039 § 2). **Guard: passed** against A0
(mean d +0.634, n 23) and against A6F (mean d **+0.224**, n 23). Joint verdict: not supported
(declared unreachable in advance, D-038). **Enlargement rule: look 2 runs** (the cuOpt side is inconclusive, nothing negative):
the other 5 test instances, then every endpoint is read on all 32 and supersedes this reading.

## What ran
- `jobs/pa-look1.jsonl` ({A9 frozen-v2, A6F} × 27 × seeds 1000 / 1001, 300 s, `ext`, cuOpt 26.10, priority = run order) in
  pools 20261118-122407-346291 (20 blocks), 20261119-070616-1464926 (halted, 1 run voided by a GPU-health fault — the
  incident of 11-19), 20261124-132043-1814476 (34 blocks); `jobs/pa-look1-a0.jsonl` (A0 × 27 × 2, serial on core 5) in
  20261119-071323-1495533. 162 runs kept, 0 failed, 0 skipped.
- Reader: `python -m itrea.analysis.part_a --look 1 --pool-status logs/pool-status-1118c-look1.json logs/pool-status-1119a-look1.json
  logs/pool-status-1124a-look1.json --write-verdict` (read once, 2026-11-25 09:38; reviewed by Fable 5.2 before any outcome
  existed) → `datasets/look1_verdict.json`; inputs pinned: hard_pool.csv d6268dfe…, reference.csv d128af2e….
- d = (P_ctrl − P_arm) / max(P_ctrl, P_arm, 0.2) on seed means, P = Berthold's primal integral to 300 s (D-039 § 4.4).

## Numbers
SCIP side (A9 vs A0, P-testable W_SCIP):

| instance | seeds | P A9 | P A0 | d |
|---|---|---|---|---|
| ca__2015-03-01_reserves_0 | 2 | 0.044 | 1.000 | +0.956 |
| ca__2015-03-01_reserves_1 | 2 | 0.055 | 1.000 | +0.945 |
| ca__2015-03-01_reserves_5 | 2 | 0.064 | 1.000 | +0.936 |
| ca__2015-06-01_reserves_3 | 2 | 0.070 | 1.000 | +0.930 |
| ca__Scenario400_reserves_5 | 2 | 0.129 | 1.000 | +0.871 |
| mad | 2 | 0.222 | 0.722 | +0.692 |
| neos-4300652-rahue | 2 | 0.111 | 0.630 | +0.824 |
| nursesched-medium-hint03 | 2 | 0.895 | 0.986 | +0.092 |
| s100 | 2 | 0.180 | 1.000 | +0.820 |
| tbfp-network | 2 | 0.245 | 0.904 | +0.729 |
| thor50dday | 2 | 0.360 | 0.554 | +0.350 |

cuOpt side (A9 vs A6F, P-testable W_cuOpt; descriptive):

| instance | seeds | P A9 | P A6F | d |
|---|---|---|---|---|
| mad | 2 | 0.222 | 0.623 | +0.643 |
| nursesched-medium-hint03 | 2 | 0.895 | 0.805 | -0.100 |
| thor50dday | 2 | 0.360 | 0.558 | +0.354 |

Guard: A9 vs A0 mean d +0.634 over 23 P-testable look instances (+0.617 over 25 incl. the others);
A9 vs A6F mean d +0.224 over 23 (+0.159 over 26).
Sensitivities (D-039 § 5): SCIP side without PGLib supported (n 6, mean d 0.585);
without the development instances' mates supported (n 10, mean d 0.727).
With / without R33-exposed instances (widden, triptim1, academictimetablesmall exposed by stage 1): owed (report item).

Not P-testable weak instances (feasibility stratum / P-degenerate), median time to first feasible (s, censored at 300):

| instance | A9 | A6F | A0 |
|---|---|---|---|
| academictimetablesmall | 1.4 | 1.3 | 300.0 |
| irish-electricity | 20.2 | 5.9 | 300.0 |
| neos-5049753-cuanza | 237.9 | 108.7 | 300.0 |
| rail02 | 300.0 | 145.6 | 300.0 |

## Caveats
- A9 contains cuOpt: the SCIP-side claim (A9 vs SCIP alone) is the registered one, but cuOpt alone is far stronger than
  SCIP alone on these instances, so it mostly says "adding the GPU partners lifts SCIP" — the comparison with cuOpt alone
  is the informative one and it is a guard (point estimate), not a test.
- Look 1 of two; look 2 (5 instances) is owed by the registered rule and its all-32 reading supersedes this one.
- Two seeds; 300 s; one machine.

## Failures
- 11-19: the look-1 GPU pool halted after 1 run on a GPU-health void (a test suite run beside it; incident 2026-11-19);
  the voided block was rerun whole on 11-24. 5 days lost.
- 11-25: `itrea build-runs` ran while the D-041 development pool was running and recovered a live run's incumbent files
  from its .part file (no part-A effect; the D-041 run is checked when it ends).

## Files
`datasets/look1_verdict.json` (committed), `src/itrea/analysis/part_a.py`, `jobs/pa-look1*.jsonl`; traces `traces/raw/pa-look1*/`.
