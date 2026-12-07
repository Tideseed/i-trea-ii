# D-048 search phase: Step 0 and N phase A (CPU probes, 2026-12-05)

Tools `tools/d048/polish_probe.py`, `tools/d048/submip_probe.py` (helpers `probe_common.py`); results
`traces/bench/d048_polish.json`, `traces/bench/d048_submip.json`. HiGHS 1.15.1, 1 thread, one A725 core, nice 19, capped
systemd units (MemoryMax=8G, MemorySwapMax=0), seed 3002. Points checked with `check_vector` against the highspy parse (1e-6).

**Warm incumbent = the best row that passes the checker.** bts4-cta's file row 0 (762,291.6) violates 28 rows by up to
4.1e-3 and fails the check; the incumbent is row 1, checked 762,985.98.

## Step 0: bts4-cta polish LP (2,260 binaries fixed at the rounded incumbent)

| variant | status | seconds | checked objective |
|---|---|---|---|
| a cold simplex, 300 s | Optimal | 12.4 | 762,985.481 |
| b warm from the relaxation's basis | Optimal | 25.3 (+0.6 for the relaxation) | 762,985.481 |
| c IPM + crossover | Optimal | 14.7 | 762,985.481 |
| d worker path (10 s priming, then same row again) | priming: time limit at 10.0 s; second solve Optimal | 10.0 + 12.4 | 762,985.481 |

All four feasible and optimal, checked. The 10 s cold limit is shorter than the cold solve (12.4 s): that is the defect.
Gain over the incumbent 762,985.983: 0.50 (6.6e-7 relative, below the 1e-6 line) and over cuOpt's 762,986: 0.52.
Rule: feasible point exists, so `lp_decode` should change (do not cache TIME_LIMIT rows; escalate the cold limit 10 -> 30 -> 60 s;
warm basis (b) was slower than cold, so no anchor from the relaxation is needed). The predicted "material gain" (35 %) did NOT
materialise: the polish is worth 6.6e-7 relative on this incumbent. The kill rule (no feasible point in 300 s) is not met.

## N phase A: 14 solves per instance (N2 skipped where the file holds one integer assignment), T = 20 s

| instance | control | warm incumbent | solves with a checked better point | best checked value (neighbourhood, s to first better point, solve s) | bar | reaches bar |
|---|---|---|---|---|---|---|
| nag | Optimal, 1260 (not void) | 1,260 | 0 | none; N1, N2 x3, N3 x6 all proven Infeasible under the cutoff in < 0.1 s; N4 x2 time limit | <= 1,247 | no |
| cdma | Optimal (not void); root LP "Not Set" at 0.17 s | -1.5839e15 | 0 | none; N2 x2, N3 x6 Infeasible, N4 x2 time limit | -5.19e15 | no |
| neos-4335793-snake | Optimal (not void); root LP time limit at 60 s (N1 skipped) | 67 | 2 | 65 (N4 k=20, 20.05 s, solve 20.07 s); 66 (N4 k=10, 11.8 s, proven Optimal at 11.9 s); N2, N3 Infeasible | 61 | no |
| pb-grow22 | Optimal (not void) | 0 | 0 | none; N1 "Optimal" at 0.05 s (the cutoff -1e-6 is inside HiGHS's feasibility tolerance, so it returned the start); N3, N4 all time limit with only the start | <= -4,495 | no |
| bts4-cta | Optimal, 762,985.48 (not void) | 762,985.98 | 3 | 746,926.09 (N3 10 % draw 0, first better at 30.6 s, solve 31.9 s); 760,365 and 760,415 (N3 5 %, 26.4 s / 27.8 s) | <= 743,448 | no |

1-flip / 2-flip counts at the incumbent (continuous held; 2-flip = 5,000 uniform + 5,000 row-sharing pairs): feasible improving
1-flips 0 on all five (feasible 1-flips: cdma 43, snake 570, others 0); feasible improving 2-flips 0 on all five
(cdma: 2 feasible of 5,000 row-sharing pairs, none improving; bts4-cta drew no row-sharing pairs with two integers).

Presolved sizes, statuses and seconds for every solve are in the JSON. Honest caveats: (1) on bts4-cta HiGHS ran 32 s against
T = 20 s (the root LP of the 35,000 x 70,000 presolved model is not interruptible), so its three better points arrive after
20 s; (2) "Infeasible" in < 0.1 s on nag, cdma and snake is HiGHS proving, under the cutoff row, that the neighbourhood holds no
better point (checked once on nag: a loose cutoff returns the incumbent); (3) the control on bts4-cta already returns the LP polish
(762,985.48), so most of the 0.34 % found at 5 % is beyond the polish.

## Verdicts

- **Pass (>= 2 non-void instances, a checked better point within the 20 s): by the letter FAILS.** Within 20 s: snake only
  (N4 k=10 at 11.8 s). bts4-cta's better points came at 26.4 / 27.8 / 30.6 s (HiGHS overshoot). Read as "points from the
  20 s-limit solves" the pass holds (snake + bts4-cta). This is a stated deviation, not a re-reading: the letter says kill.
- **Gate: not met in either reading.** No instance reaches its bar (snake 65 against 61; bts4-cta 746,926 against 743,448;
  nag, cdma, pb-grow22 nothing). Under the pass-without-gate rule the build waits for Berk.
- **Kill reading (by the letter), non-void instances: nag, cdma: neighbourhoods proven empty (N dropped at this radius);
  pb-grow22 and bts4-cta: time limit on large presolved models (solver is the limit, R12' on the same files); snake: a 20 s
  N4 (all integers free, local branching) is the only neighbourhood that found anything.**
- **Step 0:** feasible point in all four variants (12-25 s): change the decode (no caching of time-outs, escalating cold limit);
  the gain on the key is 6.6e-7 relative, not material.
