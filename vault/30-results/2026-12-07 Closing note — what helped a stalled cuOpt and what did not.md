# Closing note — what helped a stalled cuOpt and what did not (2026-11-25 → 2026-12-06)

**Question.** Does I-TREA II help cuOpt on instances where cuOpt alone stalls (D-043)? Exploratory / development.
**Verdict.** Not shown reliably. A sub-MIP relay on cuOpt's incumbents helps on 4 of 8 instances at two seeds; the EA's
own share holds on one instance (nag) at about a coin flip per run. Search stopped (D-051).

All numbers are development readings from `Development log.md` (sections named below), checked incumbents (D-037,
1e-6), cuOpt 26.10.0, one DGX Spark. cuOpt alone = A6F (5 threads), same seed, 300 s unless stated.

## Finding hard instances
| screen | read | kept | verdict |
|---|---|---|---|
| D-042 stage 1 (MIPLIB + energy) | 23 | hard for cuOpt 14 | 6 stalled carried on |
| D-047 wider screen | 13 | 4 | FAIL (no win at both seeds) |
| D-049 fastxgemm/hgms30-shaped | 11 | 1 (ruwer) | FAIL |

## Routes tried (wins over cuOpt alone)
| route | result | log section |
|---|---|---|
| A10 two-way exchange (cuOpt callback) | 0 of 5 useful offers → KILL | D-042 stage 3 |
| Oracle MIP start (lift cuOpt) | 1 of 6, both seeds (snake) | D-042 stage 2 |
| A9 (SCIP ↔ EA ← cuOpt) | 1 of 6, both seeds (fastxgemm) → KILL | D-042 stage 3b |
| A9 on FERC unit commitment | 0 of 3 → KILL | D-042 stage 3c |
| EA relay from cuOpt's 120 s solution | 0 of 5 → KILL | D-044 |
| + SCIP rider / no-cutoff EA | 0 wins in 16 runs | D-044 addendum |
| Three-rank fix (F1) + all cuOpt incumbents (F5) | fastxgemm wins at both seeds; others no | D-045 |
| fastxgemm family | 8 of 8 pairs, 21–71 % below cuOpt's stalled value → PASS | D-046 |
| speed roadmap (R1b, R2, R3a, R5, decode fix) | generations ×1.3–13, best values unchanged | D-048 |
| sub-MIP worker in the EA (arm 2) vs sub-MIP alone (arm 3) | each beats cuOpt alone on 4 of 8 at two seeds, different sets | D-048 phase B |
| EA share on nag | arm 2 7 of 14 cells reach 1,200, arm 3 0 of 12 | D-048 phase C, D-050 |
| N2 restarts (D-050) | 3 of 6; replay 34 / 180 = 18.9 % per try; share grid best 25 % → KILL / stop | D-050 |

Best values seen (single runs, development): fastxgemm-n3r23s5t6 9,084 (cuOpt alone 46,111 / 47,084 at 300 s), snake 44
(cuOpt alone 67 / 71).

## Caveats
- Two seeds at most per cell; no confirmatory test; the arm-3 band rests on 6 sub-MIP draws.
- pb-grow22's sub-MIP gain is 2 of 6 draws; cdma's cuOpt-alone values are depressed by cuOpt issue #2382 (infeasible
  points on singleton rows); frozen-v2 ran with Rank 1 at one member until D-045 (D-044 / D-045).
- The relay gives cuOpt 120 s and the sub-MIP 180 s on one thread; neighbourhood search around a solver's incumbent is
  standard (RINS, local branching), so the relay's gain is not a new method.

## Failures
Window incidents (pool deadline too short 2026-12-06; memory incident 2026-11-28) are in the private incident log.
Raw-incumbent misreads before D-037 checking were corrected (cdma); development-log corrections are dated in place.
