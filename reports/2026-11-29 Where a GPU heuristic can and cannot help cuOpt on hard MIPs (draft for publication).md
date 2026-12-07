# Can I-TREA II, a GPU evolutionary heuristic, help NVIDIA cuOpt where it stalls? Three routes on hard MIPLIB instances

> 2026-12-07: unpublished; superseded by the closing note (D-051).

*2026-11-29. Author: Berk Orbay. Measurements and text prepared with Claude Code (Anthropic Claude Opus 5.5). Before
each stage's runs we fixed a stop rule, i.e. the result that would end that line of work; the decisions were taken with
Claude Fable 5.2 (Anthropic) as advisor. A development note, not a benchmark and not a confirmatory test: one
machine, one to three seeds per cell, 120–300 s. cuOpt 26.10.0 throughout; 26.10.1, released 2026-11-12, was not
tested.*

## Summary
On hard and open MIPLIB 2017 instances, NVIDIA cuOpt 26.10.0 (five CPU threads plus the GPU of a DGX Spark) often finds
a first solution within seconds and then improves little in 120–300 s, far from the best known value. We tested three
ways a partner process could help it there, with I-TREA II, a GPU evolutionary algorithm, as the partner:

1. **Feed cuOpt during the run** through its set-solution callback. cuOpt calls that callback only when its GPU
   population gets a new best, so once it stalls it no longer asks. On cdma a partner solution 14.8 % better than
   cuOpt's best checked incumbent was ready from 163 s and never requested.
2. **Hand cuOpt a better solution at the start** (MIP start). The starts came from the MIPLIB solution archive, not
   from the partner. cuOpt accepted a moderate start on 4 of 6 instances and refused it on 2. In 120 s it ended better
   than the start on 1 of those 4, at both seeds. So a restart would gain what the handed solution is worth, and little
   more.
3. **Run the partner beside cuOpt on its own core** (I-TREA II's coupled setup). It ended 4–8 % lower than cuOpt alone
   on 1 of 6 instances at both seeds (fastxgemm-n3r23s5t6), with both still far from the best known value. In this
   setup cuOpt gets three of the five cores, and that cost it more than the partner added; on three large
   unit-commitment cases cuOpt alone won all three.

Along the way we found that cuOpt 26.10.0 returns infeasible incumbents and final solutions on MIPLIB `cdma` (section 5).

## 1. Where cuOpt alone struggles
We drew 18 instances with a fixed seed, one per group, from 198 hard or open MIPLIB 2017 instances outside the
benchmark set (12 open, 6 hard; filter: never run here, not infeasible, 20,000–1.5 M nonzeros, ≤ 300,000 variables,
≤ 400,000 rows). We added the 2 hard instances tagged "feasibility" and 4 FERC cases of the PGLib unit-commitment
library (2.0–2.2 M nonzeros). Each ran once with cuOpt alone for 120 s. One instance (amaze22012-07-04i) could not be
read by our MPS reader (HiGHS) and was dropped. The rule, fixed before the runs: an instance is *hard for cuOpt* if it
has no solution in 120 s, a first solution after 30 s, or a gap of at least 10 % to the best known value at 120 s. The
gap is |z − z*| / max(|z|, |z*|), so it is at most 1.

**11 of the 19 MIPLIB instances are hard for cuOpt** by that rule:
- 2 have no solution: xmas10-2 and neos-3237086-abava;
- 9 have a gap of 10 % to 100 %: polygonpack5-15, fastxgemm-n3r23s5t6, nag, sct1, cdma, pb-grow22, tbfp-bigm,
  neos-4335793-snake and adult-regularized. Four of them are just over the line (10–13 %).

None had a late first solution. The FERC cases have no reference value, so we used a weaker proxy, fixed with the
rule: cuOpt improved by more than 10 % between its first and last solution. 3 of the 4 FERC cases meet it. They are
hard by the rule but not stalled: their first solution came at 5.9–8.9 s, and cuOpt was still improving at 120 s. The
fourth improved by 5.6 % and counts as easy.

Counting only incumbents that pass our independent check (section 6) gives the same set, with two exceptions. cdma's
gap at 120 s is 0.79 rather than 0.32 (section 5). milo-v12-6-r1-75-1 has no valid solution: its only incumbent misses
one row by a relative 2e-6, a tolerance effect.

Six of these instances ran twice more for 300 s, at two further seeds. On five, 300 s changed little:
- fastxgemm stayed at gap 0.996 at both seeds, though its objective moved: 42,084 at 120 s, then 46,111 and 47,084 at
  300 s (different seeds);
- pb-grow22 stayed at 1.000, stuck at the trivial 0;
- nag stayed at 0.262;
- snake went from 0.649 at 120 s to 0.557 and 0.614 at 300 s;
- xmas10-2 had no solution in any of the three runs.

The stall is therefore shown on these six. For the other class-G instances we have only one 120 s run.

## 2. Feeding cuOpt during the run does not reach a stalled cuOpt
cuOpt 26.10 lets a caller register a set-solution callback. In cuOpt's source (`population.cu`, tags v26.10.00 and
v26.10.01), the callbacks run inside `add_solution` only when the GPU population gets a new best feasible solution.
A stalled cuOpt gets none, so it does not call the callback again. This is a design choice, not a defect. A periodic
poll would open this route.

We ran I-TREA II beside cuOpt, one 300 s run per instance, with I-TREA II queueing its checked solutions for the
callback. On five of the six instances it never held a solution better than cuOpt's own, so there was nothing to
hand over. On cdma it held a solution 14.8 % better than cuOpt's best checked incumbent in that run from 163 s on.
cuOpt's last callback call had been at 7.2 s, so the solution was never requested. On cdma, cuOpt alone reaches
better valid values in other runs (−4.41e15 and −5.19e15, against the partner's −4.29e15).

## 3. A better start is kept, but cuOpt barely builds on it
We handed cuOpt two MIP starts per instance from the MIPLIB solution archive: a moderate one (the archive's first
entry, already better than cuOpt's stall on all six) and the best one that passes our check. Each run had 120 s, at
two seeds. The starts were checked; the results are cuOpt's own reported values.

| instance | cuOpt alone | moderate start → result | best start → result |
|---|---|---|---|
| fastxgemm-n3r23s5t6 | 49,084 | 27,087 → 27,087 | 174 → 174 |
| pb-grow22 | 0 | −82,358 → −82,358 | −449,536 → −449,536 |
| neos-4335793-snake | 67 | 43 → **41** | 27 → 27 |
| cdma | not comparable (section 5) | refused by cuOpt | −2.31e16 → −2.31e16 |
| nag | 1,260 | refused by cuOpt | 930 → 930 |
| xmas10-2 | no solution | −489 → −489 | −497 → −497 |

All six are minimisation problems. The table shows seed 3002; seed 3003 gave the same verdicts, with snake 43 → 40.

- **Best starts.** cuOpt kept every one. They are at or near the best known value, so keeping them says little.
- **Moderate starts.** These are the real evidence. cuOpt accepted 4 of 6 and ended better than the start only on
  snake.
- **Refused starts.** cuOpt refused the moderate starts of cdma and nag ("initial solution violates variable bounds").
  Those vectors lie outside a variable bound by at most 1.6e-8, which our 1e-6 check accepts; a tolerance on
  start-vector bounds would avoid this.
- **No solution alone.** On xmas10-2 a handed solution gives cuOpt a solution it never finds alone.

## 4. The partner's own search
**The setup.** In I-TREA II's coupled setup:
- the evolutionary algorithm runs on one performance core and the GPU;
- SCIP 10 runs on one performance core, and the two exchange solutions;
- cuOpt runs on the three efficiency cores, shares the GPU, and streams its solutions to the evolutionary algorithm.

The comparison is cuOpt alone on all five cores. Both arms use the same five of the Spark's 20 cores; that
equal-footprint rule keeps the comparison fair. Each run had 300 s, at two seeds. "Who" in the table is the process
that held the best checked solution.

| instance | coupled best (who) | cuOpt alone, seeds 3002 / 3003 | win? |
|---|---|---|---|
| fastxgemm-n3r23s5t6 | 44,102 / 43,114 (EA, EA) | 46,111 / 47,084 | yes, both seeds (4–8 % lower; best known 174) |
| pb-grow22 | 0 / 0 (cuOpt) | 0 / 0 | no |
| neos-4335793-snake | 89 / 77 (cuOpt, cuOpt) | 61 / 70 | no (worse) |
| cdma | −7.81e15 / −1.06e15 (EA, cuOpt) | −1.58e15 / −4.41e15 | seed 3002 only; seed 3003 worse |
| nag | 1,380 / 1,380 (cuOpt) | 1,260 / 1,260 | no (worse) |
| xmas10-2 | none | none | no |

**The stop rule** required a win at both seeds on at least 2 of the 6; only fastxgemm qualifies. Even there, two
seeds do not show a gain clearly larger than cuOpt alone's own spread.

**The evolutionary algorithm** completed only 21–34 generations in 300 s on the large instances (FERC included). On
xmas10-2 it found no solution in about 2,000 generations.

**cuOpt inside the coupled setup** has three efficiency cores instead of five. On snake its presolve took 270 s
instead of 28 s, leaving about 30 s of search, so the snake row mostly measures that. On snake and nag, cuOpt inside
the coupled run ended worse than cuOpt alone.

**The same held where cuOpt was not stalled.** We compared the two arms on the three FERC unit-commitment cases (one
300 s run each; primal integral against the best value either arm found). cuOpt alone won all three; all 7,638
incumbents passed our check.

| FERC case | cuOpt alone, final | coupled setup, final | cuOpt inside the coupled run |
|---|---|---|---|
| ferc__2015-06-01_lw | 64.2 M | 131.1 M | 136.6 M |
| ferc__2015-01-01_hw | 84.6 M | 261.3 M | 284.9 M |
| ferc__2015-11-02_lw | 120.6 M | 130.2 M | 130.2 M |

## 5. cuOpt 26.10.0 returns infeasible solutions on cdma
cdma has singleton rows `-1.2e6 * x <= rhs` on binaries, which force `x = 1`.
- **Incumbents.** In three runs of cuOpt alone, 12 of the 22 incumbents it reported have such an `x = 0`, and the
  final solution returned by `Solve()` is infeasible in the same way.
- **Toy model.** A 20-line model reproduces it on 26.10.0 with default presolve: `min x, x binary, -a * x <= -7`
  returns `OPTIMAL` with `x = 0` once the implied bound `7/a` is 1e-5 or below. HiGHS and SCIP return `x = 1`.
- **Workaround.** With presolve off and `mip_integrality_tolerance = 1e-9`, the cdma incumbents and final solution pass.

Reported as NVIDIA/cuopt#2382 (https://github.com/NVIDIA/cuopt/issues/2382). All cdma numbers in this note use checked incumbents only.

## What this does not show
No claim that no partner can help cuOpt: these three routes, as built, did not on these instances. The limits:
- six instances for the mechanism tests and three for unit commitment;
- one to three seeds, and no cuOpt-alone replicates beyond two seeds;
- 120–300 s per run, on one machine;
- MIP starts taken from the archive, not from the partner.

The cuOpt numbers are not a benchmark of cuOpt: five threads, instances chosen for being hard for it, our clock.

## 6. How the numbers were checked
Every stored incumbent was re-checked against the model as read by a second library: HiGHS's parse for cuOpt's
vectors, SCIP's parse for the evolutionary algorithm's. The tolerance is 1e-6, absolute on bounds and integrality and
relative to max(1, |side|) on rows, and the recomputed objective had to agree. Results use checked incumbents only,
except the oracle results in section 3 (cuOpt's reported values; the starts were checked).

Versions: cuOpt 26.10.0, HiGHS 1.15.1, SCIP 10.0 (PySCIPOpt 6.2.1), CuPy 14.2.0; NVIDIA DGX Spark (GB10, 20 Arm cores),
driver 580.173.02, CUDA 13.0. Instances come from miplib.zib.de and PGLib-UC and are not redistributed. The code,
decision records and run records are not yet public.
