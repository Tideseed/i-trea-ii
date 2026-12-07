# W1 Where a partner can and cannot help a stalled cuOpt — development write-up (DRAFT, 2026-11-26)

> 2026-12-07: unpublished; superseded by the closing note (D-051).

**Status:** draft, development and descriptive (D-010 § 3), not confirmatory; not for publication without Berk's yes.
Aim: [[D-043 The aim — I-TREA II helps cuOpt tackle the hardest problems better|D-043]]. Plan and decisions:
[[D-042 Faster screening for a niche (draft, Fable review 2026-11-25)|D-042]]. Numbers: [[Development log]] (sections
D-042 stages 0, 1, 3; stage 2 oracle; stage 3b block 1).

## Summary
On MIPLIB 2017 hard / open instances, NVIDIA cuOpt 26.10 (5 threads + the GPU of a DGX Spark) often stalls within
seconds far from the best known solution. We tested three ways a partner could help it there. None helped on more
than one of six instances:
1. **Feeding cuOpt during the run** (its solution callback): cuOpt asks for outside solutions only when its own search
   improves, so a stalled cuOpt never asks. A partner's 14.8 % better solution (cdma) was offered and never taken.
2. **Handing cuOpt a better solution at start (MIP start)**: cuOpt keeps it (best-known starts kept on 6 of 6) but
   improves on a moderate start on only 1 of 6 in 120 s. Any gain must come from the partner's own search.
3. **The partner's own search (I-TREA II's GPU EA, seeded by cuOpt)**: better than cuOpt alone on 1 of 6
   (fastxgemm-n3r23s5t6, −4.4 %), and sharing the machine made cuOpt itself slower and worse on others.

## Findings
- **Hardness map.** 24 instances drawn with a fixed seed from 198 on-disk hard / open instances (+ 4 FERC UC cases):
  14 of 23 readable are hard for cuOpt alone at 120 s (2 no solution; 9 with gap ≥ 10 % to the best known; 3 FERC by a
  weak proxy). On the six re-run at 300 s (2 more seeds) the gap at 300 s equals the gap at 120 s: **cuOpt stalls**,
  and its seed-to-seed spread there is near zero.
- **Callback limit** (stage 3, A10, 6 runs): 0 offers taken by a stalled cuOpt.
- **Oracle** (stage 2, MIP start from MIPLIB solutions, 6 × {none, moderate, best} × 120 s): intake 4 of 6 (moderate;
  cuOpt refused two starts on its bound check that pass our 1e-6 check), lift 1 of 6 (snake 43 → 41).
- **Partner search** (stage 3b, A9, 6 × 300 s): 1 of 6 wins; the EA ran only 21–27 generations on the large instances.
- **Cost of sharing** (D-040, stage 3b): cuOpt's presolve slows 2–19× beside the EA on the GPU (snake 270 s vs 28 s).
- **Where cuOpt still improves** (stage 3c, FERC unit commitment, 2.2 M nonzeros, 3 × 300 s): the coupled arm lost on all
  three (bounded d −0.41 / −0.67 / −0.63; final objective 2–3× worse on two); its cuOpt, on three cores, fell far
  behind cuOpt alone. Checked incumbents only (0 of 7,638 failed).
- **cuOpt reports infeasible incumbents on cdma** (18, every seed, alone and coupled): 2–4 rows violated by 100 %
  relative, under two independent readers. Candidate defect (objective scale ~1e16); needs a minimal repro.

## What this does not show
Two seeds for stages 2 and 3b, one for stage 3; 120–300 s budgets; one machine; six instances for the mechanism tests. No claim that
no partner can help cuOpt — only that these three routes, as built, do not on these instances.

**Replication (seed 3003, 2026-11-26):** stage 3b and the oracle repeat on every verdict and on the same instances
(fastxgemm the only EA win, 43,114; snake the only lift, 43 → 40; cdma / nag moderate starts refused again).

## Still needed before publication
~~The two refused starts diagnosed~~ — done: values outside bounds by ≤ 1.6e-8; cuOpt's start check is exact
(upstream-facing note only with Berk's yes; a clipped-start re-run is owed); the stage-1 hardness rule re-read on checked incumbents (build-runs).
