# D-039 Before part A runs — PGLib reference top-up, P-test membership by D-002, A0 serial, and five run rules (2026-11-17, Claude Code on the Fable 5.2 advisor's decisions, under Berk's delegation)

**Status:** **decided 2026-11-17 before any part-A run; stated deviations from prereg-v2 where marked.** Berk 2026-11-17:
today's experiment questions go to the Fable 5.2 advisor, no wait for his approval (publishing excepted). Source: the
Fable 5.2 pre-run review (`~/.local/state/itrea/fable-review-20261117/review.md`, NO-GO with one blocker) and its
decisions (`q1-answer.md`). Supersedes nothing; narrows [[D-036 prereg-v2 — targets verbatim, sets and hashes, a two-look confirmatory test that starts with the smallest significant set]]
and [[D-038 Part A with five cuOpt-weak instances — D-036 kept as registered, look 1 = the first 27]] where stated.

## 1 References for the 12 non-MIPLIB test instances (blocker B1) — stated deviation
`datasets/reference.csv` did not exist (D-002 §1 step 4, §4: references frozen before the confirmatory runs).
- **Top-up:** cuOpt alone (A6F), **1 h, seed 903** (outside {1000, 1001}), cuOpt 26.10, harness `ext`, D-037's checker,
  on the 6 PGLib test instances (`make_jobs ref-topup`, `jobs/ref-topup.jsonl`, split `label`).
- **Rule, frozen before any part-A run:** MIPLIB = `.solu`; PGLib / ML4CO = the best D-037-checked objective of the runs
  outside part A on that instance: SCREEN seeds 900 / 901, A6F@wcu seed 902, A6F@ref seed 903 (`tools/part_a_references.py`
  → `datasets/reference.csv`, source run listed). A top-up that voids falls back to the other runs.
- The labels and `p_degenerate` stand as frozen at `prereg-v2` (computed against provisional references) and are not
  recomputed — `item_placement_9912` stays at mean P 0.494, not W_SCIP.
- Best-of-study (part A included) is reported beside as D-002 §4's sensitivity.

## 2 P-test membership follows D-002's letter (S1)
The feasibility stratum and P-degenerate instances are **not** in the P test (D-002 §4, §6); they are read on
time-to-first-feasible / time-to-target. Look 1 stays run order 1–27 (D-038).
- **Consequence, declared now:** the cuOpt side has **3** P-testable W_cuOpt instances (thor50dday,
  nursesched-medium-hint03, mad); its smallest one-sided exact p is 1/8 → the cuOpt side is **descriptive** (d, guard,
  time-to-target). **A9 vs A0 on W_SCIP (11 P-testable in look 1) is part A's only confirmable claim.**

## 3 A0 (S2)
A0 runs **serially on core 5** (`--layout screen --cpu-lanes 1`, the 26.10 interpreter) **after** the GPU pool: an
unmeasured multi-lane slowdown would inflate exactly the confirmable d. ≈ 4.8 h CPU.

## 4 Run rules
1. **Order (S3):** jobs carry `priority = run_order`; a look cut by windows is a prefix of the registered order.
2. **Between windows:** no A9 / A6F / A0 outcome of part A is read, built into a table, or looked at between windows; the
   reader refuses an incomplete look.
3. **Twice-void block:** a block that voids twice (e.g. on `cuopt_memory`) is skipped; that instance-seed has no d;
   an instance with no d on either seed leaves the look, reported "n of N" with the cause. No third attempt.
4. **ε = 0.2 (author item 3):** the floor applies to **d itself** (the one d used for the co-primary test and the guard
   alike), at T = 300 s, replacing D-002's 10⁻³.
5. **Gates (S4):** test jobs must carry harness `ext`, cuOpt 26.10, seed 1000 / 1001, T = 300 s, an instance on the test
   side of the pool, and (outside look 1) `datasets/look1_verdict.json` (pool.py `_check_part_a_jobs`).

## 5 Pre-specified sensitivities
SCIP side with and without PGLib (six correlated `ca` cases); without the development instances' group / family mates
(`ca__Scenario400_reserves_0`, `_5`, `rail02`); with and without R33-exposed instances.

## 6 glass4 — stated deviation
D-037 listed the glass4 re-reading as owed before the tag; the tag was set without it (2026-11-17). It is a development
instance, not in part A; the re-reading is done before the v1 report.

## Addendum 2026-11-17 11:2x — the Fable 5.2 reader review (`~/.local/state/itrea/fable-review-20261117/reader-review.md`)
Recorded before any part-A outcome exists:
- **Guard membership:** decided on the **P-testable** look instances (P is not the endpoint on the feasibility stratum
  or P-degenerate instances, D-002 §4); the all-instance mean is printed beside it.
- **Enlargement (stated, as registered):** the cuOpt side (n = 3, descriptive) still enters D-036 § 3's rule. With three
  values the bootstrap upper bound is about max d: three d < 0.05 read *negative* and end the test at look 1, three d < 0
  read *arm worse*; otherwise look 2 runs (the other 5 instances) and every endpoint is read on all 32, superseding the
  look-1 SCIP-side reading. This was not a design goal; it is what the registered rule does with n = 3.
- **No reading between windows (§ 4.2) in practice:** `itrea build-runs` prints a mean P per set and arm, so it is not
  run while a look is incomplete; the reference freeze builds before the first part-A run.
- **Skipped blocks** are taken only from the pools' status files (`skipped`, set + block), copied per window; a GPU skip
  never excuses an A0 run; a skipped block keeps none of its arms.
- **Inputs pinned:** the reader refuses unless `hard_pool.csv` hashes to prereg-v2's `d6268dfe…` and `reference.csv` to the
  hash written into `part_a.REFERENCE_SHA256` at the freeze; a verdict file is written once.
- **Look 2** reading (all 32 over both looks' sets) is implemented only if look 1's verdict calls for it.

## Addendum 2, 2026-11-18 07:1x — part B stage 1's hint reader (`itrea.analysis.itx_hint`, two Fable 5.2 reviews)
- Stage 1 on D-035's strata is **15** instances (D-024 was written for 25 on 26.08's); D-024's simulated P(hint) figures
  were for n = 25 and are not re-simulated. The rule is unchanged: ratio of means of call-clock `pt_gams` A9 / A6F ≤ 0.95,
  decided with the exposed instances (2 of the 15), reported without them and without pairs holding a failed run.
- Run selection = stage 2's (`itx_report.select` + `registered_values()`); one run hash / prereg tag / split per arm.
- Read once: the first reading writes `datasets/itx_stage1_hint.json`. An INCOMPLETE stage 1 (a block the pool skipped)
  prints only the skipped blocks — no ratio — and its consequence, like removing that file for a later complete
  reading, is Berk's.
- A void-log move of a finished stage-1 run refuses the reading only if it was a redraw (`rerun-failed`, a split-block
  resume); a registered void cause moving a finished sibling aside is an ordinary requeue.
