# D-044 Relay precondition — can the EA improve cuOpt's stalled solution when it has the GPU? (draft, 2026-11-30)

**Status:** draft plan, for Fable 5.2 review before any run. Development (D-010 § 3). Aim: D-043.
Berk 2026-11-30 (verbatim): "we do not publisg unless we could make i-trea-ii work. why do you or fable 5.2 high think
our approach is fruitless even though it is a promising evolutionary algorithm" → "go ahead, have fable 5.2 review the
plan first".

## Why
D-042 killed the coupled routes, but in every test the EA was starved (A10: nice-10 guest at ¼ duty; A9: one core,
GPU shared with cuOpt). The relay (cuOpt alone until it stalls, then the EA gets the GPU, seeded with cuOpt's
solution) was rejected on that starved evidence. Its precondition was never measured: **given the GPU unshared, does
the EA improve on cuOpt's stalled solution?**

## What the existing traces already show (no runs; `ea.summary.json` / `ea.events.jsonl`, d042-s3b s3002, d042-s3c)
The EA is slow, not just starved. P = 256, but on nag (26 k nonzeros) it evaluated **24 children/s** (21 generations
in 300 s). On fastxgemm, cdma and the FERC cases it managed 23–35/s. On snake it reached 657/s, and on xmas10-2
1,728/s. In nag's gen-10 timing, **repair took 93.2 s and immigrants 49.6 s** (immigrants are repaired too),
against < 0.1 s for evaluation, crossover and mutation. Repair is the GPU feasibility-jump local search (`fj_gpu`),
which ran 21 k moves/s. So almost all EA time goes to repair. Whether that is contention with cuOpt on the GPU or the
repair itself is unknown.

## Plan
**Step A — EA alone, speed only (≈ 10 min, 3 runs).** Arm A5 (I-TREA II alone on the GPU, no exchange), frozen-v2
config, 120 s, seed 3002, on nag, fastxgemm-n3r23s5t6, cdma. Record generations, children/s and per-phase seconds.
Reading: if children/s rises ≥ 5× against A9, contention was the main cost; if not, repair itself is the bottleneck.
No kill rule: this step only measures.

**Step B — relay precondition (≈ 45 min, 6 runs; needs a small code change).**
- Code: a new `seeding.warm_start` option (path to a `sol.json.gz`). The solution is injected at t0 like a solver
  incumbent, checked with D-037 first. Tests run on CPU, and nothing touches CUDA beside a pool.
- Arm A5w: A5 + warm start from the final incumbent of cuOpt alone's 300 s d042-s1b run, at the same seed (3002).
  300 s each, on the six stalled instances. xmas10-2 has no cuOpt solution, so it runs A5 from scratch.
- Win: the EA's best checked solution beats that warm-start value by more than 1 %, or (xmas10-2) the EA finds any
  checked solution.
- **Kill rule (fixed now):** wins on fewer than 3 of 6 → no relay. The EA's search, not the coupling, is the limit,
  and the next work is its repair speed (Step C).
- **Pass:** 3 or more of 6 → a second seed (3003) on the winners, then build the relay (D-041 slice 6, about 2 days).

**Step C — repair profiling (only if Step A shows repair itself is slow).** Kernel-level timing of `fj_gpu` on nag
and fastxgemm: launches, moves/s, sync points. Targets: fewer host syncs, batched launches. This is ordinary
performance work, with tests passing before and after.

## Box and rules
One GPU pool at a time; serving stopped by the usual window chain (`serving-window.sh`, R26 gate, lease), or kept up
if the memory budget allows (EA alone: CuPy pool ≤ 12 GB). Systemd units with MemoryMax + MemorySwapMax=0. Checked
incumbents only (fast checker). cuOpt frozen at 26.10.0. No downloads.

## Open questions for the reviewer
1. Is A5 + warm start the right precondition test, or should the warm start be cuOpt's 120 s solution, so the
   relay's handover time is realistic?
2. Is "≥ 3 of 6 by > 1 %" the right bar, given cuOpt's own spread on these instances is near zero?
3. Should Step C run before Step B? If repair is the bottleneck, Step B measures a known-slow EA.

## Review (Fable 5.2, 2026-11-30)
**Verdict: GO-with-changes.** The relay precondition is the right question and costs about 75 min of GPU. No runs were made for this review; the readings below come from existing traces (`rclock` events' `calls`, d042-s3b s3002).

**1. What the traces add to the draft**
- The traces cannot separate contention from repair cost; Step A decides. Repair rates are flat within each run (cdma children ≈ 430–540 steps/s per lane, immigrants ≈ 900–1,250; snake ≈ 10,000; nag ≈ 450; fastxgemm ≈ 100), but cuOpt reports incumbents from the first seconds in each, so no run has a clean cuOpt-off stretch (the `presolve_s` of 119 s / 270 s in `cuopt.summary.json` is not one).
- The cutoff row is not the main cost: nag is equally slow with and without it; cdma's children calls lose about half their rate with it, its immigrant calls nothing.
- Repair depth is the visible waste. On nag the repair clock stayed at "none" (≈ 2,000 steps, 4.5 s per call) for all 21 generations with zero gain at every level; level 128 costs 0.45 s. On fastxgemm the children call hit the 10 s cap from generation 1; the clock first left "none" near the end (512, then 128, generations 24–26). Whether the gains follow the shorter depth is not read here.
- Immigrants cost as much as children. On cdma about half of P is refilled every generation (shortfall 127), and each refill ("admit" call, 100–220 rows) is repaired uncapped to ≈ 7,000 steps in 6–8 s, more than the children call. On nag, non-children time is 4–8 s of a 12 s generation.

**2. Changes to the plan**
- **Order (question 3): speed first, but as a config variable inside Step B, not as profiling.** Add a second EA configuration "shallow": frozen-v2 with `repair.max_steps: 512, stall_steps: 128` (one variable: repair depth; it bounds immigrants too). Kernel profiling (Step C) waits. Later code candidates: on zero gain the clock picks the cheapest level; admit calls follow the clock's horizon.
- **Step A reads steps/s per lane** from `rclock.calls` (init and children, cutoff on / off) against the A9 values above, not children/s. A5 from scratch differs from A9 in cutoff, clock phase and immigrant share, so children/s would mislead. Contention counts as material at ≥ 3×.
- **Warm start (question 1): cuOpt's 120 s state, EA 180 s.** Source: the best D-037-checked incumbent at t ≤ 120 s from the same seed's 1b A6F run (`cuopt.incumbents.npz`), clipped to bounds. Never `cuopt.sol.json.gz`: cdma's final fails the check. The control then already exists at equal total time (300 s), and snake is a real test (cuOpt alone still moves 66 → 61 between 235 and 250 s).
- **Bar (question 2).** A win = the EA's best checked value at 180 s is more than 1 % better than the comparator, fixed now from the checked A6F runs (best over seeds 3001–3003, any budget): fastxgemm 46,111, nag 1,260, snake 61, cdma −5.19e15 (s3001; re-derive all five with `d042_fastcheck` before the runs and write them into this file). pb-grow22 (cuOpt at 0): a win is a checked value ≤ −4,495 (1 % of best known). xmas10-2 leaves the count: it has no warm start, and the EA found nothing there in A9 or A10. **PASS: the same ≥ 3 of 5 instances win at both seeds, in either configuration (two chances, declared), with at least 2 outside cdma.** fastxgemm + cdma alone is what A9 already showed, so it is no new information → KILL. A KILL means: no relay with the EA at this repair speed, and the next work is repair speed; it does not close the EA. Report beside it the share of cuOpt's gap to best known that is closed (fastxgemm: 46,111 against 174 known).
- Run both seeds up front: D-042's one-seed readings flipped, and the EA's spread is not near zero.

**3. Flaws to fix before the runs**
- `_NOX` turns the exchange off, so `_receive` is never polled: the warm start needs its own path (a pending `ORIGIN_INJECTED` batch, `repair=False`). Mechanism check before any outcome is read: `best_key` at generation 0 equals the warm value, the cutoff is set, and the final checked best is never worse.
- An injected row is not the EA's "own" feasible member, so the clock stays in phase "pre" (uncapped) until the EA finds one. State this in the note; the shallow configuration bounds it.
- A5's EA runs on the lane's A725 cores (`pair.py`: `cores = list(lane.a725)`); A9's had an X925 core, and `lp_stream` is off in A5. Record both; neither blocks.
- Use the serving window for A and B. With flashnext-tf up, the GPU has another tenant and the speed reading is not comparable with the A9 traces.
- cdma: cuOpt's valid incumbents are weak because of the singleton-row defect, so a cdma win is flagged, hence "2 outside cdma".

**4. Approved run list** (one chain, serving window, lease, MemoryMax + MemorySwapMax=0, checked incumbents via `tools/d042_fastcheck.py`)
1. Before the window: `seeding.warm_start` and the shallow configuration, CPU tests, merged (no commit to `src/` or `configs/` while the pool can launch). In the window first: the GPU cold-cache test.
2. Step A: A5 frozen-v2 × {nag, fastxgemm-n3r23s5t6, cdma} × seed 3002 × 120 s = 3 runs. Measurement only; it does not gate B.
3. Step B: A5w × {frozen-v2, shallow} × {fastxgemm-n3r23s5t6, nag, cdma, neos-4335793-snake, pb-grow22} × seeds {3002, 3003} × 180 s = 20 runs, about 65 min.
4. Not approved now: xmas10-2, FERC, Step C profiling, the relay build. Each needs B's reading first.

## Implementation and fixed comparators (2026-11-30 evening, before any run)
- `seeding.warm_start` (src/itrea/config.py, in `_LATE_DEFAULTS`; `Engine._warm_start`): one ORIGIN_INJECTED row, src
  "warm", never repaired, joins generation 0's candidate set; repository-relative paths resolve from ROOT. Tests:
  `tests/test_d044_warm_start.py` (warm row in gen 0, best never worse, off by default, hash unchanged); frozen-v2
  hash still 835c7c5a249c; 165 related tests pass (CPU).
- `configs/frozen-v2-shallow.yaml`: frozen-v2 with repair.max_steps 512, stall_steps 128 (hash f80ebc69036d).
- Warm starts `datasets/d044_warm/<name>__s<seed>.sol.json.gz`: best D-037-checked cuOpt incumbent at t ≤ 120 s of
  the same seed's d042-s1b run, clipped (all re-check OK): fastxgemm 46,111 (s3002) / 47,084 (s3003); nag 1,260 / 1,260;
  cdma −1.58e15 / −4.41e15; snake 67 / 71; pb-grow22 0 / 0.
- **Comparators re-derived (checked, best over A6F seeds 3001–3003, any budget; `datasets/d044_warm/comparators.json`):**
  fastxgemm **42,084** (s3001 at 120 s — stricter than the review's 46,111), nag 1,260, cdma −5.19e15, snake 61,
  pb-grow22 0 (win threshold ≤ −4,495). A win = the EA's best checked value at 180 s is > 1 % better than these.
- Jobs: `tools/d044_jobs.py` → `jobs/d044-a.jsonl` (3), `jobs/d044-b.jsonl` (20). Chain `logs/chain-1201a.sh`, timer
  2026-12-01 07:30 (serving window, lease to 10:45, restore 10:35).

## Addendum (Fable 5.2, 2026-12-01): the D-044 reading and SCIP
1. **The KILL stands as written; no bar moves** (no runs here; traces only). The bar was fixed before the runs. The same-seed 300 s reading is a KILL
   too, by the pre-declared shape: fastxgemm wins at both seeds, cdma at s3003 only, snake is worse at both (67 / 71 vs
   61 / 70), nag and pb-grow22 equal → 1 of 5, and "fastxgemm + cdma alone" was declared a KILL in advance. The fastxgemm
   gain is real but is A9's again (44,102 / 43,114): 4–11 % of a gap from 46,111 to 174 known.
2. **SCIP: probably no; a 6-run screen settles it, as a rider on the next window, never a window of its own.** In A9
   the EA posted cuOpt's rows to SCIP (posts with cuOpt rows: nag 2 / 2, snake 49 / 54, cdma 1 / 1) and SCIP held the
   best nowhere in 300 s. The gap in that evidence: cuOpt was slowed there, so SCIP got its rows late and worse.
   Screen: A3 frozen-v2 + `seeding.warm_start`, EA side only (the EA's first post hands the row to SCIP; no new code)
   × {nag, neos-4335793-snake, pb-grow22} × seeds {3002, 3003} × 180 s = 6 runs, ≈ 25 min. Mechanism check (events): SCIP
   accepts a row at the warm value before 30 s, else the run is not read. Win = best checked value > 1 % better than
   D-044's comparators (nag < 1,247.4; snake ≤ 60; pb-grow22 ≤ −4,495). **PASS: ≥ 2 of 3 at both seeds** (no D-044 PASS is
   possible without them) → then fastxgemm + cdma. Else SCIP is closed for the relay. Record each win's source.
3. **Next lever: feasible material beside the incumbent, not repair speed** (corrects my "repair speed next"; Step C is
   dropped). On nag and snake the population held one feasible member in every sampled generation (`feas_share` =
   1 / pop, 8 runs, up to 308,000 children): nothing feasible to recombine, at any generation count. The armed cutoff row
   lets repair end "feasible" only below the incumbent, so feasible-but-worse children are never kept or even seen.
   One variable each, same 5 instances, seeds and bar, in this order: (a) `repair.objective_mode: none` after the warm
   start (repair clock off, depth fixed): do children become feasible at all, and does recombining them improve?
   (b) warm-start with all of cuOpt's distinct checked incumbents; (c) children as k-variable mutations of feasible
   members. cuOpt's own local search already works from its incumbent and stalls: if (a)–(c) fail, the relay is closed.

## Run list for the addendum (2026-12-01 09:5x, fixed before the runs) — `jobs/d044-c.jsonl` (16 runs, 180 s)
- **SCIP rider:** A3 frozen-v2 + warm start × {nag, snake, pb-grow22} × {3002, 3003}. Mechanism: SCIP accepts a row at
  the warm value before 30 s (events), else not read. Win: best checked > 1 % better than D-044's comparators (nag <
  1,247.4; snake ≤ 60; pb-grow22 ≤ −4,495). PASS = ≥ 2 of 3 at both seeds → fastxgemm + cdma follow; else SCIP closed for the relay.
- **Lever (a):** A5 + warm start, `configs/frozen-v2-nocut.yaml` (cutoff row off → repair clock off, fixed depth 2000 /
  100, hash 036035025e56) × the 5 D-044 instances × {3002, 3003}. Read by D-044's rule and bar (same ≥ 3 of 5 at both
  seeds, ≥ 2 outside cdma). Also reported: feasible members per generation (`feas_share` × pop).

## Result (added 2026-12-07)
**KILL: the EA relay won 0 of 5; addendum (SCIP rider, no-cutoff EA) 0 wins in 16 runs.** Numbers and dates: [[Development log]] § "D-044 …" and "D-044 addendum …". Search line closed by [[D-051 Search line stops — checkpoint 2026-12-07]].
