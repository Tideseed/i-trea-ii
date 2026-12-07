# D-042 Faster screening for a niche (draft, Fable review 2026-11-25)

**Status:** draft by Fable 5.2. Independent review by Claude Code (Anthropic Claude Fable 5.2) on Berk's ask of
2026-11-25. § 8 and § Today are **decided by Fable 5.2 under Berk's delegation 2026-11-25** ("have fable 5.2 make
important decisions. don't wait for me to answer unless critical permissions"); Berk can overturn any of them. Development only (D-010). Reads under the aim of
[[D-043 The aim — I-TREA II helps cuOpt tackle the hardest problems better]]: the unit of comparison is cuOpt with
I-TREA II against cuOpt alone; results against SCIP alone are context, not good news.

Numbers marked *(descriptive)* were computed for this review from `datasets/runs.parquet` (file of 2026-11-25 09:37) or
from raw traces, with no registered reader. They are not findings until a result note carries them.

## 1. Review verdict

**No experiment so far shows that I-TREA II helps cuOpt on instances where cuOpt struggles.** One lead exists, on
instances that are not hard for cuOpt.

| evidence | what it shows for the aim |
|---|---|
| Part B stage 1 (15 cuOpt-hard MIPLIB instances, 1 seed, 600 s) | Against: ratio A9 / cuOpt alone 1.73, worse on 10 of 15. The 4 better cells come from SCIP and the EA, not from a better cuOpt. Inside A9 cuOpt is starved (D-040: 3 small cores, shared GPU, presolve 2–19× longer). |
| D-041 development test, partial (21 completed runs on 5 instances at 12:16; 7 A10, 7 A10o) *(descriptive)* | Against, so far: **the EA mostly trails cuOpt.** Offers reached cuOpt in 5 of 14 EA runs, on 3 of 5 instances (dws008-01, momentum1, neos-1354092); none on neos-4722843-widden and supportcase19. On dws008-01 all 15 offers (A10 5, A10o 10) were equal to or worse than cuOpt's best when they arrived (e.g. 47,648 against 47,646; 40,246 against 39,887): the EA was re-sending slightly older cuOpt-level points. Only momentum1 had offers better than cuOpt's best, both late (456 s: 0.02 % better; 587 s: 7.7 % better); both were written. An A10 run with no written offer is an A10o run, so its outcome difference is noise. |
| Part A look 1, cuOpt-weak instances (n = 3) | Nothing: inconclusive, and it cannot become conclusive (5 weak instances in the pool). |
| Part A look 1, guard against cuOpt alone (+0.224, n = 23) | Misleading as a mean. *(descriptive)* By family: PGLib-UC +0.55 (n = 5), ML4CO item placement +0.47 (n = 5), MIPLIB **+0.00** (n = 13 of the registered 23: 4 better and 4 worse on both seeds). Over all 17 MIPLIB look instances, with the 4 not P-testable ones: −0.06, 7 worse on both seeds. |
| Part A look 1, SCIP side (d 0.741, n = 11) | Out of scope (D-043). |

**The lead** *(descriptive, development)*: on the 5 UC and 5 item-placement instances of look 1, A9 had the lower
primal integral in 20 of 20 run pairs (300 s, 2 seeds): UC 0.072 against cuOpt alone 0.188, item placement 0.021
against 0.124. On UC the EA produced the first solution itself in 3 of 5 instances (12–20 s) through `lp_decode`,
with SCIP alone finding nothing in 300 s. Three limits:
- cuOpt's own stream inside A9 was worse than cuOpt alone on UC (0.43–0.65 against 0.15–0.23). The system won; cuOpt
  was not helped. That is "I-TREA II is better", which D-043 rules out as the headline.
- cuOpt alone reaches a gap of 0–0.4 % on these UC instances within 300 s. They are not hard for cuOpt.
- An `lp_decode` step alone (fix cuOpt's integers, re-solve the LP) might give the same gain without an EA. Untested.

It is still the only place where the EA demonstrably holds better points than cuOpt for part of the run, which is
exactly what the two-way arm (A10) needs. Whether it survives on harder instances of that kind is the cheapest open
question.

**Checks of the coordinator's summary.** All figures match the notes. Two additions: the +0.224 guard is carried by 10
non-MIPLIB instances (above); and the B1 note's correction of 11-24 matters for the aim (all four A9 wins are SCIP / EA
wins, cuOpt found nothing inside A9 on three instances, not two).

## 2. What cost the most time for the least information

1. **Half of the run budget went to a control that no longer counts.** *(descriptive)* 68 of 135 run-budget hours (749
   of 2,074 runs; budget sums, not box hours) are SCIP alone: screening stages 1–2, `itx-a0`, look 1's A0. They were
   planned under the earlier aim (D-013); under D-043 they carry no evidence.
2. **A confirmatory test was run although its cuOpt side was known to be unreadable.** D-038 declared the joint pass
   unreachable before look 1 (5 cuOpt-weak instances, 3 testable). Look 1 then took 162 runs in pools from 11-18 to
   11-24 and was read on 11-25; one voided run cost 5 of those days.
3. **One seed at 600 s against a noise band nobody had measured.** *(descriptive)* cuOpt alone's seed-to-seed range, in
   bounded-d units: median 0.11, 90th percentile 0.27 (27 instances, 2 seeds, 300 s); at 120 s over 4 seeds, median
   0.15, 90th percentile 0.65 (17 instances). A single-seed difference below about 0.3 says nothing. D-041's A10o
   against cuOpt alone on dws008-01 (39.7k against 53.6k, same settings) is the same effect.
4. **Outcomes were read before mechanisms.** Stage 1 spent 5 h of 600 s runs to learn what three 10-minute runs
   (D-040) and a trace replay then explained: cuOpt was starved. D-041 is repeating it: 54 runs planned, while the
   offer events of the first 14 EA runs already say the EA rarely holds a point cuOpt lacks.
5. **The instance source is nearly used up.** By GAMS's published cuOpt 26.10 results, only 6 of 233 MIPfeas instances
   have a primal integral ≥ 0.5, 20 ≥ 0.2, 33 ≥ 0.1; stage 1 used 15 of the 33. For cuOpt the benchmark set is mostly
   easy.

## 3. Screening design: mechanism first, outcome second, every kill within 6 runs

**Rules for every stage**
- Control = cuOpt alone on F (**A6F**); from stage 4 also cuOpt alone on the whole machine (**A6m**).
- Treatment = **A10** (the EA offers to cuOpt, cuOpt keeps all of F), with **A10o** (inert) only at stage 4.
  A9 is not screened again: it starves cuOpt (D-040).
- Budgets 120 s and 300 s; no 600 s run before stage 5.
- A difference counts only when it lies outside the instance's noise band = the range of cuOpt alone over 3 seeds.
- Binary counters (solution found or not, offer received, offer written, echo) are read from one run; outcome
  metrics need replicates.
- Seeded samples (`numpy` generator, seed written in the stage's addendum), one instance per MIPLIB group.
- Every screened instance joins the exposed list. All of this is development and descriptive.

| stage | question | runs × budget | box h | kill rule |
|---|---|---|---|---|
| 0 | What do existing traces already say? | none (CPU, cores 10–14) | 0 | none; outputs lists |
| 1 | Where does cuOpt alone struggle, and how noisy is it there? | 24 × 120 s, then 16 × 300 s | 1.8 + 2.0 | instance out if cuOpt is within 1 % of the reference in 120 s; pool out if < 4 survive |
| 2 | Can cuOpt use a good solution at all (oracle)? | 6 × 300 s | 0.75 | line out if the oracle helps on < 2 of 6 |
| 3 | Does the EA hold a point cuOpt lacks (supply)? | 6 × 300 s | 0.75 | class out if a useful offer is written on < 2 of 6, or cuOpt is starved on ≥ 2 |
| 4 | Is the outcome better than cuOpt alone, outside noise? | 12 × 300 s, then 36 × 300 s | 1.5 + 4.5 | stop after the first seed if A10 is worse than A6F on ≥ 3 of 4; pass needs ≥ 3 of 4 |
| 5 | Confirmatory, new pre-registration | ~144 × 300 s | ~18 | registered rule |

A dead idea costs **about 5.3 box hours (stages 1–3), under one day**; a go / no-go on the outcome about 11 box hours,
two days at 10 usable hours per day. Box hours = runs × (budget + 2.5 min): D-041's pool has completed 21 runs of
600 s in 4.4 h (07:41–12:07), 12.4 min per run.

**One criterion for supply, used in stage 3 and in § 6:** a *useful offer* is an EA offer that is better than cuOpt's
best at the moment it arrives (by `post_min_gain`) and is written by the SET callback. `offer_recv` alone does not
count: on dws008-01 it fired 15 times with nothing cuOpt lacked.

**What A10 can reach as built.** The SET callback is polled only when cuOpt improves its own population. Before
cuOpt's first solution it is never polled. So A10 can treat class **G** only (solution found, large gap). Classes
**N** (no solution) and **L** (late first solution), the ones D-043 names first, need a MIP start or the restart path
(D-041 slice 6, not built). Stage 2 measures whether a MIP start is worth it before anyone builds it.

**Stage 0 — existing data (no window, about half a day of work)**
- Noise bands from existing cuOpt-alone replicates: look 1 (seeds 1000, 1001) with the labelling run (seed 902) for 27
  instances; stage 1 (seed 2000) with D-041 (2001, 2002) for up to 9.
- Supply replay in the style of `tools/d041_slice0.py` on look 1's A9 traces: per instance, the share of the run in
  which the EA's own best is strictly better than cuOpt's own. Expected high on UC and item placement.
- Candidate list by rule from the hard and open MIPLIB instances (§ 4).

**Stage 1 — hardness labels, cuOpt alone only**
- 1a: 18 hard / open MIPLIB instances (seeded, one per group, fits by `plan_bytes`) + the 6 largest unused UC
  instances; A6F, 1 seed, 120 s. 24 runs, about 1.8 h.
- Keep an instance when cuOpt alone, at 120 s, has no solution (class **N**), a first solution later than 30 s
  (class **L**), or a gap ≥ 10 % to the best known value (class **G**).
- 1b: up to 8 survivors × 2 more seeds × 300 s (16 runs, 2 h). The three A6F seeds give the noise band. A6m (the
  whole machine) enters at stage 4.

**Stage 2 — oracle: an upper bound on any feeder**
- 6 instances (2 per class where available), 1 seed, 300 s: cuOpt alone, given a good solution as a MIP start
  (`cuopt_verify_mipstart.py`; classes N and L) or through the SET callback (`tools/probe_cuopt_setsol.py`; class G).
- The solution is the final incumbent of a stage-1b run (classes L and G). Class N needs a published solution file
  (download, § 4) or stays untested.
- If cuOpt does not use or does not improve on a handed solution, no EA can help it. Measured once, this is a result
  about cuOpt's solution intake in its own right.
- It also decides whether D-041's restart path (slice 6, 2 days of building) is worth building. The SET callback is
  polled only when cuOpt improves its own population, so without a restart nothing reaches class N, which is the
  class D-043 names first.

**Stage 3 — supply**
- A10 on the class-G survivors (up to 6), 1 seed, 300 s. Read only events: a useful offer written (criterion above),
  echoed ≥ 1, and D-041's M1 (presolve ≤ 1.5 × A6F + 2 s).
- A parallel entry for the lead: 3 unused UC instances that passed stage 1, same 6-run shape ({A10, A6F}).

**Stage 4 — outcome**
- Up to 4 surviving instances. First seed: {A10, A10o, A6F} × 4 = 12 runs (1 h). Stop if A10 is worse than A6F on ≥ 3.
- Otherwise 2 more seeds (24 runs, 3 h) and A6m × 3 seeds (12 runs, 1.5 h).
- For the UC lead, an extra arm is required before stage 5: **cuOpt alone + `lp_decode` on its incumbents, no EA**
  (not built; about 1 day of code, 12 runs, 1.5 box h). If it matches A10, the gain is an LP polish, not the EA.
- Pass: on ≥ 3 of 4 instances the A10 median is better than both A6F and A10o and outside the A6F band; and A10 is
  not worse than A6m on ≥ 2 of 4 (reported, not a gate, if Berk prefers).
- Metrics by class: N = solution found within T (count); L = time to first solution; G = primal integral P(300) and
  final gap.

**Stage 5 — confirmatory** only on a pass: new instances of the surviving class by a written rule, new
pre-registration, 4 seeds, A6F and A6m in the same windows.

## 4. Starting from the hardest

**Why:** § 2 item 5. On the benchmark set cuOpt leaves little room.

**On disk already (no download):**
- MIPLIB 2017 collection, 744 instance files and the metadata of all 1,065, in another project's work directory
  (`~/scip-lab-work/data/miplib-collection`, `…-meta`). Among them **192 open and 88 hard** instances outside the
  benchmark set and not infeasible; 168 + 71 have ≤ 1.5 M nonzeros. Using them needs Berk's word because they belong
  to another project's session (a read-only link suffices).
- MIPLIB "hard" and "open" describe proving optimality, not finding solutions. All 192 open ones have a known
  solution. So the status is only a candidate filter; stage 1a's 120 s cuOpt run is the hardness test.
- PGLib-UC: 56 cases, 24 never run *(descriptive)*; larger cases can be built with the repository's own formulation
  (longer horizons), which gives a hardness dial without downloads.
- ML4CO: 20,000 item-placement and 20,000 load-balancing instances.
- GAMS's cuOpt 26.10 logs for the 233 benchmark instances: free labels, already used.

**Would need Berk's OK to fetch:**
- The 29 hard / open instances not on disk, among them the 6 with no known solution (datt256, nucorsav,
  neos-3603137-hoteo, neos-3355323-arnon, supportcase30, fhnw-binpack4-58).
- Best-known solution files from miplib.zib.de for the stage-2 oracle on class N.

**"Hard enough", cheaply:** one cuOpt-alone run of 120 s on F. No solution, first solution after 30 s, or gap ≥ 10 %.
Two more seeds only for instances that pass.

## 5. Fit with the registered program

| item | proposal | who decides |
|---|---|---|
| Part A look 2 (5 instances, 20 GPU runs + 10 SCIP runs, about 2 box h) | **Deprioritise.** None of the 5 is cuOpt-weak, so it cannot change the cuOpt side. Finish it last, in a spare slot, only to close the registration; or close it by a dated deviation. It is not evidence for the aim. | Berk |
| Part B guard-only stage (about 9 box h, A9) | **Propose to release it.** It runs a configuration known to starve cuOpt; it exists on Berk's word of 2026-10-13, so only his word releases it. | Berk |
| D-041 development test (running) | Stop rule in § 6. | coordinator, Berk informed |
| v1 report (due 2026-11-30) | Report part A and part B as registered; lead with the comparison against cuOpt alone (D-043). | — |
| Stages 0–4 above | Development, descriptive, a decision addendum with seed and rules before each stage. No pre-registration. | — |
| Stage 5 | New pre-registration, new instances, before any run. | Berk |

## 6. Stop / continue rule for the running D-041 pool (proposed amendment; the peek is disclosed)

D-041's rules were fixed before the run. This amendment is written after a descriptive look at the pool at 12:16 on
2026-11-25 (21 runs completed, 1 running; events from `cuopt.events.jsonl`, best objectives by the coordinator). It
reads mechanism events only. Complete: neos-4722843-widden and neos-1354092 (6 of 6 each). Open: momentum1 seed 2001
(running), dws008-01 seed 2001 (3), supportcase19 seed 2002 (3), and bab2, neos-3216931-puriri, ns1644855, triptim1
(6 each): 32 runs, about 6.5 box h.

1. **Let the running momentum1 block finish. Drop supportcase19 seed 2002** (cuOpt alone solves it in 3 s in every
   arm; no offer).
2. **Run A10 only, one seed, on the six cells that can still add to M2:** bab2, neos-3216931-puriri, ns1644855,
   triptim1, dws008-01 seed 2001, and momentum1 seed 2001 if its A10 has not run. About 6 runs, 1.3 box h. If the pool
   cannot run A10 alone without new code, run whole seed-2001 blocks instead (about 15 runs, 3 box h).
3. **Then read M2 with the useful-offer criterion of § 3** (useful offer written on ≥ 3 of 9 instances; today 1,
   momentum1; dws008-01 has offers but none useful).
   - Fewer than 3: **stop the pool.** The SET-callback line is closed for this instance class on mechanism grounds;
     the hint is not read. About 24 of the 32 open runs are saved (5 box h); with whole blocks about 14.
   - 3 or more: run A6F and A10o, both seeds, only for the instances with a useful offer; read the hint against the
     noise band of § 3.
4. M1 (cuOpt not starved) is reported from the completed runs either way; it is the part of D-041 that already looks
   good (dws008-01 presolve 7.5 s in A10 against 125.7 s inside A9).
5. Whatever M2 reads: a late, small supply (momentum1 at 456 s and 587 s of 600 s) will not move a 300 s primal
   integral. The line needs an EA that leads cuOpt early, which so far appears only on UC and item placement (§ 1).

## 7. Cheapest path to something publishable that is a development

One short paper, "when can a GPU evolutionary partner help cuOpt", built from pieces that are mostly measured:
1. **The cost of sharing** (done: D-040, stage 1): on one machine, splitting cores and the GPU costs cuOpt more than
   the partners return on cuOpt-hard instances.
2. **cuOpt's run-to-run noise** (stage 0 and 1b, about 2 box h): how many replicates a fair comparison needs.
3. **The oracle** (stage 2, 0.5 box h): what cuOpt gains from a handed solution, by callback and by MIP start. Cheap,
   and informative whichever way it reads.
4. **The positive part, if it holds:** the two-way arm on mixed-binary instances with a large continuous part (UC,
   item placement), scaled until cuOpt alone struggles, with the ablation "cuOpt + `lp_decode`, no EA" (unbuilt).
   Stages 3–4 on UC are about 7 box h to a go / no-go; a confirmatory test on fresh instances about 18 box h.

Items 1–3 stand without item 4. If item 4 fails, the paper is an honest account of where the coupling cannot help and
why; if it passes, it is the claim of D-043 on one named class.

## 8. Decisions (decided by Fable 5.2 under Berk's delegation 2026-11-25)

1. **Look 2 runs, last in line, with a cut-off.** It takes the first slot that screening does not need, never ahead
   of a screening stage. If it has not run by 2026-11-29 18:00, it is closed by a dated deviation and look 1 stands as
   the interim reading. *Reason:* about 2 box h closes a registered test cleanly; it cannot change the cuOpt side
   (none of its 5 instances is cuOpt-weak), so it must not cost screening time.
2. **The part-B guard-only stage on A9 is released (not run).** Recorded as a dated deviation from D-024 (d) and
   D-036. *Reason:* about 9 box h, a full day, on a configuration that starves cuOpt (D-040) and is not going
   forward; look 1 already gives a guard reading against cuOpt alone on 23 instances. Not a critical permission; it
   reverses Berk's word of 2026-10-13, so it is listed first in the evening report.
3. **Instances come from disk only.** The hard / open MIPLIB files in `~/scip-lab-work/data/miplib-collection/inst`
   are used through a read-only link `data/miplib-collection` (not in git; no user path in job files). No downloads.
   Class N of the oracle stays untested until Berk allows solution files.
4. **D-041:** § 6 stands as the rule.
5. **Order after today:** stage 2 (oracle) and stage 3 (supply) on 11-26, stage 4 first seed the same day if stage 3
   passes; look 2 after that.

### § 8 addendum, 2026-11-25 ~17:15 — after stage 1 (decided by Fable 5.2 under Berk's delegation)

Stage 1 as reported by the coordinator (`logs/d042-s1a-reading.txt`; development, descriptive): 10 of 18 read
instances are hard for cuOpt alone (1 class N, 9 class G, no class L). In 1b cuOpt **stalls**: on pb-grow22,
fastxgemm-n3r23s5t6, cdma and nag the gap does not move between 120 s and 300 s on either seed (1.00, 0.996,
0.52–0.60, 0.26), on neos-4335793-snake barely (0.56–0.61); xmas10-2 has no solution on 3 of 3 seeds. No solution on
disk is better than cuOpt's, so stage 2 (oracle) cannot run without a download.

6. **Stage 3 runs now, ahead of stage 2.** Rest of today's window: **A10** (not A10o: one run then shows supply and
   intake together), `configs/frozen-v2.yaml`, harness `itx1`, cuOpt 26.10, split `dev`, set `d042-s3`, **seed 3002,
   300 s**, one run each, in this order: fastxgemm-n3r23s5t6, pb-grow22, neos-4335793-snake, cdma, nag, xmas10-2.
   6 runs, about 0.75 box h. An instance the EA cannot load or fit is recorded and skipped. No A9-style arm.
7. **Reading rule (fixed before the runs).** Per class-G instance: (a) *useful offer* = an EA offer better than
   cuOpt's best at arrival and written by the SET callback (§ 3); (b) M1: presolve ≤ 1.5 × the 1b run's + 2 s;
   (c) final gap below both 1b seeds' gap at 300 s. xmas10-2 (class N) is read only as "the EA found a checked
   solution in 300 s, yes / no"; the callback cannot reach cuOpt there.
   - **Kill:** (a) on fewer than 2 of the 5 class-G instances → A10 as built is out for stalled instances; the EA
     does not lead cuOpt even where cuOpt stands still.
   - **Pass:** (a) on ≥ 2 → stage 4 on those instances. Because cuOpt alone's seed spread is small here, (c) on a
     single run already counts as a hint, not as a result.
8. **Tomorrow's first slot (2026-11-26).**
   - On a pass: stage 4 first step on the passing instances: A10 seed 3003, A10o seeds 3002 and 3003 (A6F exists
     from 1b), then one A6m run each. At most 4 instances, 16 runs, 2 box h.
   - On a kill: stage 1a on the next 18 draws of the same generator (the hit rate was 10 of 18, so the source is
     good), 1.4 box h, and A10 once on the four class-G instances not yet replicated (polygonpack5-15, sct1,
     tbfp-bigm, adult-regularized) only if at least one useful offer appeared today.
   - Either way: read the FERC and abava labels; amaze22012-07-04i is dropped (unreadable MPS).
9. **Ask Berk for the download: yes.** The best-known MIPLIB solution files for the six 1b instances (small public
   files from miplib.zib.de). *Reason:* they give the oracle, i.e. whether a stalled cuOpt can use a far better
   solution at all, which bounds every feeder and decides whether the restart path is worth 2 days of building; it
   is the only route to class N; and if stage 3 is killed it separates "the EA has nothing" from "cuOpt cannot take
   it". Not needed for today's runs.

### § 8 addendum 3, 2026-11-26 morning — supply with a working EA (decided by Fable 5.2 under Berk's delegation)

**What the two results of 11-25 evening leave open.** The kill of A10 as built and the closing of the restart line
stand. Together they say: cuOpt stalls within seconds on these instances and does not build on a handed solution, so
any gain can only be the partner's own better solution, returned by the system. Whether the partner has one was
**not** tested by stage 3: as a nice-10 guest at ¼ duty the EA ran 2, 4 and 7 generations in 300 s on fastxgemm,
cdma and nag (`ea.summary.json`, descriptive), and on cdma it still found a solution 14.8 % better than cuOpt's.

10. **Path 1, in its cheapest form: stage 3b = A9 on the stalled instances.** No new code, no EA-alone arm (A5 has no
    seed). In A9 the EA has its own X925 core and full duty and is seeded by cuOpt's stream; cuOpt's 3 small cores
    cost little here because it stalls in seconds. *Reason:* it is the direct question of D-043 in the only form the
    oracle leaves, "does cuOpt with I-TREA II return a better solution than cuOpt alone where cuOpt is stuck", and
    one block of 6 runs answers it. Comparison is against cuOpt alone only; SCIP is a component, never a control.
11. **Runs (all `configs/frozen-v2.yaml` for A9, harness `itx1`, cuOpt 26.10, split `dev`, 300 s, seed 3002, set
    `d042-s3b`; MIPLIB paths `data/miplib-collection/inst/<name>.mps.gz`).**
    - Block 1 (6 runs, 0.75 box h): A9 on fastxgemm-n3r23s5t6, pb-grow22, neos-4335793-snake, cdma, nag, xmas10-2.
      Control = the existing A6F runs of 1b (seeds 3002, 3003, 300 s).
    - Block 2, only on a pass (10 runs, 1.25 box h): A9 and A6F on polygonpack5-15, sct1, tbfp-bigm,
      adult-regularized, neos-3237086-abava.
    - Block 3, only on the instances that won (≤ 6; ≤ 12 runs, 1.5 box h): A9 seed 3003 and one A6m run (cuOpt on
      the whole machine).
    - At most 28 runs, 3.5 box h.
12. **Reading rule (fixed now; checked incumbents, D-037).** An instance is a **win** when A9's best objective at
    300 s is better than cuOpt alone's on every available seed by more than 1 % of cuOpt's value, or A9 has a
    solution where cuOpt alone has none. Reported beside it: who found it (EA, SCIP, cuOpt inside A9), the EA's
    generations, and cuOpt's own best inside A9.
    - **Kill after block 1:** wins on fewer than 2 of 6 → the search for a niche on stalled MIPLIB instances ends;
      no block 2; path 2 (write-up) only.
    - **Pass:** ≥ 2 of 6 → blocks 2 and 3. A win that A6m erases, or that does not repeat at seed 3003, is not a win.
    - A win found by SCIP's stream alone is reported as such: it is a system gain but not the EA's.
13. **A draft write-up today, whatever block 1 reads** (`vault/30-results/`, development, descriptive; publication
    needs Berk's yes). Contents: the hardness map (14 of 23 sampled hard / open instances are hard for cuOpt, and
    cuOpt stalls on them); the callback is asked only when cuOpt improves, so a two-way design cannot reach a
    stalled cuOpt; a stalled cuOpt keeps a handed solution (4 of 6, best 6 of 6) but lifts it on 1 of 6; cuOpt
    refuses two starts that pass a 1e-6 check; stage 3b's result. The cuOpt observations are also drafted in
    `vault/70-upstream/` and filed only with Berk's yes for that post.
14. Not today: FERC (cuOpt still improves there; the EA's fit at 2.2 M nonzeros is unknown), look 2 (after block 3
    or on a kill, in the freed slot), any download.

### § 8 addendum 4, 2026-11-27 late — the seed split on checked incumbents (decided by Fable 5.2 under Berk's delegation)

15. **Stage 3b reads KILL by the rule as written.** Addendum 3 § 12: "a win that … does not repeat at seed 3003 is
    not a win". On checked incumbents fastxgemm-n3r23s5t6 wins at both seeds, cdma at seed 3002 only. Repeating wins:
    **1 of 6** (< 2). No block 2, no A9 on further stalled MIPLIB instances. The one robust win leaves fastxgemm's
    gap at about 0.996, so it is not a niche.
16. **No third seed on cdma.** Its objective is of order 1e16 and 12 of 22 of cuOpt alone's incumbents fail the
    1e-6 check, so its "checked best" depends on which incumbents happen to pass. A third seed would measure that,
    not the partner. cdma is reported with both readings and marked numerically fragile.
17. **W1's headline does not change.** "cuOpt reports incumbents that fail an independent 1e-6 check" is **not** a
    finding yet: on a model with 1e16-scale data an absolute 1e-6 test may fail points that are feasible at cuOpt's
    own (relative) tolerances. Owed first, CPU only: per failed cdma and milo incumbent, the largest absolute and
    relative violation, the row or bound type, and a re-check at 1e-5 (D-037's sensitivity) and at cuOpt's default
    tolerances; the oracle's cdma rows re-read on checked values. Until then W1 carries it as an open observation.
18. **No relay and no other change to I-TREA II for stalled instances.** With its own core and full duty the EA ran
    31 generations in 300 s on fastxgemm and won on 1 of 6; a hand-over would give it cores, not a better search.
19. **One last screening block, where the EA has shown strength: FERC unit commitment** (cuOpt still improving at
    120 s; on the `ca` cases A9 led cuOpt alone in 20 of 20 run pairs). 2026-11-28, daytime: {A9 `configs/frozen-v2.yaml`,
    A6F} × ferc__2015-06-01_lw, ferc__2015-01-01_hw, ferc__2015-11-02_lw (`data/pglib_uc/mps/<name>.mps.gz`) ×
    seed 3002 × 300 s, harness `itx1`, cuOpt 26.10, split `dev`, set `d042-s3c`. 6 runs, 0.75 box h. An instance the
    EA cannot fit is recorded and dropped.
    - Reference per instance = the best checked objective over both arms. **Win:** bounded d of P(300) ≥ 0.3 for A9
      and A9's final objective not more than 0.1 % worse than cuOpt alone's.
    - **Kill:** wins on fewer than 2 of 3 → screening ends; W1 and the v1 report are the output.
    - **Pass:** seed 3003 and one A6m run on the winners (≤ 9 runs, 1.1 box h); only then is building the ablation
      "cuOpt + `lp_decode`, no EA" and an A10 with a working EA decided.
20. **Publishing order (Berk's yes needed for each):** W1 first, as a short development report, once item 17's
    diagnosis is in; the start-validation point (bounds tested tighter than the feasibility tolerance) as an
    upstream-facing note after a clipped-start re-run; part B stage 1 and look 1 stay in the v1 report.

## Today (2026-11-25, window about 15:50–19:30, one GPU pool) — stage 0 and stage 1

**Stage 0 (CPU only, cores 10–14, beside the pool; no `itrea build-runs` while a pool runs):** noise bands from
existing cuOpt-alone replicates and the supply replay on look 1's A9 traces (§ 3). Feeds the evening report.

**Stage 1a — hardness labels.** 24 runs, about 1.8 box h.
- Arm **A6F** (cuOpt alone, 5 threads on F), cuOpt 26.10, harness `itx1`, split `dev`, set `d042-s1a`, variant
  `d042`, stratum `d042`, **seed 3001, budget 120 s**, block `<name>__s3001__d042-s1a`, priority = list order.
  Written like `tools/d040_jobs.py` (`mj.job(path, "d042-s1a", "A6F", 3001, 120.0, name=…, split="dev", …)`).
- Sample: seeded (`numpy.random.default_rng(20261125)`), from hard / open instances on disk, outside the benchmark
  set, never run here, not infeasible, 20,000–1,500,000 nonzeros, ≤ 300,000 variables, ≤ 400,000 rows (198
  candidates); 12 open + 6 hard, one per group, plus the 2 hard instances tagged `feasibility`; plus 4 FERC unit
  commitment cases.
- MIPLIB paths: `data/miplib-collection/inst/<name>.mps.gz`. Reference = best known objective of the collection table.

| # | instance | status | nonzeros | best known |
|---|---|---|---|---|
| 1 | polygonpack5-15 | open | 804,740 | −55,494,687.65 |
| 2 | fastxgemm-n3r23s5t6 | open | 786,402 | 174 |
| 3 | ns2124243 | open | 429,032 | 77,459.99 |
| 4 | nag | open | 26,499 | 930 |
| 5 | xmas10-2 | open | 35,561 | −497 |
| 6 | gmut-76-50 | open | 470,045 | −14,171,893.78 |
| 7 | sct1 | open | 105,571 | −187.53 |
| 8 | milo-v12-6-r1-75-1 | open | 32,174 | 1,153,756.40 |
| 9 | cdma | open | 168,227 | −2.48e16 |
| 10 | ger50-17-trans-pop-3t | open | 172,035 | 4,038.44 |
| 11 | pb-grow22 | open | 154,694 | −449,536 |
| 12 | gasprod1-1 | open | 201,348 | 291.18 |
| 13 | bppc6-02 | hard | 188,143 | 116 |
| 14 | tbfp-bigm | hard | 74,338 | 24.16 |
| 15 | neos-3209462-rhin | hard | 447,473 | 12 |
| 16 | gmut-75-50 | hard | 571,475 | −14,180,699.05 |
| 17 | neos-4335793-snake | hard | 129,119 | 27 |
| 18 | adult-regularized | hard | 417,567 | 7,022.95 |
| 19 | amaze22012-07-04i | hard, feasibility | 83,384 | 0 |
| 20 | neos-3237086-abava | hard, feasibility | 233,552 | 0 |
| 21 | ferc__2015-09-01_hw | UC | 2,180,886 | none |
| 22 | ferc__2015-06-01_lw | UC | ≈ 2.2 M | none |
| 23 | ferc__2015-01-01_hw | UC | ≈ 2.2 M | none |
| 24 | ferc__2015-11-02_lw | UC | ≈ 2.2 M | none |

- FERC paths: `data/pglib_uc/mps/<name>.mps.gz`. They exceed the 1.5 M line on purpose: UC is the only lead, FERC is
  the only UC family never run here, and this stage runs cuOpt alone under its 24 GB caps (the `ca` cases, 1.2 M
  nonzeros, ran inside them). A memory failure is recorded as "does not fit" and the instance is dropped.
- FERC has no reference: its classes are read from the first-solution time and from the improvement between the
  first and the last incumbent (≥ 10 % counts as class G).

**Reading rule 1a (fixed now; from `cuopt.summary.json` / `cuopt.events.jsonl`, checked incumbents):** class **N** =
no solution in 120 s; **L** = first solution later than 30 s; **G** = gap to the best known value ≥ 10 % at 120 s
(gap = |z − z*| / max(|z|, |z*|, 1e-9)). Everything else is "easy for cuOpt" and leaves. A failed run leaves.

**Stage 1b — replicates on the survivors.** Up to 6 instances × seeds 3002, 3003 × **300 s**, A6F, set `d042-s1b`,
otherwise as 1a: up to 12 runs, 1.5 box h. If more than 6 survive: all N first, then L by latest first solution, then
G by largest gap; at most one per MIPLIB group; at least one FERC case if one survived. If fewer than 4 survive, 1b
still runs on them and the next sample (same generator, next draws) is tomorrow's first job.
- Noise band per instance: range of P(120) over the three seeds and of P(300) over two (the third comes with stage
  4's A6F).
- Total today: up to 36 runs, about 3.3 box h of the 3.7 available.

**To check before writing the job file (not verified by me):** that `itx1`'s `ref_stop` needs no entry for instances
outside the repository's solution file; that the pool accepts a `dev` instance without a row in `datasets/reference.csv`;
that the FERC cases load in cuOpt 26.10.

**Stage 2 (oracle) — 2026-11-26, first slot; not a pool job.** Up to 6 class-L / class-G survivors, cuOpt alone, 5
threads, 300 s, seed 3002:
- Solution source without downloads: the final incumbent of the instance's own stage-1b run (`cuopt.sol.json.gz`,
  converted with `tools/d041_probe_sol.py`).
- Class G: `tools/probe_cuopt_setsol.py --mode inject --inject-after 10 --threads 5 --rmm-gb 24 --time 300 --seed 3002`
  against `--mode noop`; class L: `tools/cuopt_verify_mipstart.py` with the same solution.
- Helps = the handed solution is echoed (or the run starts from it) and the final objective is better than the noop
  run's by more than the 1b band. Fewer than 2 of 6: the "feed cuOpt" line stops.
- Class N has no solution to hand over without a download; it waits.

## Evening report (2026-11-25) — contents

1. Performance block (Good news / Bad news), numbers with n, cuOpt alone as the comparison in every line.
2. Decisions taken under the delegation (§ 8), the release of the guard-only stage first, each with its reason.
3. D-041: M1, the useful-offer count per instance, whether § 6 stopped the pool, runs saved.
4. Stage 0: cuOpt alone's noise bands (table) and the supply replay per family.
5. Stage 1a / 1b: per instance class (N / L / G / easy), first-solution time, gap at 120 s and 300 s, band;
   how many of 24 are hard for cuOpt; failures.
6. Where the lead stands: UC and item placement, with its three limits (§ 1), and whether FERC is harder for cuOpt.
7. Tomorrow: stage 2 and 3 instance lists, box hours, kill rules.
8. Open for Berk only: downloads (29 instances, solution files); anything he wants to overturn in § 8.
All of it labelled development, descriptive.

## Not verified
- That SCREEN runs are SCIP alone is inferred (no GPU arm, the pool's screening rule), not read from the code.
- The fit of the hard / open instances (`plan_bytes`) is not computed; the 1.5 M nonzero line is a proxy.
- Whether `probe_cuopt_setsol.py` and the MIP-start tool run unchanged on arbitrary instances with cuOpt 26.10.
- The run-overhead factor 1.2 is an assumption; look 1's pools were not timed for this review.
- The UC "first solution by the EA" reading rests on `ea_t_first` < `cuopt_t_first` in `runs.parquet`, not on traces.
- The ferc nonzero count was measured on one file (ferc__2015-09-01_hw); the other three are assumed alike.
- D-041 events cover the 21 runs complete at 12:16 on 2026-11-25. "Better than cuOpt's best at arrival" compares each
  `offer_recv` objective with the last `incumbent` event before it; `post_min_gain` was not applied.

## Result (added 2026-12-07)
**KILL at stages 3 / 3b / 3c; screening ended (D-051 closes the line).** Numbers and dates: [[Development log]] § "D-042 stages 0, 1 and 3 …", "D-042 stage 3b block 1 …", "D-042 stage 3c …". Search line closed by [[D-051 Search line stops — checkpoint 2026-12-07]].
