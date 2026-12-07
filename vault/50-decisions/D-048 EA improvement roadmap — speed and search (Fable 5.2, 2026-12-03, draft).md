# D-048 EA improvement roadmap — speed and search (Fable 5.2, 2026-12-03, draft)

**Status:** draft by Claude Code (Anthropic Claude Fable 5.2) as advisor, read-only (no runs, no GPU, no code or config
edits; this file is the only thing written, untracked). Development (D-010), aim D-043. Every number below is read from
existing traces or from the code; every "expected" is a prediction to be tested. Not run; the coordinator writes the
tools, the decision record of each measured step and the commits.

Berk, 2026-12-03 (verbatim): "have fable 5.2 advise and create the roadmap to fix the shortcomings of our EA and
improve it. let's say speed it up using gpus if possible or with a hybrid approach."

**Answer in five lines.**
1. The GPU is not the bottleneck in the way the brief assumed: launches, host syncs and Python cost under 1–10 % of a
   run. A repair call lasts **(steps of its slowest lane) × (latency of one step)**, almost whatever the lane count.
2. Three things set that product: the armed cutoff row is scanned in full at every step (bts4-cta: 60–100× slower
   than unarmed); every lane runs about `stall_steps` = 1,000 steps after its last gain; and a second call per
   generation (immigrants) costs as much as the children's call.
3. What produced the wins is the **LP decode**, and it is throttled: on hgms30 and fastxgemm its gate opened at 66 s of
   180 s; hgms30's whole gain is one LP solved at 80 s.
4. So the first items are cheap and mostly configuration: open the LP-decode gate, cap the cutoff-row scan, stop
   paying for immigrants twice, let the repair clock go shallow when nothing gains, widen the LP decode.
5. Kernel redesign and CPU–GPU hybrids come after a 15-minute profile, which decides between them on numbers.

## 0. Profile 0 — what the existing traces already say (no GPU)

Sources: `traces/raw/d045-a` (seed 3002) and `traces/raw/d047-2b` (all 7 runs): `ea.events.jsonl` (`gen.seconds`,
`rclock.calls`, `lp`, `lp_decode`), `ea.summary.json`. A5 + `frozen-v2-f1` + warm start, 180 s, P = 256, 256 children
per generation, 128 threads per block, EA host on cores 1–3 (A725). "Lane-steps/s" = sum of the lanes' steps of a
site's calls / the calls' seconds. Scripts: `/tmp/d048_read.py`, `/tmp/d048_agg.py`, `/tmp/d048_lpd.py` (outside the
repository; to copy into `tools/d048/` if kept).

**Table 1 — where the 180 s go, and how fast the kernel steps.**

| instance (seed 3002) | generations | repair of children, s | immigrants, s | evaluate + all other phases, s | lane-steps/s: initial call, cutoff not armed | lane-steps/s: children, cutoff armed | median lane steps (children) | lanes ending FJ-feasible |
|---|---|---|---|---|---|---|---|---|
| bts4-cta | 10 | 169 | 6 | 1.4 | 1,284,000 | **12,800** | 889 (cut by the 10 s cap) | 0 |
| hgms30 | 27 | 126 | 42 | 9.0 | 53,600 | 67,400 | 1,005 | 0 |
| minutedispatchstrategy | 202 | 102 | 54 | 21 | 1,744,000 | 702,000 | 1,008 | 1 |
| stockholm (s3003) | 279 | 90 | 72 | 18 | 117,000 | 179,000 | 128 (clock at level 128) | 163 |
| fastxgemm-n3r23s5t6 | 41 | 145 | 20 | 14 | 13,400 | 29,300 | 128 (clock at level 128) | 204 |
| nag | 20 | 91 | 89 | 0.4 | 65,300 | 72,100 | 1,069 | 0 |
| cdma | 11 | 105 | 75 | 0.4 | 103,000 | 32,600 | 1,010 | 0 |
| neos-4335793-snake | 499 | 80 | 67 | 31 | 2,278,000 | 1,937,000 | 1,072 | 0 |
| pb-grow22 | 184 | 68 | 106 | 4.6 | 1,086,000 | 904,000 | 1,126 | 127 (initial call only) |

**Corrections to the brief and the Development log (read from the same files):**
- **Generations.** `ea.summary.json` gives bts4-cta 10 / 14, hgms30 27 / 28, minutedispatchstrategy 202 / 205,
  stockholm 279. The log's "2–3, 4, 22, 29" is the number of `gen` records (`log_every: 10`). The conclusion stands
  (few generations on bts4-cta and hgms30), the factor does not.
- **hgms30's gain is not search.** One own incumbent, at 80.1 s, origin bit 8192 = `ORIGIN_LP_DECODE`
  (−15,549 → −44,216): the LP over the continuous part of one of cuOpt's rows. `lpd_solved` = 2 in the run.
- **"Shallow repair lost fastxgemm's gains" predates F1.** In the F1 runs the repair clock itself played horizon 128
  on fastxgemm (90 % of child lanes cut at 128 steps) while the gains were made.
- **Launches and syncs are not a cost.** 3,450–6,700 launches per 180 s run = one launch per 30–50 ms with one
  scalar read each. All lanes of a call already run in one launch with a device-side step loop. CUDA graphs, "one
  launch for all individuals" and "fewer syncs" are therefore not work items.

## 1. Shortcomings, ranked by evidence

### Speed

**S1 — The armed cutoff row is scanned in full at every step that picks it.** `repair.row_scan_cap` = 0 in every
config; the cutoff row's support is the whole objective (`ls_fj_gpu.py` step 3: every variable of the row is scored,
each by a walk of its column). bts4-cta: 1.28 M lane-steps/s unarmed → 12.8 k armed (100×; s3003 55×); cdma 103 k →
33 k (3×); minutedispatchstrategy 2.5×. A child that is feasible on the real rows has one violated row, the cutoff,
so every one of its ≈ 1,000 steps is a full scan. The knob that bounds it exists and is tested on both
implementations (`row_scan_cap`; journal 2026-10-05, build entry: 10–50× on a synthetic cover); it was never run on a real
instance. Confound to remove in the profile: the initial call starts from random points, the children from repaired
ones.

**S2 — Every lane runs about 1,000 steps after its last gain.** Median lane steps 1,005–1,126 with `stall_steps`
1,000 and 93–100 % of lanes ending "stall", wherever the clock stays at "none": the search stops improving within
5–130 steps and the rest is paid for nothing. The repair clock cannot fix it by itself: `_choose` makes a level
eligible only with gains (`G > 0`, `events ≥ min_events`), so with zero gains it stays at "none" for the whole run
(nag, cdma, snake, pb-grow22, hgms30, bts4-cta, minutedispatchstrategy). Where gains exist it goes to 128 and the
generation count rises (fastxgemm, stockholm). Second suspect, to measure: the stall rule compares the **weighted**
violation F with its best value, and every local minimum raises the weights, so F rises by construction and a
lane's real progress (fewer violated rows) may never beat the old best.

**S3 — A call costs the same with 50 lanes as with 256, and immigrants are a second call.** nag: 20 immigrant
calls of ≈ 50 lanes took 83.9 s, 20 children calls of 256 lanes 82.8 s. hgms30: 21 lanes per immigrant call, 3.2 s
per call against 4.4 s. So the GPU is far from saturated at 256 lanes; time is the
latency of a sequential chain, and the immigrants' call roughly doubles the repair time of a generation
(immigrants = 25–60 % of the run on nag, cdma, pb-grow22, snake, stockholm, minutedispatchstrategy, hgms30).
Immigrant lanes also run 3–8× more steps than children (median 3,000–8,700 against 1,000). And where the cutoff
turns every immigrant into an over-quota Rank 0 candidate the work is thrown away: pb-grow22 42,549 repaired, 0
admitted (106 s); cdma 1,824 repaired, 0 admitted (75 s).

**S4 — The tail.** A call ends when its slowest lane ends. Slowest / median lane steps = 1.8–5.1; 13–39 % of a
children call's time passes after 90 % of its lanes have finished (cdma 69 %).

**S5 — Slow steps without the cutoff on four instances; cause not in the traces.** fastxgemm 13 k, hgms30 54 k,
nag 65 k, stockholm 117 k lane-steps/s unarmed, against 1–2 M on bts4-cta, snake, pb-grow22, minutedispatchstrategy.
That is 50–1,000 steps per second **per lane**. Candidates, in the kernel's order: long rows × long columns in step
3 (`eval_var` walks the column twice with up to 16 candidates); a large violated set walked at every local minimum
(step 5); long columns applied in tiles with three barriers each (step 4). hgms30 has 281,917 rows for 23,797
variables. The profile's counters decide.

**S6 — Chunking can serialise the lanes.** `transient_budgets` gives the local search min(1 GiB, 12 GB / 8) and a
lane needs 24·m + 80 bytes: on hgms30 that is 6.8 MB, so 158 lanes per chunk and the 256 children run as **two
serial chunks**, each with its own tail and ramp (computed from the code and `problem.m`; the `chunk` counter in the
profile confirms it). The pool held 1.7 GB of its 12 GB. By S3 a second chunk costs about as much as the first.

**S7 — Generation 0 repairs 256 random seeds although 256 warm rows are loaded.** fastxgemm 34 s, nag 12.7 s,
cdma 11.9 s, hgms30 7.7 s of 180 s, without cap (the clock caps only after the first own feasible member).

**Not shortcomings (measured):** launches and syncs (above); crossover, mutation, selection, survival, evaluation
together ≤ 10 % except on snake and minutedispatchstrategy (12–17 %), which matter only after repair is several
times faster; data movement (`evaluate` 0.1–12 s per run).

### Search

**Q1 — The LP decode makes the wins and is throttled.**

| run | gate opened | worker ready | LPs solved | not solved (budget N = 4 per batch) | answered from the cache | incumbents by LP decode |
|---|---|---|---|---|---|---|
| hgms30 s3002 | 65.7 s (`lp_no_solution`: the root LP ran 61.5 s to its limit) | 69.6 s | 2 | 0 | 104 | 1 = the whole gain |
| fastxgemm s3002 | 66.0 s (same cause) | 76.3 s | 67 (30.8 s) | 97 | 86 | 8 = 65 % of the gain (D-045) |
| minutedispatchstrategy s3003 | 14.3 s | 15.1 s | 755 (17.5 s; median 0.01 s) | 1,404 | 25 | 8 |
| stockholm s3003 | 8.4 s | 10.7 s | 231 (117 s of ≈ 170: worker busy) | 120 | 945 | 3 (all from infeasible Rank 0 rows) |

Three separate limits: the gate (`lp_decode_gate: lp_worker`, made for A9's shared core) costs 66–76 s on the two
winning instances; the batch budget N = 4 leaves LPs of 0.01 s unsolved (minutedispatchstrategy); one worker is
saturated on stockholm. On stockholm and minutedispatchstrategy it is also the only path by which a Rank 0 member
became an incumbent.

**Q2 — Rank 1 collapses to one integer assignment.** `r1_dmed` = 0.0 and `r1_dmax` = 0.0–0.007 on bts4-cta and
hgms30 from generation 0: `r1_dmed` is the median share of integer variables in which a member differs from the best one
(`elite.elite_spread`), so the 26 protected members are identical to the best in every integer variable on bts4-cta and
in all but at most 4 of 547 on hgms30; they differ in continuous values (cuOpt's successive incumbents). The duplicate hash is on the whole vector. Then agreement crossover has
nothing to combine and the LP decode's offers hit the cache (hgms30: 66 of 67 feasible offers). Same family as the
twins on snake (D-045: 26 twins at 2–5 variables by generation 50–80).

**Q3 — No feasible-and-better child on nag, snake, cdma, pb-grow22, bts4-cta** (D-045 § "Next step": 0 in
354,816 child lanes). One-variable FJ moves do not leave the neighbourhood. No item below is expected to fix this
alone; items R8 and R9 are the two candidates and both are probes.

**Q4 — Immigrants** add nothing where measured (0 better in ≈ 130,000 lanes, D-045) and cost S3.

**Q5 — Rank 0** keeps the (key, V) extremes with no limit on violation; over-quota candidates are dropped after
their repair was paid (D-045 § 3). The working exit from Rank 0 is the LP decode's completion (Q1).

**Q6 — `imp_tol` 1e-9** counts noise as incumbents and resets stagnation (D-045 F6; unchanged).

## 2. Roadmap

Two classes. **Class A** = same result, less time: must be bit-identical on the toy runs (rule 1). **Class B** =
the algorithm changes: its own development config (never `frozen-v2*.yaml`; new fields in `_LATE_DEFAULTS` with
today's behaviour as default), one variable, a mechanism check and an outcome rule written before the run.

**The fixed screen for class B ("S6").** A5 + the current baseline config + the existing warm files, 180 s, seed
3002, six instances: fastxgemm-n3r23s5t6, hgms30, stockholm (s3003), minutedispatchstrategy, bts4-cta, nag = 18 min
per arm. Read per run: generations, children repaired per second, feasible children, material better children,
LP-decode incumbents and their first time, best checked value (`tools/d042_fastcheck.py`). The baseline arm is run
**twice** in the first window (36 min): the same-seed spread was never measured (D-045 lists it as outstanding) and
fastxgemm's two seeds differ by about 30 %. Band per instance = max(1 %, the spread of the two baseline runs). An
adopted item becomes the next baseline. **Keep rule, the same for every item:** the item is judged on its own
mechanism measure (named in its row: a time, a count or a rate, not the final value), and it is kept if that measure
passes and no instance ends worse than the baseline by more than its band. A better checked value at one seed is
reported beside and decides nothing. One
seed is a screen, not a result: nothing here is a claim about the aim; that needs D-047's rule again afterwards.

### Step P — profile (first; ≤ 15 min GPU, the rest CPU)

Tool to write: `tools/d048_fjprof.py` (tests on CPU with `FJCpu` and the toy problems first).
- **Start set, built on CPU:** per instance, 1,024 rows = rows of the warm file (`datasets/d045_warm`,
  `datasets/d047_warm`) cycled, each with 4 seeded integer mutations (the children's neighbourhood); cutoff = the
  best warm key. Instances: bts4-cta, hgms30, fastxgemm-n3r23s5t6, nag.
- **Calls:** `FJGpu.run(X, horizon=1024, cap_s=10)`. The reading is **seconds per lane step from `last_profile`**
  (per-launch cumulative steps and seconds), never seconds per call: the cap cuts armed bts4-cta near 890 steps.
  Every call of the sweep runs in **one chunk** (`mem_budget_bytes` large enough for its k: hgms30 needs 6.8 MB per
  lane, 7 GB at k = 1,024; at the default budget k = 256 is 2 chunks and k = 1,024 is 7, which would make the lane
  sweep unreadable). Baseline (k = 256, armed, `row_scan_cap` 0, 128 threads, one chunk), then one variable at a
  time: k = 32, 128, 1,024; not armed; `row_scan_cap` 1,024 and 4,096; threads 32 and 256; the default 1 GiB budget
  (chunked, for R5) = 10 calls × 4 instances, each ≤ 10 s. Also read `chunk`, `launches`.
- **Memory:** `MemoryMax` does not charge GPU memory on GB10 (AGENTS.md), so the tool sets the CuPy pool limit
  itself (12 GB, the EA's) and the lease is claimed with `--mem 14`; the scope's cap covers the host side only.
- **Counters:** a second kernel build with `-DFJ_PROF` (a compile flag, so the production binary is unchanged)
  that adds per lane: steps that picked the cutoff row, row entries scored, column entries walked, local-minimum
  steps and the sum of the violated-set size over them, tiles applied, and the step of the last decrease of the
  unweighted violation and of the violated-row count. One baseline call per instance.
- **CPU part (no GPU, no window; capped 4 GB):** the same start sets through `FJCpu` on one X925 core and one A725
  core, 32 lanes, horizon 1,024: steps per second per lane. And the static table per instance: row-length and
  column-length quantiles, Σ over a row's variables of their column lengths (the predicted cost of scoring it).
- **Command:** `systemd-run --user --scope -p MemoryMax=12G -p MemorySwapMax=0 -p CPUQuota=600% python
  tools/d048_fjprof.py --instances bts4-cta,hgms30,fastxgemm-n3r23s5t6,nag --k 32,128,256,1024 --row-scan-cap
  0,1024,4096 --threads 32,128,256 --one-chunk --also-default-budget --pool-gb 12 --horizon 1024 --cap-s 10 --prof --out
  traces/bench/d048_fjprof.json`, inside a pool window under the lease (the two extra NVRTC builds are seconds, but
  they are compiles: inside the capped scope).
- **What it decides:**

| reading | decides |
|---|---|
| seconds per call flat from k = 32 to 1,024 | lanes are free → R3b, R10; if it scales with k instead, drop both |
| `row_scan_cap` gives ≥ 5× on armed bts4-cta at equal steps | R2 as written; and whether it also explains S5 (the cap applies to every long row, not only the cutoff) |
| threads 32 as fast as 128 once the long row is capped | 4× the lanes per SM: raises R10's value |
| counters: which of step 3 / 4 / 5 holds the time on hgms30, fastxgemm, nag | which kernel item of R11 is built, if any |
| last decrease of the unweighted violation ≪ steps run | R4's rule; whether the stall rule itself is changed (R11c) |
| `chunk` < k on hgms30 at the default budget, and one chunk is ≥ 1.5× faster per lane step | R5 |
| CPU steps/s per lane ÷ GPU steps/s per lane | R9 (CPU lanes): build only if one core gives ≥ 10× the GPU's per-lane rate on the slow-step instances |

### Items, in order

| # | what to change | why (evidence) | expected effect (prediction) | how to measure | size | risk | class |
|---|---|---|---|---|---|---|---|
| **R1** | LP decode starts at t0: new config = baseline + `repair.lp_decode_gate: none` (the value exists) | Q1: gate at 65.7 s / 66.0 s; hgms30's whole gain waits for it | measured from the end of generation 0 (hgms30 11.1 s, fastxgemm 34.9 s; R13 shortens that, not R1): first LP-decode incumbent within 20 s of it on hgms30 (was 69 s after) and within 25 s on fastxgemm (was 52 s after) | S6; mechanism measure = that delay, with `gate_open` at t ≤ 1 s; priming solve time and the root LP's wall time reported (they share cores 1–3) | 1 h, config only | the root LP and the decode worker contend on the three A725 cores (R2 of D-026 was that); if priming exceeds 20 s, R1b | B |
| R1b | only if R1 shows contention: `seeding.lp_time_limit: 10` (root LP gave no solution after 61 s on both) | Q1 | frees a core 50 s earlier | S6 | 1 h | LP-rounding immigrants lose their point on instances whose LP needs 10–60 s | B |
| **R2** | new config = baseline + `repair.row_scan_cap: 4096` | S1: 55–100× on bts4-cta; knob implemented and tested on CPU and GPU | bts4-cta ≥ 5× the generations (10 → ≥ 50); cdma ≥ 2×; others within ±20 % | step P first (equal-step timing), then S6; mechanism: lane-steps/s of armed children calls | 1 h after P, config only | a window may miss the one variable that helps; more local minima per lane | B |
| **R3a** | `_after_survival`: skip the shortfall fill while it cannot work — after 3 consecutive fills with 0 admitted, no fill for the next 10 generations, then one trial fill (`seeding.shortfall_backoff`, late default off). Repairing them with the cutoff disarmed is not proposed: it still pays the call, and D-045 "Next step" predicts it only refills with infeasible rows | S3: pb-grow22 106 s and cdma 75 s for 0 admitted | pb-grow22 and cdma: immigrant seconds −80 %, generations ×1.5–1.9 | unit test on a toy whose immigrants are all dropped; mechanism measure = seconds in the `immigrants` phase; S6 + pb-grow22 and cdma as two extra runs (6 min) | 0.5 day | the population stays below P on those instances (it does today as well: 26 and 143 of 256) | B |
| **R3b** | one repair call per generation: the shortfall immigrants of generation g are repaired in the children's call of generation g + 1 and admitted there (`seeding.immigrant_repair: with_children`, late default `own_call`), under the children's horizon | S3: the second call costs as much as the first; immigrant lanes run 3–8× the steps | −25 to −50 % time per generation on nag, hgms30, snake, minutedispatchstrategy, stockholm | toy test: with shortfall 0 the run is bit-identical to today's; S6; mechanism: one `ls_calls` per generation | 1 day | immigrants arrive one generation late; a longer tail in the merged call unless the horizon applies (it does) | B; gated on P (flat in k) |
| **R4** | repair clock without evidence of gains: after `min_gens` post-feasible generations with zero material gain at every level, jump once to the first ladder level below the median steps of the lanes that stopped by themselves (2^9 at today's ≈ 1,000), then one level down per further `min_gens` gain-free generations to the floor 2^7 (the level the clock chose where gains exist: fastxgemm, stockholm); "none" is probed as today (`repair_clock.no_gain: stay \| descend`, late default `stay`). One level at a time from "none" would not work: levels 2^16–2^10 cut nothing when lanes stop near 1,000 steps, and bts4-cta, cdma, nag and hgms30 run only 10–27 generations | S2: 93–100 % stall at ≈ 1,000 steps; `_choose` needs gains | lane steps per generation ÷2 from generation 6 and ÷8 from generation 16; generations ×2–4 on nag, hgms30, cdma within 180 s (more once R3 removes the second call) | unit tests on `RepairClock` with synthetic call records (CPU); S6; mechanism measure = median lane steps and generations | 1 day | on instances whose only gains come late in a lane, shallow lanes lose them: the probe at "none" is the guard, and P's "last decrease" counter says how often that is | B |
| **R5** | local-search memory budget: `transient_budgets` → up to half the pool for the local search when the phases do not overlap (they do not), so 256 lanes fit one chunk on hgms30 | S6: 158 lanes per chunk computed; pool used 1.7 of 12 GB | hgms30: repair time per generation −30 to −50 % | `test_chunking_matches_single_chunk` already asserts chunk-independence without a cap; with the cap the deadline split changes, so screen it on S6 | 2 h | memory beside cuOpt in A9: keep the old budget there (the field is per config) | A without the clock's cap, else B |
| **R6** | LP decode capacity: (a) `lp_decode_per_gen` adaptive — keep sending rows while the worker is idle and replies return in under 0.1 s; (b) drop rows whose integer part is already cached **before** choosing the batch (host-side hash; today they use up the N slots: hgms30 66 of 67); (c) a second and third worker on the idle A725 cores, each with its own basis | Q1: 1,404 unsolved at 0.01 s per LP; 104 cache answers for 2 solves; stockholm's worker busy 117 of 170 s | minutedispatchstrategy: LPs solved ×3; stockholm: ×2; hgms30: distinct integer parts offered > 2 | CPU tests with the warm-up decoder; S6; mechanism: solved, cached and not-solved counts | (a) + (b) 1 day; (c) 1–2 days | more decoded copies crowd the candidate set; workers stay inside footprint F (cores 1–3) so the comparator does not change | B |
| **R7** | Rank 1 distinct by integer part: among feasible candidates with the same integer assignment keep the best key only (`ranks.rank1_distinct: integer_part`, late default `vector`); with it, a cap on equal-key members (most distant first) for plateau instances | Q2: `r1_dmed` 0.0 on hgms30 and bts4-cta; snake's 26 twins | Rank 1 holds ≥ 10 distinct integer assignments by generation 10 on hgms30, bts4-cta, snake; LP-decode cache answers fall | unit tests on `ranks.py`; S6 + snake; mechanism: `r1_dmed` > 0 and the count of distinct integer hashes in Rank 1 | 1 day | fewer than 26 distinct assignments exist → Rank 1 stays short, which is the true state | B |
| R8 | LP-guided integer moves: the decode LP fixes integers by bounds, so HiGHS returns a reduced cost for each fixed integer column; send back the 16 largest in the improving direction per solved row, and add a mutation that flips 1–4 of them on that member (`mutation.lp_reduced_cost`) before FJ and the next decode | Q3: no better child from random 4-gene mutations; the LP is the one model of the objective the EA already solves | a material better child on ≥ 1 of nag, bts4-cta, minutedispatchstrategy, stockholm; I put it near 35 % | CPU test on the uc toy; S6; mechanism: children carrying the new origin bit, their feasible and better counts | 2 days | degenerate LPs give uninformative reduced costs; a new origin bit is needed (16 bits: check a free one first) | B, probe |
| R9 | CPU lanes for latency-bound work, **only if P says one core ≥ 10× the GPU's per-lane step rate**: the immigrants (and later a call's tail lanes) run on `FJCpu` in a worker process on cores 1–3 and join the next candidate set through the existing pending path (`_with_pending`) | S3, S4, S5: 50–1,000 steps/s per lane on the GPU on four instances; the CPU reference did 570,000 moves/s on one core on synthetic problems | removes the immigrants' call from the GPU; with tails, a further −15 to −30 % | CPU: `FJCpu` already mirrors the kernel; S6 | 2–3 days (immigrants), +3 days (tail hand-over needs the lane's weights moved) | A725 cores are slow and shared with the LP workers; Numba compile on the clock | B |
| R10 | spend free lanes: 512–1,024 children per generation, or two repair strategies per child in the same call (best kept) | S3, if P confirms calls are flat in k | more candidates per second at equal time | S6 | 1 day | survival, evaluation and memory grow with k; duplicates | B; gated on P |
| R11 | kernel work, chosen by P's counters, one at most at a time: (a) step 5 walks the whole violated set at every local minimum → bump lazily (a per-lane global offset plus per-row exceptions); (b) step 3 on long rows → the window for every long row (R2 covers it) or a cached score per variable for the cutoff row; (c) stall rule on the unweighted violation; (d) a one-warp path (threads 32) for instances whose rows are short | S5, S2 | 2–10× on the instances P names; unknown before P | P's micro-benchmark at equal steps, then S6; (a) is class A and must match bit for bit; (b)–(d) class B | 2–5 days each | kernel bugs; every change needs the CPU reference changed in step and compute-sanitizer | A or B |
| R12 | cuOpt as a repair service — **probe only**: cuOpt has no feasibility-jump entry point in the API the harness uses (`tools/cuopt_api_check.py`: `mip_heuristics_only`, `set_initial_primal_solution`, bounds on the data model). The available route is a restricted model (integers on which Rank 1 agrees fixed by bounds) solved heuristics-only for 5–10 s with a start | Q3; aim D-043 (the EA proposes the neighbourhood, cuOpt searches it) | unknown; start-up per call is the question | CPU: build the restricted model for hgms30 and bts4-cta, report its size; then one 5-min GPU probe: seconds to first incumbent per call | 1 day for the probe | D-042 stage 2: a stalled cuOpt kept a handed solution and did not build on it; two CUDA processes need the A9 memory gate | probe |
| R13 | warm-mode generation 0: when ≥ P/4 warm rows load, fill the initial population with warm rows and their 4-gene mutations under the children's horizon instead of repairing 256 random seeds uncapped | S7: 34 s on fastxgemm | fastxgemm: first generation at ≤ 10 s | S6 | 0.5 day | less diversity at the start; immigrants still bring random rows | B |
| R14 | config tests left from D-045, each one variable, only after the items above: `ranks.imp_tol: 1e-6` (F6), `ranks.rank0_select: violation` (F4) | Q5, Q6 | bookkeeping; D-045 predicts no new better child | S6 | 1 h each | none | B |

**Order and gates.** P → R1 → R2 → R3a → R4 → R5 (the first five after the profile; all configuration or host-side; R1 does not depend on P and can share its window) →
R6 → R7 → R3b (if P: flat in k) → R13 → R8 → then by P: R9 or R11 → R10, R12, R14. Stop and return to Berk if, after
R1–R7, S6 shows no better checked value than today's on any instance beyond fastxgemm and hgms30: the speed-ups
then buy generations that find nothing (Q3), and the next step is R8 / R12 or a different repair, not more speed.

**Not proposed:** CUDA graphs, launch merging, fewer syncs (profile 0: not a cost); a batched LP decode on cuOpt's
PDLP (first-order accuracy against the 1e-6 checker, and a second CUDA process); CPU FJ threads as extra
throughput (the GPU has spare lanes; only latency is short, which is R9's narrower case); any edit of
`frozen-v2.yaml` or `frozen-v2-f1.yaml`.

## 3. Predictions (written before any run)

- P: calls are flat within 30 % from k = 32 to 256 and rise less than 2× to 1,024; `row_scan_cap` 4,096 gives ≥ 10×
  on armed bts4-cta; hgms30's time is in step 5 (the violated set) or in chunking, fastxgemm's and nag's in step 3.
- R1 is the largest single gain for the aim: hgms30 unchanged in value (it is already within 0.3 % of the best
  known) but about 50 s earlier; fastxgemm's LP decode starts about 30 s earlier. Whether fastxgemm ends lower is
  inside the seed spread and is not predicted.
- R2 + R3 + R4 + R5 together: bts4-cta 10 → ≥ 60 generations, hgms30 27 → ≥ 80, nag 20 → ≥ 60. I put the chance
  that this alone yields a material better child on bts4-cta or nag near 20 %: Q3 is not a speed problem.
- R6 + R7: more LP-decode incumbents on minutedispatchstrategy and stockholm; a second-seed win on hgms30 or
  stockholm is the most likely new result for D-047's rule (near 40 %).

## 4. Rules

1. **Class A changes are bit-identical.** The reference exists: `tests/_engine_reference.py` (three toys, 12
   generations, compared column by column against `tests/fixtures/engine_reference_disabled.npz`; `t_first`, the wall
   clock, is not compared) passes unchanged, and so does a second deterministic toy run of the changed path itself
   (repair clock off, `continuous: auto`, the LP point delivered at t0, fixed `max_gens`: the clock and the LP-decode
   replies are timing-driven and cannot be compared byte for byte), on every non-time column; on the GPU the existing
   equivalence tests of `tests/test_fj_gpu.py` (`test_cross_check_cpu_module`, `test_chunking_matches_single_chunk`,
   `test_horizon_counterfactual_identity`, `test_pace_does_not_change_the_result`) pass unchanged, and a kernel
   change also passes compute-sanitizer. Tests run on CPU; GPU tests only inside a pool window.
2. **Class B changes are proven on rules, not on identity:** a late default that leaves every recorded hash in
   place, a CPU unit test of the new rule, a toy run that is bit-identical with the field at its default, then S6
   with the mechanism check and the keep rule fixed before the run. A kernel rule that changes is changed in
   `ls_fj_cpu.py` in the same commit, and the cross-check test stays green.
3. **One variable per measured step;** the control is the last adopted baseline, re-run when the window, the
   driver or cuOpt's version changed.
4. **Development only (D-010).** No confirmatory instance, no claim about the aim; `prereg-v2` and both frozen
   configs untouched. A result for the aim needs D-047's rule (two seeds, cuOpt alone 300 s at the same seed) after
   the items are adopted.
5. **Box.** Every GPU step under the box-window lease, in a daytime window; the profile and S6 need the serving
   window only if the memory gate says so (the EA alone holds a 12 GB pool); compiles inside a capped scope.
6. **Quota-lean (Berk: stop at 85 % of the weekly quota).** GPU time of the first five items: 15 min (P) + 36 min
   (baseline twice) + 5 × 18 min + 6 min (R3a's two extra runs) ≈ 2.5 h in one or two windows. Implementation by the coordinator directly, or by one
   narrow worker per item on a cheaper model where the change is mechanical (R1, R2, R5, R14 are config or a few
   lines); a review by Fable only for kernel items (R11) and for R4's rule. Check the quota before each window and
   stop the roadmap at 85 %, wherever it is.

## Sources read

`AGENTS.md` (aim, setting, rules for new experiments, layout); D-045 (with "Next step"), D-046, D-047; Development
log from "## D-044" to the end; `src/itrea/ea/ls_fj_gpu.py` (whole file), `engine.py` (`_step`, `_repair`, `_ls_run`,
`_immigrants`, `_admit`, `_after_survival`, `_stagnation`, `transient_budgets`), `repair.py`, `repair_clock.py`
(`decide`, `_choose`, `_cap`), `ls_fj_cpu.py` and `lp_decode.py` (module docstrings), `config.py` (`RepairCfg`,
`RepairClockCfg`, `SeedingCfg`, `StagnationCfg`), `tools/bench_ls.py` and `tools/cuopt_api_check.py` (heads),
`tests/test_fj_gpu.py` (test names and the throughput test), `tests/_engine_reference.py` (head), `elite.elite_spread`; traces `traces/raw/d045-a` (seed 3002) and
`traces/raw/d047-2b`. Not read: the kernel under a profiler (nothing was run), `ls_fj_cpu.py`'s step code,
`ranks.py`, the survival code, cuOpt's package beyond the API check's parameter list. The per-chunk split on hgms30
is computed, not observed.

**Step P + S6 result (2026-12-03 evening):** Development log § "D-048 step P (profile) and S6 screen". R1, R2 not kept (fastxgemm beyond band); R1b and R2b next.

**R1b (2026-12-04): KEPT** — new baseline `configs/frozen-v2-f1-r1b.yaml`. Next: R2b (row_scan_cap only where the cutoff-row scan dominates), R3a, R4, R5.

**Status 2026-12-04 evening:** kept R1b, R2 (cap 4,096), R3a, R5 (baseline `configs/frozen-v2-f1-b3-r5.yaml`); R4 not kept (R4b: start the post phase at the warm rows). Next per roadmap: R4b, R6 LP-decode capacity, R7 Rank 1 distinct by integer part, then re-run D-047 stage 2 with the new baseline.

## Search phase (Fable 5.2, 2026-12-05)

**Status:** draft by Claude Code (Anthropic Claude Fable 5.2) as advisor under Berk's delegation ("continue"), read-only: no
runs, no GPU, no code or config edits; this section is the only thing written. Development (D-010), aim D-043. Every
number is read from the R5-baseline traces `traces/raw/d048-s6/*__A5@d048r5__*` (seed 3002, 180 s, warm start:
`ea.summary.json`, `ea.events.jsonl`, `ea.genealogy.npz`) or from the code; every "expected" is a prediction. Analysis
scripts `/tmp/d048s_a.py`, `_b.py`, `_c.py` and `/tmp/d048s_recount.py` (table S1's better / twin / worse and infeasible
columns for all seven instances; outside the repository, to copy into `tools/d048/` if kept). "Better" = feasible
and below the warm incumbent by more than 1e-6 relative; "twin" = feasible within 1e-6 relative of it.

**Answer in six lines.**
1. On the five instances the EA makes moves of one size only: a 4-gene mutation or a crossover, then single-variable
   feasibility-jump (FJ) steps under an armed cutoff row. **0 of 270,080 child lanes ended FJ-feasible below the
   cutoff**; the lanes stall at about 1,000 steps. What comes out is the incumbent again (twins), a worse feasible
   point, or an infeasible point.
2. The LP polish of a feasible member's integer part made hgms30's whole gain and 65 % of fastxgemm's (D-045). It **never ran on
   bts4-cta**: its single solve hit the 10 s cold limit and the time-out was then answered from the cache 183 times.
3. 44–66 % of the EA's three A725 cores are idle in every run (238–359 of 540 core-seconds).
4. So the first search item is a CPU worker that solves a **small fixed sub-problem exactly** (HiGHS MIP on a
   neighbourhood of the incumbent chosen from the population): the only candidate that can act on all five.
5. It starts as an offline CPU probe on the warm files (1 day, no GPU, no engine edit) with a kill rule; the engine
   worker is built only if the probe passes.
6. Before it, a half-day step 0 repairs the bts4-cta polish. cuOpt as the sub-problem solver (R12) and LP-guided
   neighbourhoods (R8, reshaped) follow, each gated on what the probe shows.

### 1. Why no child reaches a better feasible integer structure

**Table S1 — R5 baseline, seed 3002, 180 s (children recorded in the genealogy = survivors; feasible children are close
to complete, infeasible ones are not).**

| instance (integers / continuous) | child lanes | lanes FJ-feasible under the cutoff | feasible children: better / twin / worse | infeasible with a better key (of them V < 1e-3) | LP decode, polish (F): solved ok / cached | LP decode, completion (I): ok / infeasible / range-fail | root LP in the run |
|---|---|---|---|---|---|---|---|
| bts4-cta (2,260 / 73,140) | 34,560 | 0 | 0 / 342 / 238 | 327 (0) | **0** (1 time-out at 10 s) / 183 | 0 / 248 / 0, 7 time-outs | 1.2 s, 33,525 (incumbent 762,986) |
| nag (1,385 / 1,499) | 5,120 | 0 | 0 / 1 / 24 | 82 (0) | 11 / 12 | 0 / 69 / 5 | 0.2 s, 465 (incumbent 1,260) |
| cdma (4,235 / 3,656) | 4,608 | 0 | 0 / 929 / 19 | 194 (0) | 38 / 11 | 32 / 2 / 9 | no solution after 0.33 CPU-s (not a time-out; status not read) |
| neos-4335793-snake (28,338 / 2,489) | 126,464 | 0 | 0 / 4,850 / 6 | 1,208 (407) | 1,185 / 509 | 0 / 0 / 5,916 | none in 10 s |
| pb-grow22 (25,124 / 0) | 99,328 | 0 (127 in the initial call, cutoff not armed) | 0 / 0 / 0 | 6,960 (90) | inert (no continuous variable) | — | 0.4 s, −449,681 (incumbent 0) |
| hgms30 (547 / 23,250), for contrast | 9,472 | 0 | 281 / — / — | 6,460 | 8 / 140 | 10 / 0 / 40 | none in 10 s |
| fastxgemm (414 / 19,980), for contrast | 18,944 | 140 | 1,583 / — / — | 15,271 | 43 / 208 | 22 / 29 / 13, 15 time-outs | none in 10 s |

Four separate causes, in the order of how firmly the traces show them:

- **C1 — the move is too small for the test it must pass (all five).** With `objective_mode: cutoff_row` a lane ends
  "feasible" only if every row holds **and** the key is below the incumbent. One-variable jumps from a 4-gene
  disturbance do not reach such a point: 0 lanes of 270,080, and `ls_finished_stall` is ≈ 100 % of all calls. More
  generations (×1.3–13 in the speed phase) repeat the same move, which is why best values did not change.
- **C2 — plateaus (snake, cdma).** Feasible children exist in number (4,856 and 948) and 99.9 % / 98 % are twins; the
  LP decode solved 1,185 / 70 fixed-integer LPs and every one ended at the incumbent's key. On cdma the key is about
  −1.58e15, so a relative 1e-6 is 1.6e9 in objective units; the EA cannot see a smaller gain there. An improving point
  needs several integers changed together.
- **C3 — coordinated integers (pb-grow22, nag, bts4-cta).** pb-grow22: 0 feasible children in 99,328 lanes below the
  trivial incumbent 0 (LP value −449,681; the MIPLIB solution file used as the best start in D-042 stage 2: −449,536;
  D-044's bar ≤ −4,495), while 6,960 recorded children are infeasible with a negative key, 90 of them with V < 1e-3. nag: 25 feasible children of 4,136
  recorded, 24 worse. bts4-cta: all 580 feasible children are within 1.2e-6 relative of the incumbent (median of the
  population +1.0e-6): continuous noise around the one integer assignment (R7's finding).
- **C4 — the LP polish is missing on bts4-cta (a defect, not a search limit).** `lp_decode.worker`: 256 solves, 0
  optimal, 0 ok, **no anchor basis ever**, so every solve is a cold one under the 10 s limit; 119 CPU-s spent. The
  polish of Rank 1's one integer assignment was tried once (35 s into the run, 46,204 simplex iterations, no feasible
  point at 10 s) and `_DecodeSolver.solve` remembers every solved row in the cache whatever its code
  (`self._remember(hashes[r])` after `_solve_one`), so the 183 later offers were "cached". Whether cuOpt's 762,986 is
  the LP optimum for its own binaries is therefore **not known**; on hgms30 that one solve was the whole gain
  (−15,549 → −44,216). The full relaxation solves in 1.2 s in the other worker, so the 10 s is a property of the
  cold fixed-integer solve, not of the model's size. The 248 "infeasible" completions say little about the
  neighbourhood: their sources had median V ≈ 1.1 (far from feasible) and HiGHS refused them in 0.15 s each.
- **Not a cause:** crossover has nothing to combine where Rank 1 is one integer assignment (bts4-cta) and R7 showed
  that making Rank 1 distinct does not create assignments; immigrants add none (R3a). **Idle CPU:** the EA's main
  thread uses 180 of the 540 core-seconds (about 110 of them system time in the yield-sync wait); all workers
  together 0.6 (pb-grow22), 1.3 (nag), 2.0 (cdma), 27.7 (snake), 121.5 (bts4-cta), 17.7 (hgms30), 43.2 (fastxgemm).

Not measured here (no vectors are stored for children): how many integers a repaired child differs in from its
parent, and the count of feasible improving 1-flips and 2-flips at the incumbent. The probe below reports both.

### 2. Candidates — where each can act at all

| candidate | bts4-cta | nag | cdma | snake | pb-grow22 | uses idle CPU | size |
|---|---|---|---|---|---|---|---|
| **N — neighbourhood sub-MIP worker** (HiGHS MIP on the incumbent's neighbourhood) | yes (LP cost is the risk) | yes | yes | yes | yes | yes | probe 1 day; worker 2–3 days |
| R12' — the same neighbourhoods solved by cuOpt heuristics-only | yes | yes | yes (cuOpt's cdma points fail the checker: D-042) | yes | yes | no (second CUDA process) | probe 1 day |
| R8' — decode-LP reduced costs as the neighbourhood selector | only after step 0 | yes | yes | weak (decode keys all equal) | inert (no LP) | yes | 1 day on top of N |
| root-LP guidance (RINS set, as a selector inside N) | yes | yes | no root LP | no root LP | yes | yes | inside N |
| k-flip / compound moves in the FJ kernel | yes | yes | yes | yes | yes | no | 3–5 days + CPU reference + sanitizer |

Chosen: **step 0, then N, then R12' or R8' by the probe's reading.** The kernel k-flip is not chosen: the sub-MIP
does exact k-flips inside its free set, and a kernel change costs the most for the same question.

**Step 0 — bts4-cta's polish LP (CPU, 0.5 day; no GPU).**
- Probe (`tools/d048/polish_probe.py`, new, CPU, one thread, capped `MemoryMax=8G`): read
  `datasets/d047_warm/bts4-cta__s3002.sol.json.gz`, fix the 2,260 binaries at the best row, solve the LP over the
  continuous part (a) cold with a 300 s limit, (b) warm from the basis of the full relaxation, (c) with HiGHS IPM;
  (d) on the worker's own path (one persistent model, `changeColsBounds` after a first infeasible solve, as in the run:
  (a)–(c) use a fresh model). Binaries are rounded before they are fixed. Report seconds, HiGHS's status, the
  incumbent's largest absolute row and bound violation (so "slow LP" is told from "infeasible at HiGHS's tolerance"),
  the objective against 762,986, and the checked value (`tools/d042_fastcheck.py`).
- If any variant returns a feasible point: change `lp_decode` so that (i) a TIME_LIMIT row is **not** remembered
  in the cache, (ii) the cold limit escalates 10 → 30 → 60 s while no anchor exists and the row is an F row,
  (iii) the anchor may come from the root LP's basis (`repair.lp_decode_cold: fixed | escalate`, late default `fixed`;
  class B). Mechanism measure: `lpd_ok_F ≥ 1` and `worker.optimal ≥ 1` on bts4-cta by 60 s; S6 as guard.
- Kill: no feasible point in 300 s by any of the four → leave the decode as it is on bts4-cta and record it.
- Expected: the LP solves in under 60 s by (b) or (c) (70 %); a material gain on the key (35 %; cuOpt's GPU
  heuristics do not LP-polish every incumbent, as hgms30 showed).

**N — neighbourhood sub-MIP worker (`repair.submip`, class B).**
- *Mechanism.* Fix most integers at the incumbent, free a chosen set F plus all continuous variables, add the cutoff
  `c·x ≤ inc − 1e-6·max(1,|inc|)`, give the incumbent as MIP start, and let HiGHS MIP (1 thread, presolve on) search
  for at most T seconds. Inside F the search is exact, so it makes the coordinated multi-integer moves C1–C3 lack.
- *Neighbourhoods (one per request, round-robin; each is a rule for F):*
  - N1 RINS: integers where the incumbent differs from the rounded root-LP point (needs the root LP: bts4-cta, nag,
    pb-grow22; elsewhere skipped).
  - N2 agreement: integers where the incumbent and a partner differ, the partner being (a) a Rank 1 member with
    another integer assignment, or (b) **a Rank 0 member with a better key and V below Rank 0's median** — the
    population's own proposal (snake's run recorded 407 such points with V < 1e-3, pb-grow22's 90, over the whole run,
    not held at once). Padded with N3 up to the target size.
  - N3 row block: integers of a connected set of rows grown breadth-first from a random row until |F| reaches the
    target share. Needs no LP and no partner: it acts on all five.
  - N4 local branching: all integers free plus Σ|x_j − inc_j| ≤ k over the binaries (k = 10, 20).
  - Target share of free integers 10 %, adapted per instance: ×1.5 after a solve that proves "no better point" in
    under T/4, ÷1.5 after a time-out without a solution.
- *Phase A — offline probe (CPU only, 1 day; `tools/d048/submip_probe.py`, new).* Inputs: the warm files
  (`datasets/d045_warm/{nag,cdma,neos-4335793-snake,pb-grow22}__s3002`, `datasets/d047_warm/bts4-cta__s3002`; pb-grow22
  has one row, bts4-cta one integer assignment, so N2 uses cuOpt's other rows only on nag, cdma, snake) and the
  root LP solved in the probe (60 s limit; cdma's "no solution" status read on the way). Per instance 14 solves:
  N1 ×1, N2 ×3, N3 ×6 (shares 5 / 10 / 20 %, two draws each), N4 ×2, and the two counts of feasible improving 1-flips
  and 2-flips at the incumbent on a sample of 10,000 pairs. One thread on one A725 core, T = 20 s, at most two solves
  side by side under `MemoryMax=8G -p MemorySwapMax=0`, outside any timed window: 5 × 14 × 20 s ≈ 24 core-minutes.
  Read per solve: presolved rows / columns / integers, status, seconds to the first better point, best checked value.
  Integers are rounded before they are fixed. **Control solve per instance:** the same fixings with F empty and no
  cutoff must return the incumbent's value; if HiGHS calls it infeasible (tolerances: cuOpt refused the cdma and nag
  starts for bound excursions of 1e-8, cdma has singleton rows with coefficients of 1.2e6, bts4-cta's incumbent has
  V = 1.1e-4), the instance is **void**, not "empty".
  - **Pass (mechanism):** on ≥ 2 of the non-void instances at least one solve returns a checked point better than the
    warm incumbent by more than 1e-6 relative within its 20 s.
  - **Gate for the 2–3 day build (phase B):** the pass, and on ≥ 1 instance the best checked point of the probe reaches
    the bar the aim uses: D-044's bar where listed (cdma −5.19e15, snake 61, pb-grow22 ≤ −4,495), else 1 % better than
    the warm incumbent (nag ≤ 1,247) or than cuOpt alone at 300 s (bts4-cta ≤ 743,448). A pass without the gate is
    reported and the build waits for Berk.
  - **Kill:** fewer than 2. Then read why (non-void instances only): solves that end "infeasible / optimal at the cutoff" mean the
    neighbourhood holds nothing (N is dropped; the stalled incumbents are local optima at this radius); solves that
    end at the time limit without a point on large presolved models mean the solver is the limit (→ R12' on the same
    neighbourhood files).
  - Expected: pass 55 %, gate 40 %; most likely on nag and cdma (LPs of 0.01 s), pb-grow22 (the incumbent is the trivial 0),
    then snake; least likely on bts4-cta (each node LP costs seconds).
- *Phase B — the engine worker (2–3 days, only after a pass).* New module `ea/submip.py` on `LPDecoder`'s pattern
  (spawned process, persistent HiGHS model, pipe, model digest, one request outstanding, read and solves on the
  clock, the EA's cores 1–3). Config `repair.submip: off | on`, `submip_time_limit: 20`, `submip_free_share: 0.1`,
  `submip_mix`, `submip_workers: 1` — late defaults off, so every recorded hash stays. Engine: after the survival,
  if the worker is idle, send the incumbent's integer part and F; the reply's vector joins the next candidate set
  through the pending path (`_with_pending`) like a decoded row and is evaluated on the device.
  - Origin: all 16 bits of the uint16 `origin` are in use (`ORIGIN_X_AGREE` is the last). Reuse `ORIGIN_LP_DECODE`
    with `lpd_src = −(1 + neighbourhood number)` and separate `smip_*` counters (no trace-format change); widening
    `origin` to uint32 touches the genealogy writer, `aggregate.py` and the tests (+0.5 day) and is not needed.
  - Scope: A5 only. In A9 the EA has one X925 core and cuOpt holds the A725 cores; the worker stays off there.
  - One worker first: R1 showed a busy CPU worker can halve fastxgemm's generations (36–45 → 17).
- *Mechanism measure:* `smip_incumbents ≥ 1` (a checked point better than the incumbent at send time by > 1e-6
  relative) on ≥ 2 of the 6 instances bts4-cta, nag, cdma, snake, pb-grow22, hgms30. *Guard:* generations on
  fastxgemm and hgms30 ≥ 0.8 × baseline. *Keep rule:* D-048's (mechanism passes; no instance worse than its band).
  *Kill:* 0 instances with a sub-MIP incumbent → not kept; guard broken and fastxgemm out of band → one retry at
  `nice 10`, then not kept.
- *Run plan (one window, GPU, ≈ 1 h 40 min):* S6 + cdma, pb-grow22, snake = 9 runs × 180 s = 27 min per arm, seed
  3002 (stockholm 3003), warm files as before, baseline `configs/frozen-v2-f1-b3-r5.yaml`. Arms: (1) baseline again,
  plus fastxgemm ×2 more — its band must come from ≥ 4 same-code runs (16,087–25,089 so far); (2) baseline +
  `repair.submip: on`; (3) **no-EA arm**: the same worker with N1, N2(a) on cuOpt's own warm rows, N3 and N4, fed by the warm
  incumbent and re-centred on its own improvements for the same 180 s, `max_gens: 0` (CPU only, can run outside the
  window). Arm 3 is the attribution D-043 needs: a gain that arm 3 also makes is "an LNS step on cuOpt's incumbents";
  I-TREA II's share is only what arm 2 adds to it, read on N2(b)'s incumbents (partners the EA made).
- *After a keep:* seed 3003 on the instances that moved, then D-047's rule (two seeds; cuOpt alone 300 s on footprint
  F at the same seed). Nothing before that is a statement about the aim.

**R12' — cuOpt heuristics-only on the same restricted model (probe, 1 day; only if phase A's kill reads "the solver is
the limit", or after N is kept and bts4-cta / snake still time out).** The neighbourhood builder writes the model with
the fixed integers as bounds; cuOpt runs `mip_heuristics_only` for 10 s with the incumbent as start
(`tools/cuopt_api_check.py` lists both). Mechanism measure: seconds from call to first incumbent, and better points
per call. Kill: start-up above 5 s per call, or 0 better points in 10 calls per instance on bts4-cta, snake,
pb-grow22. Run plan: the probe is one 5-minute GPU check per instance on those three inside a window; if it passes,
one arm (baseline + `submip_solver: cuopt`) on S6 + cdma, pb-grow22, snake, 180 s, seed 3002, against the same-window
baseline (27 min each). Risks: a second CUDA process (the A9 memory gate, 73 GB → serving window); D-042 stage 2 (a stalled
cuOpt kept a handed start and did not build on it — on the full model, not a restricted one); cuOpt's cdma points
fail the checker (singleton rows), so cdma is read on checked values only.

**R8' — LP-guided neighbourhood (1 day, after N is kept and step 0 is in).** Replaces R8's mutation: the decode LP
returns, per solved F row, the 64 fixed integer columns with the largest reduced cost in the improving direction;
F = those columns plus the integers of their rows (N5). Reason for the change (a reading of C1, not measured: no child vectors are stored): a flipped gene handed to FJ
seems to be flipped back or to leave the point infeasible; the sub-MIP can keep it. Mechanism measure: better points per solve of N5
against N3 over ≥ 20 solves each on nag, cdma, hgms30, bts4-cta. Kill: N5 not above N3. Inert on pb-grow22; weak
on snake. Run plan: one arm (N's kept config + N5 in `submip_mix`) on S6 + cdma, pb-grow22, snake, 180 s, seed 3002,
warm start, against N's kept config in the same window (2 × 27 min).

### 3. Order, and the one to build first

1. **Step 0** (CPU, 0.5 day) and **N phase A** (CPU, 1 day) — can run the same day, neither needs the GPU or a window.
2. **N phase B** if phase A passes (2–3 days + one window of ≈ 1 h 40 min).
3. **R12'** or **R8'**, by the reading above.
4. Stop and return to Berk if phase A kills N and R12's probe also fails: then the five stalled incumbents are local
   optima at every radius tried, and the positive results stay fastxgemm and hgms30.

**Build first: the offline sub-MIP probe (N phase A).** It is the cheapest test of the largest question (do better
points exist within reach of an exact search around cuOpt's stalled incumbent, on a single A725 core in 20 s), it
acts on all five instances, it uses the idle cores instead of the GPU, and its kill rule costs one day.

**Predictions (before any run).** Step 0: polish solves on bts4-cta 70 %, material gain 35 %. N phase A: pass 55 %.
N in the engine: a better checked value than the baseline on ≥ 1 of the five at seed 3002, 45 %; a win under D-047's
rule on a new instance at both seeds, 20 %. Share of N's gains that the no-EA arm also makes: more than half (so the
honest reading may be "a CPU LNS worker beside the EA", with the population's part measured by N2(b) alone).

**Rules.** D-048 § 4 unchanged: one variable per step; late defaults; CPU tests on toys; development only; every
incumbent checked; windows under the box-window lease, daytime, with the memory caps; no claim about the aim before
D-047's rule. Quota: the two probes are CPU; one GPU window for phase B.

**Sources read for this section.** AGENTS.md (aim, rules for new experiments, writing rules); D-043; D-048 with its
status lines; D-045 "Next step" § 1; Development log from "## D-047 stage 1" to the end; `mutation.py`, `crossover.py`,
`ls_fj_gpu.py`, `lp_decode.py` (module docstrings; `_DecodeSolver.solve`, `_remember`, `_solve_one`),
`seeding.lp_relaxation`, `population.py` (origin bits), `evaluate.py` (head); the R5 runs of
`traces/raw/d048-s6` for the seven instances of table S1. Not read: `engine.py`'s pending path (named from D-048's
own row R9), `ranks.py`, the R7 run's vectors, cuOpt's API beyond the check tool's list. Not run: anything.

## Result — N phase B (2026-12-05, Claude Code)
**Kept by the letter** (mechanism 5 of 6; no instance out of band); **guard broken** on fastxgemm (0.47–0.58× gens,
in band, no retry). **Attribution: not I-TREA II's yet** — arm 3 (sub-MIP alone) is equal or better on 7 of 9; arm 2
better only on nag and snake (one seed). Per this record, no statement about the aim before seed 3003 + D-047's rule,
now run with arm 3 beside arm 2. Numbers: Development log, "D-048 phase B".
- **Second seed (2026-12-05 19:2x):** hybrid beats cuOpt alone at both seeds on 4 (fastxgemm, nag, cdma, snake); the EA's
  own share over sub-MIP alone holds at both seeds on nag (N2b, EA partners) and snake only — **NARROW**. Not a
  statement of the aim: two instances, development runs.

## Phase C — attribution band (Fable 5.2, 2026-12-05 19:4x; decided under Berk's delegation, development)
No bandit / more workers / partner feed yet (they would help arm 3 equally). Build (~3 h): late default
`repair.submip_seed_offset` (Planner) + `--seed-offset` in `tools/d048/submip_only.py`; partner fields in the `submip`
event (partner id, origin bits, key, V, |difference set|; whether the final incumbent's chain holds an N2b point).
1. CPU, no window: arm 3, 180 s, offsets 1–6 on nag, snake, pb-grow22, bts4-cta (sample first: nag + snake, offsets
   1–2); plus nag N2a at T = 60 s over the 10 cuOpt partners.
2. Only if 1 does not kill: one GPU window, arm 2 on nag, snake × s3002/s3003 × offsets 0/1/2 (12 × 180 s).
- **Kill after 1:** arm 3 reaches nag ≤ 1,247 in ≥ 2 of 6 draws, or the T = 60 s N2a check reaches it.
- **Keep:** nag: arm 2 ≤ 1,247 via an N2b point in ≥ 4 of 6 runs AND arm 3 in ≤ 1 of 6, AND the partner's origin is
  an EA operator (mutation, crossover, FJ child), not a seeded/decoded row common to both seeds. snake reported beside
  (arm 2 median > 1 % better than arm 3's, N2b better point in ≥ 4 of 6), not gating.
- **Anything else = kill:** report "a CPU LNS worker on cuOpt's incumbents beats cuOpt alone on 4 of 8 at two seeds; an
  EA share is not shown"; an LNS-beside-cuOpt line is then Berk's call. After a keep: the partner feed.
- Predictions: keep 20 %; arm 3 reaches nag 1200 in ≥ 2 of 6, 25 %; partner seed-independent / not operator-made, 50 %.
- **Phase C result (2026-12-05 21:2x): KILL by the letter** (nag via N2b 2 of 6, rule ≥ 4). Statement per the rule:
  "a CPU LNS worker on cuOpt's incumbents beats cuOpt alone on 4 of 8 at two seeds; an EA share is not shown".
  Beside the rule: on nag only EA-operator partners reach 1,200 (arm 2 3 of 6, arm 3 0 of 6), snake median 49 vs 51.5.
  An LNS-beside-cuOpt line is Berk's call; reopening the EA share needs a superseding decision on this evidence.
