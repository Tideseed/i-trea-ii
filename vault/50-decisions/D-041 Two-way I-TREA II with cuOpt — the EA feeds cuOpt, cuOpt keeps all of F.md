# D-041 Two-way I-TREA II with cuOpt — the EA feeds cuOpt, cuOpt keeps all of F (draft, 2026-11-18)

**Status:** draft, designed 2026-11-18 by the Fable 5.2 advisor on Berk's go ("go ahead", 2026-11-18, to the question "start building the two-way version as the next development line?"); committed before any code or run. Development only (D-010). frozen-v2, part A and the owed guard-only stage are untouched and keep window priority.

## Why
- D-040: inside A9 cuOpt has 3 A725 threads (`pair.py:135`, `:283`) and shares the GPU with the EA; presolve runs 2–19× longer and early hits are lost.
- cuOpt receives nothing today: `cuopt_run.py:276` registers a GET callback only.
- Stage-1 traces (`traces/raw/itx-t1`, EA summaries): the system held far better points than cuOpt's own stream inside A9.

| instance | best known to the EA | cuOpt's own best inside A9 |
|---|---|---|
| momentum1 | 121,984 | none |
| ns1644855 | −1,419.7 | −590.0 |
| dws008-01 | 61,090.6 | 65,192.2 |

That supply was mostly SCIP's (journal 11:31). The EA logged `self` incumbents in 7 of the 15 runs.

## 1. Arms
**A10 = EA ↔ cuOpt, no SCIP.**
- **Why no SCIP:** a SCIP process pinned to core 5 takes one of cuOpt's five cores, which is D-040's loss in milder form. A10 asks what the EA adds to cuOpt; slice 0 tests whether the EA alone has supply. **A10s** (SCIP at nice 10 on core 5 as a second feeder) is the named fallback and needs its own addendum.
- **cuOpt:** `_CUOPT_F` exactly as A6F (`pair.py:263`, `:292`): pinned to cores 1, 2, 3, 5, 6 with `num_cpu_threads` 5, harness `itx1` (RMM 24 GB, host 24 GB, `pair.py:173`), `--send` as in A9 (`cuopt_run.py:253-264`).
- **EA:** a guest on core 6, overlapping cuOpt. `HostCfg.cuda_sched: blocking_sync` (`config.py:376`, `cuda_sched.py:45`) so it sleeps instead of spinning; process and LP worker at nice 10; host cap 6 GB (`pair.py:350`); GPU pool as frozen-v2.
- **New runner code:** a `ProcSpec.guest` flag. Today an EA with `x925=True` counts in `n_x925` (`pair.py:245-246`), so `cuopt_cores` would hand cuOpt only four cores (`pair.py:514-521`). Launch-time nice is also new; `nice_after_lp_spawn` acts only after the LP spawn (`config.py:370-377`).
- **GPU sharing — what exists:** the D-018 governor with modes active, shadow and forced (`config.py:338-342`; `backoff.py:25-33`). It is live only with `from_cuopt` (`engine.py:1316`), which A10 sets.
- **GPU sharing — new code:** mode `hold`. The EA launches no GPU work until cuOpt's first post on `info_cuopt` or 60 s of wall time, then holds a fixed duty of ¼ (the forced mode's token bucket). Phase Y as built still runs at duty 2^-level and ends on the EA's own incumbent, which is not enough against a 2–19× presolve slowdown.
- **MPS:** no code exists; rejected on a shared box.
- **Control A10o:** A10 with a registered SET callback that never offers. It isolates the registration cost (dual reductions off, C1 note :535) and the EA's own incumbents, which count in the arm's merged trajectory (`pair.py:1043`).

## 2. Injection
**SET callback first; MIP-start restart only on a trigger.**
- **Channel:** new `to_cuopt` (latest message wins, like `mailbox.py:172-178`), canonical order. `cuopt_run` maps it with `NameMap.to_local` (`mailbox.py:272`) into cuOpt's original variable order.
- **What the EA sends:** its best feasible member when it beats `inc_cuopt` (`engine.py:1236`) by `post_min_gain`, mirroring the solver rule (`engine.py:2122-2127`). Unchanged cuOpt vectors are never sent (the `cuopt_ids` marking, `engine.py:2160`). At most one offer is pending.
- **Check before offering:** in `cuopt_run`, on the parsed model in float64: bounds, integrality, row activity at 1e-6, and objective recomputed as c·x + offset. A failure is logged and dropped.
- **SET callback:** as in the probe (`probe_cuopt_setsol.py:92-102`): write `solution[:]` and `solution_cost[0]` when an unconsumed offer beats cuOpt's best.
- **Restart (slice 6):** cuOpt has no interrupt API (`cuopt_run.py:35`), so a restart is kill and relaunch with `set_initial_primal_solution` (`cuopt_verify_mipstart.py:96`).
  - Trigger: an offer unpolled for ≥ 90 s that is better than cuOpt's best by ≥ 1e-3 gap units, or cuOpt has no incumbent at all.
  - Limits: at most 2 per run, none after 480 s.
  - Cost: start-up ≈ 3 s (import ≈ 1 s, warm-up ≈ 1 s in stage-1 A6F summaries) plus a re-presolve (7.5–30.8 s there).
- **Attribution log** (`cuopt.events.jsonl`):
  - `offer_recv` (seq, obj, vector hash, t);
  - `offer_drop` (reason);
  - `set_call` (t, offered, seq);
  - every GET incumbent with its hash, `echo_of=seq` when it equals an offer, and `after_accept=seq, dt`;
  - `restart` (seq, cost in seconds).
- **Labels:** an incumbent is "injected" on an exact hash echo and "post-injection" afterwards. Causation is read only against A10o.

## 3. Build slices
| # | slice | test | effort |
|---|---|---|---|
| 0 | Offline supply replay on existing traces (CPU, no window) | unit test on a synthetic trace | 0.5 d |
| 1 | `to_cuopt` channel and the EA's offer rule | toy: fake mailbox, no echo of cuOpt rows, gain rule | 1 d |
| 2 | SET callback, pre-check, attribution events in `cuopt_run` | toy knapsack with a fake callback driver; bad offers dropped | 1 d |
| 3 | Arms A10 / A10o, `guest` flag, nice, run hash, job writer | plan tests: cuOpt on 5 cores with 5 threads, hash differs from A9 and A6F | 1 d |
| 4 | Back-off mode `hold` | fake-clock tests: no sleep debt before release, duty ¼ after | 0.5–1 d |
| 5 | GPU smoke in a window, released 26.10 venv, warmed CUDA cache | glass4 and dws008-01, 120 s: presolve on, ≥ 1 accepted offer echoed exactly, bad offer rejected, no `compiled_on_clock` | 0.5 h box |
| 6 | Restart supervisor — only if the test's M3 fires | toy: one trace across two child processes | 2 d |
| 7 | `tools/d041_report.py` with the rules below | fixture table | 0.5 d |

- **Slice 0 rule:** over stage 1's 15 A9 runs, count instances where an EA `self` incumbent is strictly better than cuOpt's own best for ≥ 10 % of the run. Go on if ≥ 4 of 15; otherwise stop A10 and write the A10s addendum. It is an upper bound, because SCIP seeded the EA in those runs.
- **Slice 5 matters because** the SET path was verified only on nightly a294 and the MIP start only on 26.08.

## 4. Development test (fixed before any run)
- **Instances — nine of stage 1's 15, all exposed, none in part A's 32:**
  - starved in A9: supportcase19, neos-3216931-puriri, dws008-01, bab2, neos-1354092;
  - A9 wins: momentum1, neos-4722843-widden, ns1644855, triptim1.
- **Runs:** seeds 2001 and 2002 × {A10, A10o, A6F}, T = 600 s, `itx1`, cuOpt 26.10, interleaved per instance in one window. 54 runs ≈ 9 h, so two windows, with every instance's three arms in the same window.
- **Metric:** call-clock `pt_gams`, as in stage 1.
- **M1, not starved:** on every cell cuOpt's `presolve_s` in A10 ≤ 1.5 × A6F's + 2 s, and its first own incumbent ≤ 1.5 × A6F's + 5 s. At most one of 18 cells may be "none vs found".
- **M2, the path works:** ≥ 1 accepted offer on ≥ 3 instances.
- **M3, restart trigger:** offers unpolled ≥ 90 s on ≥ 3 instances. If it fires, build slice 6.
- **Hint (futility-only, D-024):** ratio of means A10 / A6F ≤ 0.90 pooled and ≤ 1.00 on each seed; A10 / A10o ≤ 0.95 for the injection itself. The A6F seed-2001 / seed-2002 ratio is reported as the null.
- **Outcomes:**
  - M1 fails: one repair of the GPU policy (duty ⅛ or a longer hold), one rerun, then stop.
  - Hint without M2: the gain is the EA's own stream, not injection; recorded as such.
- **Confirmatory test:** only on a hint with M1 and M2. Instances by rule from `datasets/mipfeas_strata.csv`: `unseen` and not `exposed`, minus the 32 of `datasets/reference.csv`, minus stage 1's 15. It needs a new pre-registration, four seeds and A6F in the same windows.

## 5. Risks and stop rules
- **Empty supply without SCIP** (slice 0). Stop A10.
- **SET fails on the released 26.10** (slice 5). Stop, or go restart-only with Berk's word.
- **Registration cost:** stop if A10o / A6F > 1.10.
- **GPU contention survives `hold`:** M1 fails twice. Stop the line; MPS is not an option here.
- **Polling limit:** SET is polled only when cuOpt's own population improves, so it is dead exactly where cuOpt has no incumbent (supportcase19, puriri in A9). Only slice 6 reaches those cases.
- **One search path per seed** (D-040). No claim from this test beyond the hint.

---

**Not verified:**
- The slice-0 supply count is not computed; the command sandbox blocked the trace scan, so the evidence above is three EA summaries plus per-run `self` counts.
- The size of the confirmatory set is not counted.
- I did not check `make_jobs` or the pool for how the 26.10 interpreter reaches a new arm.
- The restart-cost figures come from two stage-1 A6F summaries.
## Slice 0 result (2026-11-18 13:3x, `python tools/d041_slice0.py`, tests `tests/test_d041_slice0.py`)
EA's own (`self`) best strictly better than cuOpt's own best, share of the 600 s, stage-1 A9 runs: momentum1 0.960,
ns1644855 0.848, dws008-01 0.376, highschool1-aigio 0.206 (early only; cuOpt ends far better, 542 vs 3,203),
academictimetablesmall 0.077, markshare2 0.027, bab2 0.009; 0 on the other 8 (the EA logged no own incumbent on 8 of 15,
including supportcase19 and puriri, the two cells cuOpt loses on the small footprint).
**4 of 15 ≥ 10 % → GO by the rule — at the threshold, and an upper bound** (SCIP seeded the EA in these runs). Injection
cannot help where the EA has nothing (supportcase19, puriri): there, only cuOpt's full footprint helps.
