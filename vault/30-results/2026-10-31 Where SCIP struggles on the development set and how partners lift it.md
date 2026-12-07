# Where SCIP struggles on the development set and how partners lift it (2026-10-31)

Evidence agent of the SCIP-suggestions workflow, read-only on existing runs (A0 = SCIP alone, seeds 0–1; A9 on 26.08 and 26.10, D-030/D-031/D-034). Development data, descriptive. Verbatim below; scratch queries were in /tmp (not kept).

**SCIP alone vs SCIP inside A9 on SCIP's 15 weak development instances (read-only, existing runs only)**

The weak set is the instances with mean A0 P(120) ≥ 0.5 over seeds 0–1. That gives 15 of the 17; glass4 (0.344) and radiationm18 (0.229) drop out. neos-3004026-krka is in only on the mean (0.318 and 1.000). Unless a column says otherwise, values are seeds 0–1 in the form s0/s1. "26.08" is A9@c1r and "26.10" is A9@c1rc2610. sP is SCIP's own P(120) inside A9 (`solver_pt`) and P is the portfolio P (`pt`). Posts are shown as total: accepted / superseded / pending (rejected was 0 everywhere).

| inst | A0 P | A0 first inc (s) | A0 presolve (s) | A0 first root LP (s) | root node done | A0 nodes | A0 max cb gap (s) | 26.08 sP / P, final src, posts | 26.10 sP / P, final src, posts | A9 presolve (s) / first root LP (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| ca | 1.000 | – | 31.2/31.3 | never | no | 1/1 | 88 | 0.386/0.252, ea·ea, 5: 2/1/2 | 0.347/0.198, ea·ea, 6: 2/2/2 | 46–47 (26.10: 42) / never |
| chromaticindex | 1.000 | – | 1.2 | never | no | 1 | 119 | **1.000**/0.544, –, 2: 0/0/2 | **1.000**/0.006, –, 2: 0/0/2 | 1.4 / never (gap 118) |
| comp21 | 0.891 | 1.50/1.79 | 1.4 | 2.4 | yes | 20/20 | 30/34 | 0.599/0.567, ea·ea, 161: 53/108/0 | 0.329/0.300, ea·ea, 24: 20/4/0 | 1.6 / 2.3 |
| cryptanalysis | 1.000 | – | 77.0/79.1 | 90/97 | no | 1 | 30 | 1/1, –, 0 posts | 1/1, –, 0 posts | 98–108 / 113–119, or never |
| fhnw | 1.000 | – | 0.1 | 0.3 | yes | 76,205/139,123 | 2/1 | 0.108/0.010, cu·cu, 2: 2/0/0 | 0.106/0.004, cu·cu, 2: 2/0/0 | 0.1 / 0.2; proved optimal 4–7 ms after receipt |
| item_placement | 0.660 | 0.02/0.02 | 0.0 | 0.3 | yes | 36,132/23,704 | 0 | 0.250/0.249, ea·ea, 506: 284/221/1 | 0.304/0.303, ea·ea, 222: 160/62/0 | 0.0 / 0.0 |
| crna | 0.833 | 1.58/1.28 | 0.0 | 0.3 | yes | 144,584/155,752 | 0 | 0.437/0.436, ea·self, 22: 21/1/0 | 0.321/0.317, cu·ea, 12: 11/1/0 | 0.0 / 0.0 |
| doon | 1.000 | – | 8.3 | 12.2/12.0 | yes | 3/3 | 7/11 | 1/1, –, 0 posts | 0.737/0.687, cu·–, 1: 1/0/0 | 10 / 14 |
| krka | 0.659 | 38.2/– | 0.3 | 0.6 | yes | 3,237/7,411 | 2/5 | 0.072/0.004, cu·cu, 2: 2/0/0 | **1.000\***/0.003, –, 2: 0/0/2 | 0.4 / 0.5 |
| loue | 1.000 | – | 0.0 | 0.5 | yes | 1,589/1,642 | 5/6 | 0.547/0.539, self·ea, 48: 48/0/0 | 0.428/0.416, ea·ea, 105: 94/10/1 | 0.0 / 0.5 |
| kumeu | 1.000 | – | 3.5/3.1 | 24.6/21.6 | no | 1 | 24/34 | 0.263/0.118, cu·cu, 8: 3/5/0 | 0.069/0.056, cu·cu, 7: 6/1/0 | 3.5–4.2 / 22–25 |
| toguru | 0.772 | 5.24/5.24 | 4.9 | 16.3 | no | 1 | 12 | 0.673/0.613, ea·ea, 4: 3/1/0 | 0.465/0.218, cu·cu, 6: 4/0/2 | 5.1–5.8 / 17–20 (gap 13–42) |
| neos-960392 | 1.000† | 0.07/0.07 | 4.4/3.9 | ≤10.6/10.8 | no | 1 | 10/12 | 0.063/0.042, ea·ea, 13: 7/6/0 | 0.055/0.016, ea·ea, 12: 5/7/0 | 4.3–5.0 / 11–12.5; proved optimal 6–10 ms after receipt, 1 node |
| rail01 | 1.000 | – | 8.2/8.3 | 102.8/110.3 | no | 1 | 94/102 | 1/1, –, 0 posts | 1.000/0.961, –, 1: 0/0/1 | 12.2–12.9 / **never** (gap 107) |
| sing44 | 0.525 | 3.65/3.66 | 3.0 | 33.1/33.0 | yes | 3/3 | 30/31 | 0.405/0.332, self·self, 23: 7/16/0 | 0.363/0.222, self·self, 17: 5/12/0 | 4.1–4.8 / 36–40 |

\* krka on 26.10: the runner stopped all 4 runs at 3.4–8.3 s when cuOpt finished, so SCIP never polled the EA's 2 posts. That 1.0 is an accounting artefact.
† neos-960392 on A0: SCIP's only incumbent is the trivial objective-0 solution against an optimum of −238, which scores a primal gap of 1.

Non-weak, for reference: glass4 A0 0.344, A9 sP 0.249/0.243; radiationm18 A0 0.229, A9 sP 0.027/0.016.

How the fields were derived:
- "First root LP" for A0 is the first `bound` event in `solver.events.jsonl`, used only when `calls_by_timing` has key 2 (SCIP SOLVING stage, during the LP loop). For A9 it is the first `lps` event.
- "Root node done" means key 8, 40 or 44 is present in `calls_by_timing` (the after-LP-node timing).
- Timing codes were read from PySCIPOpt: 1 = before node, 2 = during LP loop, 8 = after LP node, 256/512 = presolve.

## Findings

1. **SCIP's weakness is mostly the root node.**
   - On 7 of the 15 (ca, chromaticindex, cryptanalysis, kumeu, toguru, neos-960392, rail01), SCIP alone never finished the root node in 120 s, in 14 of 14 runs (no after-LP-node callback).
   - On ca and chromaticindex it never finished even the first root LP solve.
   - SCIP alone found only 4 incumbents on those 7, all before its first LP solve: toguru at 5.24 s and neos-960392 at 0.07 s (objective 0).
   - In the 300 s screening runs the root node is still unfinished on ca, chromaticindex, cryptanalysis, rail01 and toguru.
   - Four of the other 8 are primal failures with the tree running: fhnw (76k–139k nodes, no solution), loue (1.6k nodes, none), doon (3 nodes, none), krka seed 1 (7.4k nodes, none).
   - Source: `/tmp/itrea_scip_q/q1.py`, `q4.py`; `solver.summary.json` keys `callbacks.calls_by_timing`, `nodes`, `presolve_s`; `traces/raw/screen1/*`.

2. **On three instances SCIP has already closed the dual side and lacks only a primal solution.**
   - In all 20 A9 runs where SCIP received the optimal value, it proved optimality 3–10 ms later: fhnw 8/8 at 12–14 s, krka on 26.08 4/4 at 8.2–8.7 s, neos-960392 8/8 at 12–25 s with 1 node.
   - On A0, neos-960392's dual bound reached −238 (the optimum) at 10.6 s, while the incumbent stayed at 0 for the remaining 110 s.
   - fhnw's and krka's dual bound is 0, which equals the optimum.
   - Source: `scip_status == optimal` rows, `wall_s` minus the last `inc_seq` time; `final_dual` in `solver.summary.json`; `bound` events.

3. **Partners lift SCIP by handing it the incumbent; SCIP rarely improves those solutions itself.**
   - SCIP's own P (`solver_pt`) falls from 0.889 (A0) to 0.519 on 26.08 and 0.489 on 26.10. On 26.10 it is 0.423 if the 4 krka stop runs are given the portfolio value.
   - Of SCIP's checked, deduplicated incumbents (4 seeds), 84 % on 26.08 (537 of 642) and 86 % on 26.10 (557 of 647) came from received rows.
   - Among runs that ended with an incumbent, the final one was a partner's in 38 of 44 (26.08) and 38 of 43 (26.10).
   - SCIP improved on a received solution itself in 12 of 44 and 12 of 43 runs, only where it branches or finishes its root LP:

     | instance | own improvements after a partner incumbent (26.08 / 26.10) | median lag |
     |---|---|---|
     | crna | 23 / 9 | 0.01 s |
     | loue | 30 / 29 | 3.5–4 s |
     | sing44 | 4 / 5 | 46–52 s |
     | comp21 | 2 (26.08) | – |
     | item_placement | 2 (26.10) | – |

   - Every one of these is a real improvement (at least 0.05 % relative), not a re-recorded copy. On the 7 root-stuck instances SCIP never improved a received solution.
   - With the EA alone (A3@lp1, 10-07), SCIP's own P is 0.708, with no gain on fhnw, krka, kumeu, doon or toguru.
   - Source: `q7.py`, `q8.py`, `q10.py`; `incumbents_checked.parquet` (role solver, ok, t ≤ 120, deduplicated at 1e-9 relative).

4. **SCIP never rejected a posted row.**
   - 1,598 posts were tried (786 on 26.08, 812 on 26.10): 0 infeasible, 2 feasible but not kept, 440 duplicates (207 + 233, mostly item_placement).
   - The losses are posts superseded before SCIP polled: 650 of 1,449 (45 %) on 26.08 and 427 of 1,258 (34 %) on 26.10.
   - Posts still pending at the end: 13 and 19. Of those 32, 17 are on ca, chromaticindex and rail01, and 4 are the krka stop runs.
   - 40 verdicts landed during SCIP's presolve (16 + 24) and were stored, so presolve is not a dead window.
   - Source: `posts_*` columns in `runs.parquet`; `verdict` events (`stored`, `feasible`, `dup`, `cuopt`).

5. **The "no exchange window" subgroup is the instances where SCIP sits in one long LP.**
   - Delay from an EA post to SCIP's verdict on it: median 0.07–0.26 s where SCIP branches; that is our `poll_s`.
   - On the LP-bound instances the median delay is much longer:

     | instance | median delay | max delay |
     |---|---|---|
     | ca | 14–16 s | – |
     | kumeu (26.08) | 13.6 s | – |
     | toguru | 4.5–8 s | 29 s |
     | sing44 | 4–7 s | 19 s |
     | neos-960392 | 1–2 s | 11 s |

   - Never delivered: chromaticindex 8 of 8 runs (on 26.10 cuOpt had a solution at 0.67 s, but SCIP sat in one LP from 1.7 s to 120 s), and rail01 26.10 seed 1 (posted at 25.9 s).
   - On ca, SCIP took the EA's row during presolve, then spent 72–78 s in one LP and never saw the EA's later improvements: SCIP 0.35–0.39 against portfolio 0.20–0.26.
   - The `no_exchange_window` column (first SOLVING callback after T/2) flags only cryptanalysis. That instance does have presolve callbacks (gaps of 17–30 s), and neither partner ever found a solution there. The column misses ca, chromaticindex and rail01.
   - `cb_max_gap_s ≥ 60` flags exactly those 3: 6 of 30 A0 runs and 12 of 60 runs per A9 family.
   - Source: `q9.py` (EA `post` seq matched to SCIP `verdict` seq); `cb_*` columns.

6. **SCIP's root LP is much slower than HiGHS's in the same runs.**
   - The comparison is the EA's HiGHS 1.15.1 LP worker against SCIP's first root LP (SoPlex 8.0.2), median over 8 A9 runs:

     | instance | HiGHS (s) | SCIP after its presolve (s) | ratio | LP objectives |
     |---|---|---|---|---|
     | kumeu | 0.23 | 19.8 | 88× | −18,774.7 vs −18,018.1 (different LPs) |
     | sing44 | 5.7 | 33.6 | 5.9× | same |
     | neos-960392 | 2.3 | 7.4 | 3.2× | same |
     | loue | 0.17 | 0.49 | 2.9× | same |
     | toguru | 5.3 | 13.0 | 2.5× | same |
     | doon | 2.4 | 4.2 | 1.8× | – |
     | cryptanalysis | 10.1 | 15.0, after 98–108 s of presolve | 1.5× | – |
     | ca | 17.8 | not done in 75 s | – | – |

   - chromaticindex and rail01: HiGHS hit its 60 s limit, and SCIP did not finish its LP in 118 s and 107 s.
   - HiGHS solves the original LP relaxation including its own presolve (`src/itrea/ea/seeding.py` lines 255–265), on core 6 shared with the EA. SCIP's time excludes its presolve. Both differences favour SCIP.
   - Source: `ea.events.jsonl` `lp` field `worker_wall_s`; solver `lps` events.

7. **Partner traffic itself barely costs SCIP; running beside the partners does.**
   - The plugin's exchange time is at most 0.78 s per run (mean 0.165 s) and the LP stream at most 0.78 s, so at most about 1.3 % of 120 s.
   - SCIP keeps its whole core: CPU time over wall time is 0.989–1.005 in every arm.
   - Paired with A0 at the same seed on the same core 5, SCIP's presolve is slower inside A9:
     - median 1.24× on 26.08 and 1.19× on 26.10, range 1.04–1.60×;
     - worst on the large instances: rail01 1.48–1.55×, sing44 1.42–1.55×, ca 1.34–1.49×.
   - The partner arms with little or no exchange show the same direction: SCIP with an inert plugin beside cuOpt 1.12× (3 pairs) and 1.115× (`A2@r3`, 8 pairs); SCIP with the EA but no cuOpt (`A3x@a9p`) 1.09× (3 pairs).
   - The root LP solve is 1.06–1.13× slower (kumeu 1.00×, toguru up to 1.26×). LP iterations per second over full runs are 0.96–0.97 of A0.
   - Node rates are not comparable, because received incumbents change the tree (item_placement 0.61–1.18×).
   - Consequences: rail01's root LP, which A0 finished at 103–110 s, finished in 0 of 8 A9 runs. cryptanalysis's root LP finished in 3 of 8 A9 runs against 2 of 2 alone.
   - Source: `q5.py`, `q6.py`, `q10.py`.

8. **About a third of the 26.10 gain goes around SCIP.**
   - The portfolio P moves from 0.448 to 0.306, but SCIP's own P only from 0.519 to 0.423 (krka corrected). Uncorrected it is 0.489; excluding krka, 0.453 against 0.328.
   - The gap comes from chromaticindex (portfolio 0.544 → 0.006, SCIP 1.0 in all 8 runs) and toguru (SCIP 0.465 against 0.218).
   - On kumeu the 26.10 lift does reach SCIP: cuOpt's first solution comes at about 1.0 s, before SCIP's presolve ends at 3.5–3.9 s, so the delay drops from 13.6 s to 0.4 s.
   - Source: `q7.py`, `q10.py`, `q9.py`.

## Properties of our harness, not of SCIP
- **Mailbox.** It holds one post at a time and SCIP polls at most every 0.25 s (`poll_s`). That causes the 45 % / 34 % superseded posts (72 % in A3@lp1), and the 0.07–0.26 s delay even while SCIP is polling.
- **Relay path.** cuOpt's solutions reach SCIP only through the EA. From cuOpt's first incumbent to the EA's first post of a cuOpt vector:
  - fhnw: 10.9–11.7 s. The EA's first generation took about 13 s, and SCIP proved optimality 0.13 s after the post, so SCIP's 0.10 on fhnw is all relay delay.
  - krka: 3–8 s.
  - chromaticindex: 35–78 s.
  - On toguru and comp21 the EA relays only rows that beat SCIP's incumbent, so not all of that time is delay.
- **HiGHS limit.** The EA's HiGHS LP has a 60 s limit, so the EA gets no LP point on rail01 and chromaticindex.
- **Early stops.** `solver_pt` on runs stopped when a partner finished scores SCIP as having nothing (krka on 26.10, 4 runs).
- **Double records.** `solver_inc_from_*` count incumbent records, and SCIP fires its new-best-solution event twice per accepted row; my counts deduplicate them.
- **Window column.** The `no_exchange_window` definition is the one discussed in finding 5.
- **neos-960392 score.** A0's 1.0 comes from the definition of the primal gap for an objective-0 solution, not from a bug.
- **Baseline.** A0 ran on 10-06/07 with an empty `harness` field, and no A9 window has a SCIP-alone run in the same window. ACPI temperature was not logged for A0 (A9 63–89 °C); the GPU SM clock is 2,392–2,405 MHz in both. So the slowdown could be shared-memory contention or thermal; the traces cannot separate them.
- **Plugin reach.** The plugin acts only at its timing mask. SCIP itself has no callback inside a simplex solve.

## SCIP side, for the "improve SCIP" question
**Measured:**
- The root node is never finished on 7 of 15 instances.
- SCIP alone finds no incumbent after its first LP solve on those 7.
- It proves optimality within 10 ms of receiving the optimum on 3 instances.
- Its root LP is 1.8–88× slower than HiGHS on 6 instances in the same run.
- cryptanalysis presolve takes 77–79 s alone, 65 % of the budget; ca takes 31 s.
- On toguru the dual bound rises at every cut round (1,120.99 → 1,170.82 over 13 values, each LP re-solve about 10 s), so a stall-based stop never fires.

**Read from SCIP 10 defaults via PySCIPOpt (no solve run):**
- `separating/maxroundsroot` −1 and `separating/maxstallroundsroot` 10.
- `lp/rootiterlim` −1 and `lp/initalgorithm` 's'.
- The LP solver is SoPlex 8.0.2.

**Hypotheses, not testable from these traces (each needs a run):**
- A time-based limit on root separation. On neos-960392 the bound was optimal at 10.6 s, yet the root was still unfinished at 120 s. With 10 stall rounds at about 7 s each the loop should have ended near 80 s, so something else keeps the root busy; the traces cannot name it.
- SCIP's LP-based heuristics are scheduled after the node LP, which would explain the missing incumbents. That comes from SCIP's documentation, not from this data.
- A different root LP algorithm or LP solver on instances like kumeu, sing44 and ca.
- A cheaper presolve on cryptanalysis and ca.
- A hook inside long LP solves so that outside or SCIP's own heuristics can run there.

The analysis scripts are in `/tmp/itrea_scip_q/` (`extract.py`, `extract2.py`, `q1.py`–`q10.py`). No repository file was edited and nothing was posted anywhere.
