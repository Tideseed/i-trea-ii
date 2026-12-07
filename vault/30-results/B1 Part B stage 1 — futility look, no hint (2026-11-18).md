# B1 Part B stage 1 — futility look on 15 cuOpt-hard instances: **no hint** (2026-11-18, windows W-1117b + W-1118a)


> **Correction 2026-11-24** (independent check of the public findings note against the raw traces; the verdict and every
> number of the gate are unchanged). The descriptive paragraph below was wrong in two places: (1) cuOpt inside A9 found
> no incumbent on **three** instances, not two — supportcase19, neos-3216931-puriri **and momentum1** (cuOpt alone's first
> at 258.0 s); (2) A9's better cell on triptim1 is **SCIP's**, not cuOpt's: SCIP's first incumbent at 80.7 s gives A9's
> whole score (2 × 80.7 / 600 = 0.269); cuOpt's optimum inside A9 came at 174.6 s, after cuOpt alone's first at 113.6 s.
> All four better cells (momentum1, widden, ns1644855, triptim1) come from the SCIP / EA side; on momentum1 from SCIP's
> first solution and EA solutions SCIP accepted. The old text stays below for the record.

**Question.** D-024 (a)–(b) / D-021: the registered futility-only look of v1's external test (part B) — is frozen-v2's arm
A9 (SCIP ↔ I-TREA II on the GPU ← cuOpt) at least 5 % better than cuOpt alone (A6F) on the stage-1 instances, by the ratio
of means of call-clock `pt_gams` (≤ 0.95 = hint)?
**Verdict.** **NO HINT** (gate failed): ratio of means A9 / A6F = **1.730** over the 15 (A9 0.999, A6F 0.578); 1.563 without
the 2 R33-exposed instances (13). Futility-only: this is the gate, not a test result. Consequence as registered: no
stage 2 for this configuration (D-024 (d)); the guard-only stage of part B runs anyway (Berk 2026-10-13, "Guard-only stage
anyway"); the 15 join the exposed list.

## What ran
- `~/venvs/itrea-cuopt2610/bin/python -m itrea.experiments.pool jobs/itx-t1-stage1.jsonl --layout pair` (chains
  `logs/chain-1117b.sh`, `logs/chain-1118a.sh`); job file sha256 618d746108f5…: the 15 of `make_jobs.v1_stage1_mask` on
  `datasets/mipfeas_strata.csv` (sha256 04b421521d12…, D-035's strata; all tier T1, the panel) × {A9, A6F} × seed 2000,
  T = 600 s, harness `itx1`, cuOpt 26.10.0, split ext, set itx-t1, variant v1c2610.
- Configuration: `configs/frozen-v2.yaml` (sha256 d5907fc3c56a…, EA hash 835c7c5a249c; A9 run hash a589984bf24f, A6F
  06adc3cf3ca4); `prereg-v2` (26317f8) an ancestor of every run's revision (0fc38f3, 172f30c).
- Windows: pool 20261117-172337-3382126 (13 of 15 blocks, deadline stop 23:30) and pool 20261118-071926-3091876 (the
  2 owed blocks); lease i-trea-ii; flashnext-tf stopped through both; R26 gate opened both; GPU median SM clock
  2,392–2,398 MHz on every run; ACPI maximum 80 °C.
- Reader: `python -m itrea.analysis.itx_hint --pool-status logs/pool-status-1117b.json logs/pool-status-1118a-stage1.json`
  (172f30c; reviewed twice by Fable 5.2 before it read), run once at 11:31:40 → `datasets/itx_stage1_hint.json`
  (sha256 6807b7e65d88…).

## Numbers
| reading | n | mean pt_gams A9 | mean pt_gams A6F | ratio A9 / A6F | A9 better / worse / tie |
|---|---|---|---|---|---|
| decided (with exposed) | 15 | 0.999 | 0.578 | **1.730** | 4 / 10 / 1 |
| without the exposed (neos-3216931-puriri, square47) | 13 | 0.924 | 0.591 | 1.563 | 4 / 8 / 1 |
| without pairs holding a failed run | 15 | — | — | 1.730 (no failed runs) | |

Per instance (call-clock `pt_gams`, lower is better; 2.0 = no solution in 600 s):

| instance | A9 pt_gams | A6F pt_gams | A9 − A6F | exposed |
|---|---|---|---|---|
| momentum1 | 0.412 | 1.069 | -0.657 |  |
| neos-4722843-widden | 0.087 | 0.326 | -0.239 |  |
| triptim1 | 0.269 | 0.387 | -0.118 |  |
| ns1644855 | 0.068 | 0.176 | -0.108 |  |
| peg-solitaire-a3 | 2.000 | 2.000 | +0.000 |  |
| markshare2 | 0.949 | 0.933 | +0.015 |  |
| academictimetablesmall | 0.252 | 0.171 | +0.081 |  |
| square41 | 0.364 | 0.227 | +0.137 |  |
| highschool1-aigio | 1.249 | 1.006 | +0.242 |  |
| square47 | 0.975 | 0.489 | +0.485 | yes |
| neos-1354092 | 1.209 | 0.329 | +0.880 |  |
| dws008-01 | 1.408 | 0.522 | +0.886 |  |
| bab2 | 1.747 | 0.530 | +1.218 |  |
| neos-3216931-puriri | 2.000 | 0.490 | +1.510 | yes |
| supportcase19 | 2.000 | 0.010 | +1.990 |  |

Descriptive (not a registered reading; journal 2026-11-18 11:31): inside A9, cuOpt's own first incumbent comes later than
cuOpt alone's on 13 of 14 comparable instances (supportcase19 2.88 s alone vs none in 600 s; neos-3216931-puriri 12.3 s vs
none; bab2 106 vs 518 s; dws008-01 39 vs 417 s; neos-1354092 83 vs 344 s). A9's 4 better cells come from SCIP's stream
inside A9 (momentum1, widden, ns1644855) and, on triptim1, from cuOpt's own optimum inside A9. Why cuOpt is slower inside
A9: [[D-040 Is it the footprint or the EA — cuOpt alone on A9's 3-thread A725 footprint, three stage-1 instances]]
(development; both the 3-core footprint and the EA's GPU co-running).

## Integrity
- Runs: A9 15 / 15 completed, A6F 15 / 15 completed; 0 failed; 1 void + requeue (supportcase19 A9,
  `compiled_on_clock`: 2 CUDA cache entries after t0, rerun completed); 0 skipped; 0 `gpu_void` / `block_void`.
- Checker (D-037, 1e-6): A9 1,420 incumbents, 1,420 passed; A6F 1,337, 1,336 passed, **1 rejected**
  (triptim1, A6F: counted by D-037's rule; its trajectory loses that incumbent); 0 unchecked; 0 objective mismatches.
- Exchange (A9): EA → SCIP posts 258 (168 accepted, 0 rejected, 88 superseded untried, 2 pending at T); cuOpt rows
  injected into the EA 97; EA posts of cuOpt vectors to SCIP 84 (15 accepted); SCIP incumbents from cuOpt 14.
- Stops: A9 3 `ref_reached` + 1 `partner_end`, A6F 2 `ref_reached`; the rest ran to T.

## Caveats
- One seed (2000) per cell; 15 instances, all from the panel; a futility look, not a test.
- The A6F baseline gets all 5 cores of F; A9 splits the same F among SCIP, the EA and cuOpt (D-021's equal-footprint
  rule) — this is the registered comparison, and D-040 shows the split is what costs cuOpt.
- `pt_gams` 2.0 cells (no solution) weigh heavily in a ratio of means: A9's two "none" cells (supportcase19,
  neos-3216931-puriri) carry about half of the gap.

## Failures
- 2026-11-17/18: the reader of this look was written and reviewed only after the runs, before reading (it read once).
- An earlier draft of the journal (11-18 11:31) said the guard-only stage would not run; corrected the same day.

## Files
`datasets/itx_stage1_hint.json` (committed), `src/itrea/analysis/itx_hint.py`, `jobs/itx-t1-stage1.jsonl`; raw traces
`traces/raw/itx-t1/` (not committed).
