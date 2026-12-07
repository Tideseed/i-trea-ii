# D-035 H_cu and the v1 strata move to GAMS's October 2026 Spark runs (cuOpt 26.10, 10 threads) — rule fixed before the archive is opened (2026-11-03, AgentRA on Berk's word)

**Status:** decided by AgentRA (Claude Code, Anthropic Claude Opus 5.5) on Berk's panel answer of 2026-11-03 09:3x,
**written and committed before the October archive was downloaded or opened**. Narrows
[[D-021 Our own external benchmark standard (ITX-1) — equal footprint inside the Spark's thermal envelope]] R3, R4, R9,
R22 and R36, and [[D-020 MIPfeas harness — GAMS's clock and integral, paired calibration of cuOpt 26.08]]'s A6m. Open to
a superseding decision on evidence. **Any change of a threshold, of the decisive set or of the test size is Berk's**: this
record moves the source column only.

## Why
- GAMS updated MIPfeas (page "Last updated: 30 Oct, 2026"; journal 2026-10-31 19:3x). Every solver now runs on an NVIDIA
  DGX Spark (the machine type we run on), with "solver worker and thread counts … capped at 10". The run wrapper is
  `gams mipfeas.gms … resLim 600 threads 10`. cuOpt 26.10.0 there: shifted geometric mean 0.0088, 232 / 233 feasible
  (26.08 on a GB10 in September: 0.0393). SCIP 10.1.0: 0.0609.
- D-021 R3 took H_cu from GAMS's cuOpt-GB10 26.08 column. v1 now runs cuOpt 26.10
  ([[D-034 frozen-v2 is re-read on cuOpt 26.10 — C1's set with cuOpt alone in the same window, two seeds first, four on a hint]]),
  so a cuOpt-weak set chosen from 26.08 would no longer describe where cuOpt is weak.
- Berk (2026-11-03 09:3x), asked whether the October trace and log files may be downloaded "to rebuild the cuOpt-weak
  instance list and move the calibration arm to 10 threads before prereg-v2": **"Yes, download (Recommended)"**. The
  option read: "The set is chosen from 26.10 data on the same hardware GAMS now uses."

## Source
- The archive linked as "The trace and log files of the runs (excluding the commercial solvers), the CSV and Excel files,
  together with the Python scripts": cloud.gams.com share `oQBzPAXDdzcKDNr`.
- It is downloaded into a new empty directory `data/mipfeas/gams-<Last-Modified date>/` (not in git, like all of
  `data/`). Its share id, Last-Modified and sha256 go into `vault/10-design/Datasets.md` beside the September block.
- The September archive stays on disk. Every phase-1 number that used it (M4, R36's 26.08 rows, the 26.08 H_cu) stays as
  recorded.

## Verification before any use (a failure stops this record; nothing is re-derived)
1. The archive's instance list is the same 233, and its references equal `solu.txt` (|Δ| ≤ 1e-6 relative).
2. **Our port, not their script:** `read_gams_trc` + `gams_integral` on the October traces reproduce `primalintegral.csv`
   per instance to 1e-9 for the cuOpt-Spark and the SCIP 10.1.0 columns. Their shifted geometric means (shift 0.001)
   equal the published **0.0088** and **0.0609** at the printed precision. If the trace format changed, the reader is
   fixed and re-checked on the September traces too (all 3,495 unchanged to 1e-12) before it is used.
3. **The logs:** cuOpt's parameters as GAMS passed them (`num_cpu_threads`, `time_limit`, the gaps, any new option) and
   the GAMS version are read from the October cuOpt logs and recorded. "10 threads" means what those logs say.

## Rules (D-021's, with only the source column changed)
- **H_cu** = the October cuOpt-26.10-on-Spark column, `pt_gams` ≥ 0.1 or no solution. Unseen = minus the 15 development /
  class-probe instances, then minus M3's does-not-fit list, as before.
  - Printed beside: the same column at P ≥ 0.5; "no solution" only; the 26.08 H_cu (75 / 65 unseen) with the overlap
    (in both / only old / only new).
- **W_SCIP:** our own screening decides, unchanged (seed 900, 300 s, Berthold P(300) ≥ 0.5). The two instances without
  a screening run (satellites2-40, supportcase22) are classed by GAMS's **October SCIP 10.1.0 Spark** row: the same
  machine type, and the commit our SCIP lab built. Their class under the September SCIP 10 row is printed beside.
- **W-only and E** follow from H_cu and W_SCIP as in D-021 R3.
- **R4's samples** are redrawn with the same generator seed (`numpy.default_rng(20261012)`) from the new strata: the
  E-sample (10 per quartile of the October cuOpt P) and the repeatability panel of 20 H_cu-unseen (10 with P ≥ 0.5 or
  none, 10 with 0.1 ≤ P < 0.5). If a group has fewer than 10, it takes all of them and the shortfall is printed.
- **`datasets/mipfeas_strata.csv`** is rewritten by `tools/derive_mipfeas_strata.py` pointed at the October archive. The
  26.08 columns are kept beside, renamed with a `_2608` suffix. prereg-v2 hashes the new file.
- **R22 — power** is recomputed at the new H_cu-unseen n with D-021's method and proxies, on the October traces.

## What goes to Berk before prereg-v2 is drafted
- **If H_cu-unseen falls below 40** (D-021 planned 65, R22's power was computed there), the choice is his, as a panel.
  The options: keep the rule with the smaller n and its power; a lower threshold; or W_SCIP ∪ H_cu as the decisive set.
  Nothing is chosen for him.
- The counts and the overlap are reported in any case, with "Good news / Bad news".

## The calibration arm (D-020's A6m, D-021 R9's ladder)
- A6m copies GAMS's cuOpt parameters from the October logs: `num_cpu_threads` = what they show (expected 10, from the
  wrapper's `threads 10`), `time_limit` 600, the gaps as logged. R9's ladder ("10 threads on 10 cores, then A6m") then
  has A6m at the same thread count as its first rung; the ladder is reduced to one rung if the logs confirm 10.
- v1's targets stay anchored on our own A6F (D-021 R6). M4 (A6F 26.08 vs GAMS's 24-thread GB10 26.08) stays as recorded.
  A 26.10 calibration (A6F on 26.10 against the October Spark column, D-020's 30 instances) is a prereg-v2 item, with
  its runs in a window.
- R36's published rows: "GAMS's cuOpt 26.10 on a DGX Spark, 10 threads: 0.0088", re-scored on our completed subset.

## Disclosure (for prereg-v2)
- On 2026-10-31 the SCIP lab (a private side quest on SCIP alone) ran SCIP master and two
  settings variants on 26 benchmark instances. These were I-TREA II's screening instances where SCIP 10.0.2 found no
  solution in 300 s. No I-TREA arm ran in those runs, and no I-TREA design choice used them. They are SCIP-alone runs
  like A0's.
- Their overlap with H_cu-unseen and W_SCIP-unseen is listed in the derivation's output. Whether they count as "seen" is
  stated in prereg-v2; they are not removed silently.

## Result (2026-11-03 09:4x; verification passed, counts read; nothing rewritten yet)
- **Verification passed** (all three checks; `vault/10-design/Datasets.md` § October 2026 has the archive's hash and the
  details). Our port matches `primalintegral.csv` to ≤ 2.2e-16 per instance and the published geometric means exactly.
- **The logs contradict this record's title for cuOpt.** GAMS ran cuOpt with `Threads 24` and cuOpt used all 20 cores.
  Only the CPU solvers had `Threads 10`. So, by the rule above ("10 threads means what those logs say"):
  - **A6m does not change** (D-020's parameters, the whole box);
  - R9's ladder stays as D-021 wrote it;
  - R36's published row reads "GAMS's cuOpt 26.10 on a GB10 machine, 24 threads requested, 20 cores: 0.0088".
  The title's "10 threads" stays as written (records are not retitled); this section corrects it.
- **H_cu under the unchanged rule** (October cuOpt column, P ≥ 0.1 or no solution):
  - 33 of 233, **31 decision instances** (unseen, after does-not-fit); 64 before;
  - 32 of the 33 were in the 26.08 H_cu, 43 left it, 1 is new;
  - at P ≥ 0.5: 5 decision instances; no solution: 1 (supportcase19).
- **W_SCIP:** unchanged, 62 decision instances. The two GAMS-classed rows stay W under the October SCIP 10.1.0 row
  (satellites2-40 P(600) 1.03; supportcase22 none). W-only grows from 17 to 40, E from 134 to 144.
- The October cuOpt P on the decision set: 66 at ≤ 0.001, 57 in (0.001, 0.01], 47 in (0.01, 0.05], 14 in (0.05, 0.1],
  26 in (0.1, 0.5], 4 in (0.5, 2), 1 none.
- **Power proxy** (bootstrap SE of the ratio of mean P between two GAMS cuOpt runs; P(95 % upper bound < 1) at a true
  ratio 0.75; an approximation, not D-021's exact method; scripts kept outside the repository):

  | decisive set | n | GAMS 26.04 vs 26.08 (D-021's proxy) | GAMS B200 vs GB10, both 26.10 |
  |---|---|---|---|
  | H_cu, October rule | 31 | rel. SE 0.054, ≈ 1.00 | rel. SE 0.124, ≈ 0.64 |
  | H_cu at P ≥ 0.05 | 45 | 0.045, ≈ 1.00 | 0.118, ≈ 0.68 |
  | H_cu ∪ W_SCIP | 71 | 0.046, ≈ 1.00 | 0.114, ≈ 0.71 |
  | 26.08 H_cu (for scale) | 64 | 0.043, ≈ 1.00 | 0.114, ≈ 0.71 |

  "Point ratio ≤ 0.75 at a true −25 %" stays about one half at any n (D-021 R22).
- **Disclosure:** 14 of the 31 H_cu decision instances are among the scip-lab's 26 held-out instances run on 10-31,
  and all 26 of those are in W_SCIP-unseen. I-TREA II's own A0 (`itx-a0`, seed 2000) had already
  run all 26.
- **31 < 40, so the decisive set goes to Berk** (§ "What goes to Berk"). The strata file is rewritten after his answer.

## Berk's choice (2026-11-03 09:5x, panel)
Asked which set decides v1's target now that H_cu has 31 decision instances: **"Keep the rule, n = 31 (Recommended)"**.
D-021 R3's rule stands on the October column; R19's target and R21's tests read the 31. The strata file is rewritten
with it (next).

## Addendum 2026-11-03 10:43 — the rewrite, its review, and the panel shortfall reading
- **The rewritten table:** `datasets/mipfeas_strata.csv`, sha256 `04b421521d12966054961216c2cf4eaa567e3216209c85ac335c576ced08dab8`.
  The 26.08 table is kept verbatim as `datasets/mipfeas_strata_2608.csv` (= the previous committed file, `c0221d42…`).
  The September values are also in the new table's `p_cuopt_2608` / `H_cu_2608` columns.
- **Counts:**
  - H_cu 33 / 31 decision; H_cu_p05 6 / 5;
  - W_SCIP 74 / 62 unseen; W-only 40; E 147 unseen / 144 decision;
  - E-sample 40; repeatability panel 15 (p05 5, p01 10);
  - tiers T1 31 / T2 80 / T3 119;
  - exposed (R33, unchanged) 37, of which 4 are in the 31.
  - The two GAMS-classed W_SCIP rows have Berthold P(300) 1.0 on the October SCIP 10.1.0 trace. (§ Result's "P(600)
    1.03" was the published `pt_gams`; the class is the same.)
- **Independent review** (a workflow: four lenses, each finding checked by two skeptics):
  - A re-derivation that does not import the module's `derive` gave **0 differing cells** in all 27 columns. The same
    script in September mode reproduces the old table exactly.
  - Its other confirmed findings were fixed before the commit: a paper-table builder that hard-coded D-021's sizes, the
    column dictionaries and docs, an A0 job writer that could overwrite run job files, a report label, missing
    printouts, and missing tests.
- **The panel shortfall reading (stated after the archive was opened; AgentRA's reading, open to Berk).**
  - § Rules says a group with fewer than 10 "takes all of them". The code reads this as no call to the generator for
    that group. The `default_rng(20261012)` stream therefore makes the E-sample draws and then the p01 draw.
  - The p05 group (5) and the E-sample are the same under either reading.
  - The other reading draws the short group as a permutation from the same stream. It changes 6 of the 10 p01
    instances:
    - in: bab6, cmflsp50-24-8-8, gfd-schedulen180f7d50m30k18, neos-4413714-turia, neos-5107597-kakapo, rocII-5-11;
    - out: dws008-01, momentum1, neos-3216931-puriri, ns1644855, square41, square47.
  - It affects only T4 / T5 (the repeatability panel and R8's noise scale), not the decisive set.
  - The no-draw reading stands because "takes all" is not a sample. It is chosen here, not inferred from the data.
- **Owed before prereg-v2:**
  - **map16715-04** is new to H_cu-unseen and has no A0 run (SCIP alone, `itx1`, 600 s). D-021 runs A0 on H_cu ∪
    W_SCIP unseen before the tag, so one A0 run is owed, in a CPU window. Until then the report lists it as missing
    and never drops it silently.
  - 11 of the 81 A0 runs already done are outside the new H_cu ∪ W_SCIP (71). They stay as recorded and are reported
    beside.
- **Where the 26.08 columns live** (wording correction to § Rules, "the 26.08 columns are kept beside, renamed with a
  `_2608` suffix"): the hashed table keeps only the two that define the old set, `p_cuopt_2608` and `H_cu_2608`. Every
  other 26.08 value (the old samples, tiers, panel, `p_scip10` from the Intel SCIP 10.0.1 row) is in
  `datasets/mipfeas_strata_2608.csv`, unchanged. The derivation tool prints the 26.08 class of the two GAMS-classed
  W_SCIP rows beside (both W).
- **Before A0's secondary comparisons are read,** map16715-04 must have its A0 run. The report names it as missing
  until then (`make-jobs itx-a0 --select d024 --instances map16715-04 --out jobs/itx-a0-map16715-04.jsonl`, same run id
  as its 26.08 job line).
