# D-034 frozen-v2 is re-read on cuOpt 26.10 — C1's set with cuOpt alone in the same window, two seeds first, four on a hint (2026-10-30, AgentRA on Berk's word)

**Status:** RESULT 2026-10-31 08:56: § Outcomes **(a)** — four seeds VALID 136 / 136, HINT present 0.835 (seeds 2–3 alone 0.784), GUARD holds +0.095, not at floor (§ Result). The next step is Berk's. Decided by AgentRA (Claude Code, Anthropic Claude Opus 5.5) on Berk's instructions of 2026-10-30, **before any run
of sets `c1r-ysync-ld0-c2610` / `c1r-ysync-ld0-c2610-s23`**; open to a superseding decision on evidence. **Not run.**
- Revised the same day after an independent review, before its first commit and before any run (list at the end).
- A change to any rule below before the first run of a set is a dated amendment here.
- Development only ([[D-010 Develop the algorithm first on a small development set]]): every number it produces is
  descriptive.
- **Nothing here adopts or re-tunes anything.** What follows each outcome is Berk's decision (§ Outcomes).

Issues: #31 (cuOpt 26.10 re-baseline), #35, #36; milestone v1.

## In one paragraph
cuOpt 26.10 is released (v26.10.00, 2026-10-14). Its notes report "MIP heuristics improved by 3.2x on primal integral
metric (geomean over the feasible MIPLIB2017 instances)". That is NVIDIA's measurement on its own hardware and time
limit. Our metric is P(120) on 17 instances on footprint F, so the figure does not predict our runs.

The phase-1 result (HINT 0.798, GUARD +0.045;
[[D-031 The phase-1 interim result rests on four seeds — C1 runs again at seeds 2–3 on the frozen-v2 candidate and is read with D-030's seeds 0–1]])
was measured against cuOpt 26.08, so whether it holds on 26.10 is not known. This record re-runs C1's set unchanged on
26.10:
- **who:** the 17 development + class-probe instances, frozen-v2 (A9) against cuOpt alone on the same footprint (A6F),
  in the same windows;
- **stage 1:** seeds 0–1 (68 runs) first, gated by C1's futility-only hint;
- **stage 2:** seeds 2–3 (68 runs) only through the gate, read with stage 1 as D-031 read four seeds.

The same runs re-baseline cuOpt alone on 26.10 (#31 step 3). They also re-measure chromaticindex's first-solution delay
(#31 step 5) and comp21's cuOpt-alone crashes, without extra runs.

## Why
- **Berk, 2026-10-30:**
  - *"cuopt new version is officially stable and we can rerun experiments with the updated version"*;
  - at 12:2x CET, on a question panel about windows that stop the LLM servers: *"I am back you can go ahead"*.
- **v1 runs on cuOpt 26.10.** [[D-019 v1 — deadline and performance target]] says so, while C1 froze the development
  configuration on 26.08. #31 lists the steps: venv, API check, A6 re-baseline, A9 smoke, D-018's S_first on
  chromaticindex.
- **The baseline may have moved.** cuOpt 26.10's notes list new MIP heuristics:
  - RENS, mutation and ruin-and-repair LNS;
  - diving and sub-MIP during cut passes;
  - a CPU feasibility-jump portfolio;
  - new presolve reductions;
  - a shorter time to the first solution.

  I-TREA II's aim is to help each solver where it is weakest ([[D-013 Aim — lift each solver's weakest cases]]).
  Against cuOpt 26.10, which NVIDIA reports stronger on its benchmark, that aim has to be measured again.
- **One question per change, as far as the environment allows.**
  - The A9 configuration stays frozen-v2, byte for byte.
  - The pool runs every process under the 26.10 environment, so the EA and SCIP load its CUDA Python packages and pip
    copies of the CUDA 13.0 libraries, at the system's versions (§ Environment). A validity leg checks that the EA and
    SCIP report phase 1's versions.
  - Within this record, A9 and A6F run the same cuOpt build in the same window.
  - Any difference from phase 1's reading is cross-day: it mixes cuOpt 26.10, this environment change and day-to-day
    drift (D-032 read glass4's flag as drift), and is reported as descriptive only.
- **Staged as [[D-024 Targeted first, wider only on a hint — staged testing for development and v1]]:** two seeds first,
  with a futility-only gate; four only through it, as D-030 → D-031 did.

## Environment — what changes and what does not
| | phase 1 (26.08) | this record (26.10) |
|---|---|---|
| interpreter | repository `.venv` (Python 3.12.3) | `~/venvs/itrea-cuopt2610` (Python 3.12.3), repository installed editable |
| cuOpt | `cuopt-cu13` 26.8.0 | **`cuopt-cu13` 26.10.0**, the released wheel from `pypi.nvidia.com` (libcuopt git `e93f7dc5a0be`); no nightly. `libcuopt` is now split into `libcuopt-mathopt` / `-routing` / `-client` 26.10.0 |
| RAPIDS stack | rmm / raft / kvikio 26.8.0, cudf 26.8.1, rapids-logger 0.2.3, nccl 2.30.7 | rmm / raft / kvikio 26.10.0, cudf 26.10.2, rapids-logger 0.3.0, nccl 2.31.2 (cuOpt's own requirements) |
| CUDA Python | cuda-bindings 13.4.2, cuda-core 1.2.0, cuda-pathfinder 1.8.2 | cuda-bindings 13.4.4, cuda-core 1.2.2, cuda-pathfinder 1.8.5 |
| CUDA libraries | system CUDA 13.0.3 (NVRTC 13.0.88) | pip wheels at the system's versions (`cuda-toolkit` pinned 13.0.3.0: NVRTC 13.0.88, cudart 13.0.96). CuPy loads the pip NVRTC (checked: version 13.0, CuPy runtime 13020 in both) |
| unchanged | — | numpy 2.4.6, SciPy 1.18.1, CuPy 14.2.0, PySCIPOpt 6.2.1 (SCIP 10.0), HiGHS 1.15.1, numba 0.64.0, pandas, pyarrow, redis |

- **Install:** `uv pip install --only-binary :all:` (no source builds). Every non-RAPIDS package is constrained to the
  phase-1 `.venv`'s version. The freezes and the constraints file are in `tools/env/`.
- **Phase 1 stays reproducible:** the phase-1 `.venv` stays on 26.08.
- **API check** (`tools/cuopt_api_check.py`, CPU only) passes on both versions:
  - every parameter the runner sets is accepted and reads back;
  - the DataModel and Solution methods the runner calls exist;
  - cuOpt calls the Python solution callbacks with four arguments.
- **Defaults:**
  - one changed (`mip_hyper_heuristic_related_vars_time_limit` 30 → 2);
  - 27 added;
  - 6 removed (the distributed-PDLP pair renamed, four `mip_hyper_*` tunables);
  - the MIP tolerances unchanged: integrality 1e-5, absolute 1e-6, relative 0 (#36).
- **CPU test suite on 26.10:** 1,337 passed, 1 skipped, 1 xfailed.
- **Compiled code:** `libcuopt_mathopt.so` ships sm_120 compiled code and sm_120 PTX (`cuobjdump`). GB10 (sm_121) runs
  sm_120 compiled code without JIT. The guarantee is still the runner's CUDA-cache leg: a kernel compiled after t0 voids
  its run, and the run is repeated once.

## The runs
| | stage 1 | stage 2 (only through the stage-2 gate) |
|---|---|---|
| set | `c1r-ysync-ld0-c2610` | `c1r-ysync-ld0-c2610-s23` |
| job file, sha256 | `jobs/c1r-ysync-ld0-c2610.jsonl`, `49862375fccb0df306ace22d1e4ea6ea8e740b53bc90f9c460ea9bda5cb4c76d` | `jobs/c1r-ysync-ld0-c2610-s23.jsonl`, `71d614c0a9353f6710317b250d7e83f9e7902e0b1d40b286d7c611f57178e93d` |
| seeds | 0, 1 | 2, 3 |
| runs | 68 in 34 blocks (instance × seed) | 68 in 34 blocks |

- **The jobs are D-030's and D-031's** (`make_jobs.c1_rerun("ysync-ld0", …, cuopt="26.10")`):
  - the 17 instances × {A9, A6F}, 120 s, harness `ext`, split dev;
  - A9 runs `configs/itrea2-dev-rc-3way-ysync-ld0.yaml`, byte-identical to `configs/frozen-v2.yaml` (EA hash
    `835c7c5a249c`, run hash `f345de0ab936`);
  - A6F = A6F@r13x's job (run hash `82a371305f88`);
  - each block alternates its first arm by seed.
- **Every field equals** the 26.08 job of the same instance, arm and seed except set, stratum, block, `variant` and the
  new `cuopt` field. Tests check this (`tests/test_make_jobs.py`), and that both files are the writer's output byte for
  byte.
- **The version is in the label, not the hash.**
  - The variant is `c1rc2610` (labels **A9@c1rc2610**, **A6F@c1rc2610**), so every run id is new.
  - Checked 2026-10-30: none of the 136 ids is in another job file, in `datasets/runs.parquet` (1,497 rows) or under
    `traces/raw/`.
  - The run hashes stay the pinned ones. Any reading that selects runs by run hash alone would mix 26.08 and 26.10 runs.
    D-034's report selects by label and set and prints each run's cuOpt version.
- **Version guard (new, this record):**
  - Each job carries `cuopt: "26.10"`. The pool refuses to start unless the interpreter that runs cuOpt has the
    **release** of that version installed (`pool.check_cuopt_version`, preflight).
  - Jobs written before D-034 count as `26.08`, so a phase-1 job file can no longer run on 26.10 under its old labels.
    Toy smoke jobs are exempt.
  - The cuOpt process checks again, from the package metadata before any CUDA work and from `cuopt.__version__` after
    import (`cuopt_run --expect-cuopt`). It records the version in its summary at once.
  - A refusal by the runner is a harness fault: the run is void (`runner_error`), never an arm outcome.
- **Command:** `~/venvs/itrea-cuopt2610/bin/python -m itrea.experiments.pool jobs/c1r-ysync-ld0-c2610.jsonl --layout pair`.
  Default `--order-seed`, no warm-up run, as D-030 and D-031.
- **Windows:**
  - daytime only (never 00:00–07:00), the project's lease, both local LLM servers stopped (a harness requirement), the
    GPU gates of every pool (AGENTS.md);
  - a stage may span windows, by whole blocks, so every A9 / A6F comparison is same-window.

## Before the first timed run (untimed; in the first window)
1. `tools/cuopt_verify_mipstart.py` on 26.10 (#31 step 2).
2. The gpu, solver and integration tests, run with `~/venvs/itrea-cuopt2610/bin/python -m pytest`, the cold-cache tests
   included (AGENTS.md).
3. A0 / A6F / A9 smoke runs on a toy instance (#31 step 4).
4. A pool dry run of stage 1 with the 26.10 interpreter: preflight passes (lease, serving, freeze, harness, cuOpt
   version) and the memory plan fits.

**No timed run starts if** step 2 or 3 fails, or step 1 fails on `start_used`, `presolve_kept` or `oob_rejected`. The
other outputs of step 1 (V5's signal timing, V7's deterministic mode) are reported for #31 and do not gate. A failure goes
to the journal and to Berk.

## Validity — fixed before any run
**Code, fixed before the first run.** These are committed together with this record, before the first timed run:
- the version guard;
- `tools/cuopt_api_check.py`;
- the two job files;
- `tools/d034_report.py`, with tests on synthetic run tables.

The journal names the commit. Every run's `run.json` `env.git` must show that revision or a later one with `src/` and
`configs/` unchanged.

`tools/d034_report.py` reads each set with C1's legs, as `tools/c1r_report.py` reads them:
- complete (68 of 68 per set, each with P(120));
- harness `ext`;
- each run id its job's;
- no compile on the clock (the project's CUDA cache on every run, the CuPy cache on A9);
- the two runs of a block in one window;
- A9's CUDA flag `yield` set, verified and held.

**Two new legs:**
- **version**, per run, every condition required:
  1. the cuOpt process ran with `--expect-cuopt 26.10` under `~/venvs/itrea-cuopt2610/bin/python` (the runner's record
     of its command, `run.json` `processes`);
  2. `run.json` `env.versions.cuopt` is exactly `26.10.0`;
  3. where `cuopt.summary.json` holds `versions.cuopt`, it is exactly `26.10.00`.

  A cuOpt process stopped by the runner (SCIP proved optimality; 26.08 had 12 such A9 runs in 136) or crashed before
  writing a version (comp21's rc −11 crashes) passes on 1–2 and is counted beside as "version from the command line".
  The VALIDITY line prints that count. Any pre-release version string fails the leg.
- **unchanged partners**, per run, every condition required:
  - every A9 run's `ea.summary.json` `versions` equals phase 1's: cupy 14.2.0, numpy 2.4.6, scipy 1.18.1, numba 0.64.0,
    highspy 1.15.1, pyscipopt 6.2.1, cuda_runtime 13020, cuda_driver 13000;
  - every run's `solver.summary.json` `versions`, where present, shows pyscipopt 6.2.1 and SCIP 10.0;
  - `run.json` `env.kernel` is 6.17.0-1031-nvidia and `env.gpu.driver` 580.173.02.

  The four-seed reading is computed only if both stages show the same values.

**Verdicts:**
- **VALID** when every leg passes;
- **INVALID** when any leg other than completeness fails — the set and the leg are named, and no rule is read;
- otherwise **INCOMPLETE (n of 68)**.

A failed run of an arm is an outcome of that arm (D-002 §6). The `keep` reading leads; `exclude` is printed beside. This
matters for comp21-2idx, where cuOpt alone crashed on 3 of 4 seeds on 26.08 (on 10-15 / 10-16, not on 10-13).

## Rules
Seed means: P̄(i, arm) = the mean of P(120) over the reading's seeds, each seed weighted equally.

**Which run table.**
- Every number is computed on the one `itrea build-runs` after the reading's last run.
- The stage-1 reading is saved as JSON when it is read (`logs/d034-stage1.json`).
- The final reading prints every difference between its seeds 0–1 half and that JSON:
  - ca__Scenario400_reserves_1's reference is provisional (`best_of_study`), and a stronger cuOpt is its likeliest
    improver, so a move on ca is that re-scoring;
  - anything else goes to the journal before the result is quoted.
- The 26.08 numbers beside are re-scored on the same build and printed next to D-031's published values.
- Each instance's count of incumbents that beat its reference (`beats_ref`) is printed beside.

**Criteria** (D-022's thresholds and functions, `tools/d022_report.py` `c1_hint` / `c1_guard`):
1. **HINT:** the ratio of means of P(120), A9@c1rc2610 / A6F@c1rc2610, over **the fixed 11** (not re-selected):
   neos-2746589-doon, cryptanalysiskb128n5obj16, rail01, neos-2657525-crna, neos-3024952-loue, sing44,
   ca__Scenario400_reserves_1, item_placement_9903, neos-960392, neos-4763324-toguru, comp21-2idx.
   - Present iff **≤ 0.95**. INCOMPLETE while a run is missing.
   - **Futility-only** (D-024 rule 2): a present hint declares no success.
   - The fixed 11 were cuOpt's weak set on 26.08 (3-core A6 runs). They stay the gating set because they are the only
     weak set chosen on runs independent of this record's (D-013). The comparison with phase 1 is beside, cross-day.
2. **GUARD:** the mean bounded d of A9 vs A6F on the seed means over **all 17** is **≥ −0.05** (both P = 1 gives
   d = 0). INCOMPLETE while a run is missing.
3. **FLOOR:** AT FLOOR iff A6F@c1rc2610 has P̄ < **0.10** on **at least 6 of the fixed 11** on the result's seeds, i.e.
   cuOpt alone is near-best early on a majority. The 0.10 is a judgement, not a derived value.
   - It selects outcome (c). It never changes the HINT or the gate.
   - Printed beside the HINT line: the same ratio over the fixed 11 without the instances where both arms have P = 1 on
     every seed, and how many such instances there are. cryptanalysiskb128n5obj16 (reference 0) and rail01 were at
     P̄ = 1 for both arms on 26.08 and pull any ratio towards 1.

**Stage-2 gate**, read on stage 1 only at 68 of 68 runs:
- **INCOMPLETE stage 1:** its missing blocks run first (same job file, whole blocks).
- **OPEN** iff stage 1 is VALID and either:
  - **(i)** its HINT is present; or
  - **(ii)** W_cu(26.10) — the instances among the 17 where A6F@c1rc2610 has P̄ ≥ 0.5 on seeds 0–1 — has **at least 3**
    instances with A6F P̄ < 1, and the ratio of means A9 / A6F over W_cu(26.10) on seeds 0–1 is **≤ 0.95**.
- Condition (ii) is futility-only. Its value is optimistic (selected and gated on the same seeds) and decides nothing.
  If stage 2 runs on (ii) alone, the outcome for the fixed 11 is read as usual, and W_cu(26.10)'s evaluation on seeds
  2–3 goes to Berk with the outcome's choices.
- **CLOSED otherwise.** Stage 2 then does not run unless Berk asks for it, and stage 1's reading is the result. A stage 2
  run on Berk's word after a closed gate is a re-test after a failed test (the phase-1 note's forking-path lesson): its
  four-seed numbers are labelled "after a closed gate", printed beside, and cannot change the outcome.

**Final reading (seeds 0–3)**, only once stage 2 is complete (until then: INCOMPLETE, n of 136):
- HINT, GUARD and FLOOR on the four-seed means.
- Beside, on the same line, the seeds 2–3-alone ratio: the stage-2-only figure (D-024 rule 2).
  - Because stage 2 runs only after a gate on seeds 0–1, the four-seed ratio is optimistic given that it is read at
    all, by an amount not simulated for 11 instances; the seeds 2–3-alone ratio is the unbiased estimate.
  - If it is > 0.95 while the four-seed ratio is ≤ 0.95, the line says "present on four seeds, absent on seeds 2–3
    alone".
- Both looks are futility-only.

**Reported, not criteria:**
- **D-013 terms vs cuOpt alone on the fixed 11:**
  - better / worse counts;
  - mean P before → after and the relative change;
  - mean d with its 95 % bootstrap interval;
  - Wilcoxon p.
- **26.10's weak set W_cu(26.10).**
  - Selected on seeds 0–1, evaluated on **seeds 2–3 only** (D-013), with the ratio of means and the D-013 terms.
  - The instances that left and entered relative to the fixed 11.
  - With stage 1 only, the set is printed and not evaluated. A later evaluation needs its own record and fresh seeds,
    and cannot change this record's outcome.
  - A W_cu(26.10) with fewer than 3 instances, or whose members have both arms at P̄ = 1, is printed without a ratio.
- **vs SCIP alone** (A0, sets dev / classprobe, seeds 0–1, earlier days; cross-day as in phase 1): D-013 terms on
  SCIP's weak set among the 17. A0 does not depend on cuOpt and is not re-run.
- **26.08 → 26.10, cross-day, descriptive** (sets `c1r-ysync-ld0` / `c1r-ysync-ld0-s23`, the reading's seeds), per
  instance and in the means over the fixed 11 and the 17:
  - A6F@c1r → A6F@c1rc2610: the cross-day difference in cuOpt alone (26.08 on 10-15 / 10-16 against 26.10 now). It
    mixes the version, the environment change and day-to-day drift;
  - A9@c1r → A9@c1rc2610, likewise;
  - crashed cells are marked.
- **chromaticindex1024-7:** the time of cuOpt's first incumbent in A6F and in A9, per seed, and S_first =
  t(A9) / t(A6F) (D-018's measure; ∞ when a run has no cuOpt incumbent). On 26.08: 6.5–12.2 s alone vs ~65 s inside A9
  ([[D-018 A9 — the EA backs off the GPU beside cuOpt (contribution-gated duty cycle)]],
  [[D-027 Same-day diagnostic of cuOpt's thread count and SCIP's presence (R3) — reading rules fixed before the runs]]).
- **comp21-2idx:** cuOpt-alone failures per seed, with the exit code. A change in their count is cross-day, not a
  version effect.
- **Late and overrun cuOpt incumbents**, per arm, where the trace records them: runs with a cuOpt incumbent recorded only
  at the end, and cuOpt's time-limit overrun.
  - The notes say solution-callback publication is "now unified across solver components" and fix "several issues in
    MIP where the time limit was not respected".
  - An incumbent published only at the end raises A6F's P more than A9's.

## Outcomes and what follows — Berk decides; the defaults are stated now
**Which row applies.**
- Everything is read on the result's seeds: seeds 0–3 when stage 2 is complete and VALID, otherwise seeds 0–1.
- The first matching row in the order (e), (d), (c), (b), (a) is the outcome.
- If stage 2 is owed (gate open, stage 2 not complete), the result is stage 1's reading labelled "two seeds; stage 2
  owed", and (a) cannot apply.

| row | reading | what it means | default next step (Berk's to change) |
|---|---|---|---|
| **(e)** | stage 1 INVALID, or INCOMPLETE when the reading is due | no rule is read | the failing leg goes to Berk; missing blocks run first |
| **(d)** | GUARD fails | the mean bounded d of A9 vs A6F over the 17 is below −0.05 (development, descriptive) | as (b), with the per-instance losses listed |
| **(c)** | AT FLOOR | cuOpt 26.10 alone is near-best early on a majority of the fixed 11 | Berk is asked; nothing in v1 starts until he answers. cuOpt's weak cases are read on v1's H_cu ([[D-021 Our own external benchmark standard (ITX-1) — equal footprint inside the Spark's thermal envelope]]), not on the fixed 11 |
| **(b)** | HINT absent (the result's seeds) | the futility gate stops the line on 26.10: no hint on cuOpt's 26.08-weak set | no v1 run starts until Berk answers; he is asked the same day (question panel) with these numbers |
| **(a)** | HINT present, GUARD holds | the futility gate passes on 26.10: over the fixed 11 the ratio of mean P(120) A9 / A6F is ≤ 0.95, and the mean bounded d over the 17 is ≥ −0.05 (development, descriptive; it shows no gain) | frozen-v2 carries to prereg-v2 on 26.10 unchanged (#32); README and paper get a 26.10 addendum beside the 26.08 numbers |

- **Berk's options under (b), (c) and (d):**
  - run v1 as planned;
  - run v1 with the cuOpt-side targets reported as exploratory and the SCIP-side targets primary;
  - develop the two-way exchange first (#35: 26.10 accepts outside solutions with presolve on).
- **Work that does not depend on his answer continues:** the prereg-v2 draft, #36, #32's size.
- In every case the 26.08 result stays reported as measured, labelled with its cuOpt version.

## Box time
- **Each stage takes 4–5 hours** of window time. D-031 took 08:57–12:55 on 10-16 with fan-governor rests; its own
  estimate was 3.9–4.8 h.
- A stage may span windows by whole blocks. The stage-2 gate is read only at 68 of 68.
- The first window also needs about 30 minutes of untimed checks.
- Both local LLM servers are stopped for the length of each window, on Berk's word of 2026-10-30 (§ Why).

## Not decided here
- No re-tuning on 26.10 and no new mechanism. Two-way exchange (#35) needs its own record.
- prereg-v2, the test-set size (#32) and the checker rule (#36) stay open. This record only adds the cuOpt tolerance
  facts to #36.
- MIPfeas re-calibration against a 26.10 GAMS trace, if NVIDIA publishes one.
- No upstream post. The comp21 crash, if it recurs on 26.10, is drafted for Berk's per-post yes.

## Revisions before any run (2026-10-30, after an independent review; before the first commit)
The review was one workflow (Claude Code subagents): a methodology reviewer of this record, a code reviewer of the version
guard, and a conformance check of the reading tool.
- **Version leg:**
  - now per run, with the exact release strings;
  - read from the command line when cuOpt wrote no summary (runner stop, crash);
  - pre-releases fail.
  The guard became release-only, runs before any CUDA work, and records the version at once. A runner refusal is now a
  harness fault (void), never an arm outcome. Phase-1 job files are treated as 26.08.
- **Code fixed before the first run:** stated, and committed with this record.
- **Outcomes:** ordered (e), (d), (c), (b), (a), first match, on the result's seeds; (e) added; (c) made consistent;
  (b)–(d) no longer stop v1 by default — Berk is asked.
- **Environment:** "only cuOpt changes" replaced. The full freeze diff is listed, and the "unchanged partners" leg added.
- **FLOOR:** redefined as at least 6 of the fixed 11 below 0.10 (the old mean-below-0.10 could not fire while
  cryptanalysiskb128n5obj16 sits at P = 1); it selects (c).
- **Stage-2 gate (ii)** on 26.10's own weak set added, futility-only. The selection-check wording corrected; a stage 2
  after a closed gate is labelled and cannot change the outcome.
- **Wording:** claims that read as a version effect or a gain were rephrased as cross-day / descriptive.
- **Run table:** the reference re-scoring rule and the stage-1 JSON comparison added. Late and overrun incumbents
  reported. V5 / V7 do not gate.
- **Box time:** 4–5 h per stage, and a stage may span windows.

## Result (2026-10-31, read by `tools/d034_report.py --revision 01fbec8 --due`; `logs/d034-final.json`)
**§ Outcomes (a): the futility gate passes on cuOpt 26.10.** This is development data, descriptive, and shows no gain by
itself.

| | stage 1 (seeds 0–1) | final (seeds 0–3) | seeds 2–3 alone |
|---|---|---|---|
| VALIDITY | VALID 68 / 68 | VALID 136 / 136, partner values the same in both stages | VALID 68 / 68 |
| HINT (fixed 11, A9 / A6F, ≤ 0.95) | present 0.889 (0.421 / 0.474) | **present 0.835** (0.409 / 0.489) | present 0.784 |
| GUARD (the 17, ≥ −0.05) | +0.085 | **+0.095** | +0.125 |
| FLOOR (≥ 6 of 11 below 0.10) | 1 of 11 | 0 of 11 | not at floor |

**The runs.**
- Stage 1 ran 10-30 16:23–19:23. The stage-2 gate opened at 20:44 by (i) and (ii); stage 2 ran 10-30 20:44–22:44 and
  10-31 07:15–08:06.
- 136 runs completed: 0 failed, 0 void, no thermal skips.
- 4 runs carry their version on the command line only: neos-960392's A9 runs, where the runner stopped cuOpt.
- The stage-1 JSON comparison matches: every run's id and P(120) are unchanged on the final build.

**Reported, not criteria (four seeds):**
- **vs cuOpt alone** (same window, equal footprint), the fixed 11:
  - 7 better / 4 worse;
  - mean P 0.489 → 0.409 (−17 %);
  - d +0.207 [+0.011, +0.412];
  - Wilcoxon p 0.12.
  - The losses are cryptanalysiskb128n5obj16 (A6F 0.884 vs A9 1.000: cuOpt alone now finds solutions, A9 none),
    neos-2746589-doon (0.387 vs 0.510), neos-4763324-toguru (0.175 vs 0.222) and comp21-2idx (0.295 vs 0.311).
  - The largest gains are neos-960392 (0.146 → 0.023), ca (0.545 → 0.197), crna (0.584 → 0.286) and item_placement
    (0.438 → 0.260).
- **26.10's weak set** {ca, cryptanalysiskb128n5obj16, loue, rail01}, evaluated on seeds 2–3: ratio 0.881; 2 better /
  1 worse.
- **vs SCIP alone** (cross-day): 14 of 15 better, 0 worse; 0.889 → 0.306 (−66 %); p 0.0001.
- **26.08 → 26.10, cross-day:**
  - cuOpt alone: fixed 11 0.690 → 0.489, the 17 0.476 → 0.339;
  - A9: fixed 11 0.550 → 0.409, the 17 0.410 → 0.284;
  - the four-seed hint moves from 0.798 to 0.835. The 26.08 values re-score to D-031's published 0.798 / +0.045.
- **chromaticindex1024-7:**
  - cuOpt's first incumbent comes at 0.41 s alone and 0.66–0.68 s inside A9 (S_first 1.58–1.67); on 26.08 it was
    7.9–12.2 s vs ~65 s;
  - P 0.003 vs 0.006, so phase 1's known loss is gone.
- **comp21-2idx:** cuOpt alone completed all 4 seeds. On 26.08 it crashed on 3 of 4.
- **Late cuOpt incumbents:** 0 of 136 runs. cuOpt's time-limit overrun: median 0.13 s.

**Default next step (Berk's to change):** frozen-v2 carries to prereg-v2 on 26.10 unchanged (#32). README and paper get
a 26.10 addendum beside the 26.08 numbers, in the private repository until the bulk update.
