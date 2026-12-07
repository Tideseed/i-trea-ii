"""Job files (JSONL, one run per line) for every phase of D-002: the two-stage screening pass, E1 and E4 on the tuning
set, and the confirmatory E2/E3 blocks on the test set. The pool (`itrea.experiments.pool`) runs them.

A job line has the fields
    instance, set, name, arm, seed, budget, config, overrides, stratum, split, block
and, where an arm needs them, `emphasis` (A0*), `ablation` (a named A3 ablation, configs/ablations/<name>.yaml) and
`variant` (E4: one label per candidate configuration). Instance paths are repository-relative. Output is
deterministic: the same inputs give byte-identical files (sorted inputs, fixed key order, no clock, no salted hash),
so a job file can be regenerated and diffed.

Seeds are disjoint by phase (D-002 §3): screening 900 / 901, tuning 0–99, confirmatory 1000 / 1001; the screening
seeds are never reused in a confirmatory arm (that would replay the SCIP path that selected the instance).

Stage 2 is derived from the run table itself (`screen2 --runs datasets/runs.parquet` → `hardset.stage2_needed`, the
one implementation of the rule); a hand-made stage-1 table (`--results`) must carry `name`, `p300` and `feasible`
for every row and a P for every feasible row, or it is refused (no fail-open selection).

`is_toy` / `is_candidate` classify a job's instance for the runners: a toy lies outside data/ (symbolic links into
optopt's checkout included) and is not named like a screening candidate; only toys get the smoke exemptions.

    python -m itrea.experiments.make_jobs screen1 --out jobs/screen1.jsonl
    python -m itrea.experiments.make_jobs screen2 --runs datasets/runs.parquet --out jobs/screen2.jsonl
    python -m itrea.experiments.make_jobs e1 --pool datasets/hard_pool.csv --out jobs/e1.jsonl
    python -m itrea.experiments.make_jobs e4 --pool datasets/hard_pool.csv --configs configs/e4/*.yaml --out jobs/e4.jsonl
    python -m itrea.experiments.make_jobs confirm --pool datasets/hard_pool.csv --config configs/frozen-e2.yaml \
        --emphasis <tuned> --out jobs/e2.jsonl
    python -m itrea.experiments.make_jobs smoke --instance /tmp/toy.mps --arms A0,A1 --out /tmp/smoke.jsonl
    python -m itrea.experiments.make_jobs backoff0 --out jobs/dev-backoff0.jsonl
    python -m itrea.experiments.make_jobs backoff1 --seeds 0 --out jobs/dev-backoff1-s0.jsonl   (and --seeds 1)
    python -m itrea.experiments.make_jobs backoff2 --harness ext --out jobs/backoff2.jsonl   (D-023 amended: 66 runs)
    python -m itrea.experiments.make_jobs itx-r13f --instances a,b|all --out jobs/itx-r13f.jsonl   (D-022 follow-up)
    python -m itrea.experiments.make_jobs mipfeas-cal [--out jobs/mipfeas-cal-26.08.jsonl]
    python -m itrea.experiments.make_jobs itx-m1 | itx-m2 | itx-m3 | itx-m4 | itx-m5 | itx-r13   [--out jobs/itx-<k>.jsonl]
    python -m itrea.experiments.make_jobs itx-m6 | itx-m6a                                [--out jobs/itx-<k>.jsonl]
    python -m itrea.experiments.make_jobs itx-a0 [--select all|d024|stage1] [--instances a,b] --out NEW [--force]
        (D-035 strata: 230 / 71 / 15 runs; 26.08: 230 / 81 / 25 = the committed jobs/itx-a0.jsonl and its 81-line subset itx-a0-81.jsonl,
         the only part that ran (10-13/14); the writer never overwrites without --force; --instances writes only the named ones, e.g. A0's
         missing map16715-04)
    python -m itrea.experiments.make_jobs itx-v1 --tier T1 [--cuopt 26.10] --out FILE
    python -m itrea.experiments.make_jobs r1-bsync --control r13x|boY [--variant bsync|bnice|ysync] [--set S] [--out F]
    python -m itrea.experiments.make_jobs r2-ld --base bsync|boY-bsync --nice 10|0 | --ea-cpu X  [--set S] [--out F]
    python -m itrea.experiments.make_jobs r2-ld --base r13x|boY                                   [--set S] [--out F]
    python -m itrea.experiments.make_jobs r3-diag [--out jobs/r3-diag.jsonl]          (C1 diagnosis R3: 22 runs)
    python -m itrea.experiments.make_jobs c1r-rerun --a9 ld0|ysync-ld0 [--set S] [--out F]  (D-030: 68 runs)
    python -m itrea.experiments.make_jobs c1r-rerun --a9 ysync-ld0 --cuopt 26.10 [--seeds 0,1]  (D-034: 68 runs)

`backoff0` writes D-018's stage-0 calibration of A9's GPU back-off (development, D-010): seed 2, 120 s,
chromaticindex1024-7, sing44 and comp21-2idx x {A6, A9@bo0, A9@bof50, A9@bof25, A9@bof12}, ca__Scenario400_reserves_1
and glass4 x A9@bo0, and sing44 x A2 (SCIP || cuOpt, zero EA duty: rule (b)'s same-day reference, D-018 amendment) =
18 runs, one block per instance (the pool interleaves a block's arms in Williams order). The A9 variants run the
configuration files configs/itrea2-dev-rc-3way-<variant>.yaml (the runner adds exchange.from_cuopt); A6 and A2 run no
EA (config null). Instance paths come from datasets/dev_set.csv and datasets/classprobe_set.csv.

`backoff2` writes D-023's test (A9 back-off, phase Y only), as amended on 2026-10-13 before any run (D-024 rule 5): the
11 instances of `analysis.backoff.STAGE1Y` (the nine of its outcome rules — where phase Y slept in D-018 stage 1, M3's
four, toguru, sing44 — and the floor instances krka and fhnw, where it slept too) x seeds x {A9@boY, A9@bo1s, A6F},
120 s, set `backoff2`, one block per instance x seed (33 runs per seed, 66 for seeds 0-1; jobs/backoff2.jsonl);
`--instances stage1` writes D-018 stage 1's 14 (D-023 as first written: 84), `--instances a,b` named development
instances (`backoff-report --stage 1y` reads only the 11 and names any other). `--harness` is required and is D-022's
outcome, carried by both A9 arms: `ext` (R13 + R14 adopted — D-022's verdict of 2026-10-13) or `r13-off` (rejected: the
ext harness with cuOpt's default gaps and its thread variables kept); A6F runs under `ext` either way (D-021 R13: gaps 0
for every cuOpt process; R6: A6F is our cuOpt alone; D-022's reject clause covers only A9's rows).

`r1-bsync` and `r2-ld` write the targeted tests (D-024) of R1 and R2 of the C1 diagnosis (vault `30-results/2026-10-14
C1 diagnosis and improvement candidates.md`, §5) as D-025 and D-026 fix them: split dev, 120 s, the ext harness, one
block per instance x seed, the two arms' order alternated over each instance's seeds (job field `position`: the control
first at even seeds, the treatment first at odd ones). The control is the same-day development default re-run with its
existing configuration file and harness under a label of this set (`A9@r1ctl`, `A9@r2ctl`), so its run HASH equals the
earlier runs' (the same job) while its run id is new; the treatment is that control's configuration plus the one change.
`r1-bsync` (D-025): ca__Scenario400_reserves_1, sing44, neos-960392, item_placement_9903, comp21-2idx x seeds 0-1 x
{A9@<variant>, A9@r1ctl} = 20 runs, set `r1-<variant>`, jobs/r1-<variant>.jsonl; `--control` is D-023's verdict — `r13x`
(the control runs configs/itrea2-dev-rc-3way.yaml, A9@r13x's configuration; the treatment A9@<variant> runs
`-3way-<variant>.yaml`) or `boY` (the control runs `-3way-boY.yaml`; the treatment A9@boY-<variant> runs
`-3way-boY-<variant>.yaml`); `--variant` bsync (R1) or a pre-stated fallback, bnice ((a): the host reniced +10 relative
to the LP worker right after its spawn, no context flag) or ysync ((b): CU_CTX_SCHED_YIELD); a fallback's control label
is `r1ctl-<variant>`. `r2-ld` (D-026): {A9@r2ld, A9@r2ctl} x item_placement_9903 and sing44 at seeds 0-3 +
ca__Scenario400_reserves_1, glass4 and neos-3656078-kumeu at seeds 0-1 = 28 runs, set `r2-ld`, jobs/r2-ld.jsonl;
`--base` is A9's default after D-025's verdict — bsync / boY-bsync (R1 adopted: the control runs `-3way-[boY-]bsync.yaml`,
the treatment adds the LP decode gated after the EA's LP worker, `-ld` at nice 10 or `-ld0` at nice 0 by D-026's rule;
`--nice` or `--ea-cpu` (D-025's measured EA self-CPU per wall-second on item_placement_9903: < 0.5 -> 10, else 0) is
REQUIRED: no default before that measurement) or r13x / boY (R1 not adopted: the pre-written fallback `-ld0` / `-boY-ld0`
at nice 0 against the development default). A base on a D-025 fallback (bnice, ysync) has no `-ld` file yet: it is
written after D-025's verdict. No job file of these sets is committed before the verdict it depends on (D-023 for R1,
D-025 for R2); `--set` names a rerun's own set (a rerun under the same set would be skipped as done by the pool).

`itx-r13f` writes D-022's INCONCLUSIVE follow-up (its clarification of 2026-10-12): the instances the seeds 0-1 report
names (`--instances a,b` or `all`) x seeds 2-3 x the same three arms and harnesses as `itx-r13`, 120 s, set `itx-r13f`.

`mipfeas-cal` writes D-020's calibration of the MIPfeas harness against GAMS's published cuOpt 26.08 GB10 row: the 30
sampled MIPLIB 2017 instances (`itrea.analysis.mipfeas.STRATA`, in D-020's order) x arm A6m (cuOpt as GAMS ran it),
seed 0, 600 s, set `mipfeas`, one block per instance, stratum = D-020's stratum index "0"–"5", instance paths
data/miplib/inst/<name>.mps.gz (each checked on disk). Split `dev`: development (D-010), never `test` — so no frozen
configuration is asked for and the pool's --gpu-mem-gb is allowed (D-020: --gpu-mem-gb 36 --cuopt-mem-gb 24, under
--layout full); 29 of the 30 are screening candidates, so the pool needs `prereg-v1` as an ancestor of HEAD. D-021
replaced this calibration by M4's (A6F at A9's footprint); the A6m file is no longer in jobs/, its writer stays.

`itx-*` write D-021's (ITX-1) phase-1 job files, all split `dev`, seed 0 unless stated, the A9 jobs on
`configs/itrea2-dev-rc-3way.yaml` (the A9 development default), every GPU arm on the GPU lane g0 (F), a job-level
`harness` on every job: `itx-m1` (`jobs/itx-m1.jsonl`, set itx-m1: fhnw-binpack4-48, glass4,
radiationm18-12-05 x {A9@m1, A6F@m1, A2F@m1} under the ext harness + A6F@m1env with the thread variables kept, 120 s;
12 runs), `itx-m2` (itx-m2: comp21-2idx, neos-4763324-toguru x {A9@m2, A6F@m2} ext, 600 s, AB / BA by `position`; 4),
`itx-m3` (itx-m3: the 8 instances of R29 x A6F@m3 at cuOpt RMM 40 / host 40 GB, a cap hit recorded and not voided,
600 s; 8), `itx-m4` (set mipfeas:
D-020's 30 x A6F ext — the plain label, for `itrea mipfeas-report --arm A6F` —, 600 s, strata "0"–"5"; 30), `itx-m5`
(itx-m5: the 15 development / class-probe instances among MIPfeas's 233 x A9@m5 ext, 600 s; 15) and `itx-r13` (itx-r13:
the 17 x seeds 0–1 x {A9@r13 = ext with R13 and R14 off, A9@r13x and A6F@r13x under ext}, 120 s, one block per
instance x seed; 102). Each set's own variant keeps every run id distinct from every other set's (run ids carry no set).

D-021 phase 2 (`itx-v1`, `itx-a0`, `itx-m6`, `itx-m6a`; the instance sets from datasets/mipfeas_strata.csv): the v1
tiers T1–T5 (`itx_v1`: blocks {A9, A6F} at seed 2000, T4 the panel at 2001, T5 live A2F on the panel at 2000 in its
own blocks; the `itx1` harness, 600 s, split "ext", variant v1c<cuOpt tag>, sets itx-t1 … itx-t5 for cuOpt 26.10 —
written only once 26.10 is in, `--out` has no default), A0 on the 230 (`itx_a0`, jobs/itx-a0.jsonl: H_cu ∪ W_SCIP
unseen first by the jobs' `priority`) and M6 (`itx_m6` / `itx_m6a`, jobs/itx-m6.jsonl, jobs/itx-m6a.jsonl). D-024 (f)
(Berk 2026-10-13: "Yes, 81"): `itx-a0 --select d024` writes only the 81 (H_cu ∪ W_SCIP unseen), the v1 stage-1
instances first (priority 0: the 20-instance panel + the 5 H_cu-unseen instances where cuOpt finds no solution,
`v1_stage1_mask`; priority 1: the other 56) — jobs/itx-a0-81.jsonl, the same jobs and run ids as those 81 lines of
jobs/itx-a0.jsonl —; `--select stage1` only the 25 (D-024 (f) after "no hint"). Those counts are the 26.08 strata's;
on D-035's (October column, 2026-11-03) the same rules give 71 (priority 0: the 15-instance panel, which holds the
one H_cu-unseen instance without a cuOpt solution, supportcase19; priority 1: 56) and 15. The committed jobs files keep
the 26.08 selection they were run from, so `itx-a0` refuses to overwrite an existing file under jobs/ (its default
`--out` included) unless `--force`. `--instances a,b` keeps only the named instances of the selection (same jobs, so
the same run ids): `itx-a0 --select d024 --instances map16715-04 --out jobs/<new>.jsonl` writes the one A0 job D-035's
H_cu-unseen needs and D-024 (f)'s 81 did not run.

`r3-diag` writes R3 of `vault/30-results/2026-10-14 C1 diagnosis and improvement candidates.md` (a diagnostic, not a
lever: its validity and reading rules are D-027's, fixed before any run; `tools/d027_report.py` applies them), only the
runs a reading rule reads (D-027's amendments of 2026-10-14, before any run; D-024 rule 4: breadth no decision reads is
not run): comp21-2idx, neos-4763324-toguru, neos-2746589-doon x {A6@r3 (cuOpt alone, 3 threads on A725 1-3), A2@r3
(SCIP on X925 5 + the same 3-thread cuOpt, no EA, X925 6 idle)} + toguru, doon x A6F@r3 (cuOpt alone on F, 5 threads),
and chromaticindex1024-7 x {A6@r3, A6F@r3, A2@r3} (rule 4 of the 18:3x amendment: cuOpt's first incumbent), all under
the ext harness, seeds 0-1, 120 s, set `r3-diag`, one block per instance x seed (22 runs in 8 blocks;
jobs/r3-diag.jsonl). A6F@r3 is A6F@r13x's job (same harness, so the same run hash 82a371305f88) under the variant `r3`,
so the same-window re-run is like-for-like and its run ids never equal A6F@r13x's.

`c1r-rerun --a9 ld0|ysync-ld0` writes D-030's C1 re-read on the frozen-v2 candidate (Berk 2026-10-14: "Re-run C1 on
frozen hash"): D-022's C1 runs again — the 17 development + class-probe instances x {A9@c1r, A6F@c1r} x seeds 0-1,
120 s, the ext harness, one block per instance x seed (68 runs in 34 blocks), set `c1r-<a9>`, jobs/c1r-<a9>.jsonl.
A9@c1r runs configs/itrea2-dev-rc-3way-ld0.yaml (D-026's adopted default; run hash 341267810eed) or
-ysync-ld0.yaml (ld0 + D-029's ysync, f345de0ab936; only if D-029 adopts ysync and Berk approves the combination);
A6F@c1r is A6F@r13x's job under the label c1r (run hash 82a371305f88, new run ids; the same in both files — only one
runs). The arms alternate by seed (A6F first at even seeds), not the Williams row itx-r13 used. Read by
`tools/c1r_report.py` (`itrea c1r-report`).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import sys
from pathlib import Path

from itrea import paths
from itrea.experiments.pair import ARMS, RunError, resolve_harness, stem
from itrea.experiments.pool import FROZEN_V2_CONFIG, MASTER_SEED, canonical_arms

SCREEN_SEEDS = (900, 901)
TUNING_SEED = 0                         # tuning seeds are 0–99
CONFIRM_SEEDS = (1000, 1001)
SCREEN_BUDGET = 300.0
P_STAGE2 = 0.05                          # stage 2 only for stage-1 P(300) >= 0.05 or no solution (D-002 §1)
E4_MAX_CONFIGS, E4_MAX_INSTANCES, E4_MAX_BUDGET = 12, 16, 120.0
A3R_INSTANCES = 8                        # the live uncoupled-portfolio arm: 8 test instances x 2 seeds (D-002 v3)
# D-002 v3 / D-007: primary A3 vs A0 and A5; secondaries A2, A1, A0*; mechanism A5x0. A3r on a subset, A6 one seed.
CONFIRM_ARMS = ("A0", "A0star", "A1", "A2", "A3", "A5", "A5x0")
EXPLORATORY_ARMS = ("A4", "A5y0")
MIPLIB_EXCLUDE = ("supportcase22",)      # open; E5 only
PGLIB_FAMILIES = ("ca", "rts_gmlc")      # ferc is exploratory only
ML4CO_IP = tuple([f"valid/item_placement_{i}" for i in range(9900, 9925)] +
                 [f"train/item_placement_{i}" for i in range(35)])
FIELDS = ("instance", "set", "name", "arm", "seed", "budget", "config", "overrides", "stratum", "split", "block")
# D-018 stage 0 (A9 GPU back-off calibration)
BACKOFF0_SET, BACKOFF0_SEED, BACKOFF0_BUDGET = "backoff0", 2, 120.0
BACKOFF0_DUTY_INSTANCES = ("chromaticindex1024-7", "sing44", "comp21-2idx")
BACKOFF0_LEAD_INSTANCES = ("ca__Scenario400_reserves_1", "glass4")
BACKOFF0_VARIANTS = ("bo0", "bof50", "bof25", "bof12")
BACKOFF0_A2_INSTANCES = ("sing44",)      # rule (b)'s zero-duty reference (D-018 amendment, 2026-10-09)
BACKOFF_BASE = "configs/itrea2-dev-rc-3way"
# D-018 stage 1 (A9@bo0 shadow vs A9@bo1 active, same-day A6 in every block; two windows: seed 0, then seed 1)
BACKOFF1_SET, BACKOFF1_BUDGET = "backoff1", 120.0
BACKOFF1_VARIANTS = ("bo1s", "bo1")        # control bo1s = bo1's values in shadow mode (M6 reads its would-be timeline)
# D-023 (phase Y only): A9@boY (active, ladder disabled) vs A9@bo1s (shadow control) + same-day A6F, under D-022's
# harness outcome — `ext` if D-022 adopts R13 + R14, else `r13-off` (ext with cuOpt's default gaps and thread variables)
BACKOFF2_SET, BACKOFF2_BUDGET = "backoff2", 120.0
BACKOFF2_VARIANTS = ("boY", "bo1s")
BACKOFF2_A6 = "A6F"                         # cuOpt alone at A9's footprint (D-021); it needs a harness
BACKOFF2_HARNESS = ("ext", "r13-off")      # -> ITX_EXT / ITX_R13_CONTROL for the two A9 arms (`backoff2`); A6F: ext
BACKOFF2_AMENDED = "amended"               # D-023's amendment of 2026-10-13: analysis.backoff.STAGE1Y (11 instances)
# D-022's INCONCLUSIVE follow-up (clarification 2026-10-12): seeds 2-3 of the named instances, its own set
ITX_R13F_SET, ITX_R13F_SEEDS = "itx-r13f", (2, 3)
INSTANCE_TABLES = ("datasets/dev_set.csv", "datasets/classprobe_set.csv")
# D-020: the MIPfeas harness's calibration (arm A6m on D-020's 30-instance sample)
MIPFEAS_SET, MIPFEAS_ARM, MIPFEAS_SEED, MIPFEAS_BUDGET = "mipfeas", "A6m", 0, 600.0
MIPFEAS_CAL_OUT = "jobs/mipfeas-cal-26.08.jsonl"
# D-021 (ITX-1) phase 1: the measurements before C1 (M1 smoke, M2 soak, M3 memory probe, M4 calibration, M5 A9
# preview) and the R13 + R14 development test. Every set's labels carry a variant of its own (m1, m2, …), so no run id
# of one set equals one of another set or of an earlier set; M4 keeps the plain label A6F (`mipfeas-report --arm A6F`)
ITX_SEED = 0
ITX_A9_CONFIG = "configs/itrea2-dev-rc-3way.yaml"   # the A9 development default until phase 1 closed (D-015 / D-018); kept so
# the committed job files of D-021 / D-022 / C1 stay their writers' output. Since 2026-10-16 (C1 go, Berk) A9's configuration
# is configs/frozen-v2.yaml (= -3way-ysync-ld0: D-026 lp_decode + D-029 yield); new A9 jobs use FROZEN_V2_CONFIG.
ITX_EXT = "ext"                                      # pair.HARNESS_PRESETS: gaps 0, env unset, RMM / host 24, CUDA cache
ITX_ENV_KEPT = {"preset": "ext", "cuopt_env_unset": False}     # M1's env-only contrast (R14)
ITX_M3_HARNESS = {"preset": "ext", "cuopt_rmm_gb": 40.0, "cuopt_host_gb": 40.0,  # uncensored memory probe (R29):
                  "cuopt_memory_void": False}                                     # a cap hit is recorded, not voided
ITX_R13_CONTROL = {"preset": "ext", "cuopt_gap_zero": False, "cuopt_env_unset": False}   # R13 + R14 off, R15 / R29 on
# M1: fast development instances with continuous variables, one of them an easy one cuOpt proves quickly
ITX_M1_INSTANCES = ("fhnw-binpack4-48", "glass4", "radiationm18-12-05")
ITX_M2_INSTANCES = ("comp21-2idx", "neos-4763324-toguru")
# R29: the 8 instances whose RSS exceeded 14.4 GiB in GAMS's cuOpt run
ITX_M3_INSTANCES = ("eilA101-2", "irp", "nw04", "proteindesign121hz512p9", "proteindesign122trx11p8",
                    "snp-02-004-104", "square47", "supportcase6")
ITX_OUT = {k: f"jobs/itx-{k}.jsonl" for k in ("m1", "m2", "m3", "m4", "m5", "r13", "a0", "m6", "m6a")}
# D-021 phase 2: the v1 external runs (tiers T1-T5 on cuOpt 26.10, A0) and M6 (the A0 window's lanes)
EXT_SPLIT = "ext"                                    # pool.EXT_SPLIT: A9's external jobs need prereg-v2 (R33)
ITX_V1_SEED, ITX_PANEL_SEED, ITX_V1_BUDGET = 2000, 2001, 600.0     # R30, R11
WCU_SET, WCU_SEED, WCU_BUDGET, WCU_VARIANT = "w-cuopt", 902, 300.0, "wcu"
REF_SET, REF_SEED, REF_BUDGET, REF_VARIANT = "ref-topup", 903, 3600.0, "ref"   # D-039: PGLib reference top-up
PA_BUDGET, PA_VARIANT, PA_HARNESS = 300.0, "pa", "ext"   # D-036 § 3-4: part A, T = 300 s, ext (gaps 0, RMM 24, no R12)   # D-036 § 3 / D-021 part A: W_cuOpt labels
ITX_V1_HARNESS = "itx1"                              # pair.HARNESS_PRESETS: ext + R12's stop + cuOpt killed at the end
ITX_A9_FROZEN = FROZEN_V2_CONFIG                     # A9's v1 configuration: the C1 freeze, registered with prereg-v2
ITX_CUOPT = "26.10"                                  # v1's cuOpt (D-019); another version gets its own set and variant
ITX_TIERS = ("T1", "T2", "T3", "T4", "T5")
ITX_A0_SET, ITX_A0_VARIANT = "itx-a0", "v1"
ITX_A0_SELECT = {"all": "jobs/itx-a0.jsonl", "d024": "jobs/itx-a0-81.jsonl", "stage1": "jobs/itx-a0-25.jsonl"}
# M6: SCIP's node throughput alone vs beside 3 busy lanes on 3 development instances x 60 s (the fastest-node ones
# that SCIP does not solve in 120 s: 1,251 / 897 / 575 nodes/s in the development A0 runs), inside 30+ min of 4 busy
# lanes (the other 14 development / class-probe instances x 600 s)
ITX_M6_MEASURED = ("neos-2657525-crna", "fhnw-binpack4-48", "glass4")
ITX_M6_BUDGET, ITX_M6_LOAD_BUDGET, ITX_M6_LOADS_FIRST = 60.0, 600.0, 3
# R1 / R2 of the C1 diagnosis (vault 30-results/2026-10-14 C1 diagnosis and improvement candidates.md, §5): targeted
# tests (D-024) of the EA's blocking sync (R1, D-025) and of the LP decode inside A9 after the EA's LP worker (R2,
# D-026). The control is the same-day development default re-run with its existing configuration and harness under
# this set's own label, so its run hash equals the earlier runs' and its run id is new. A treatment is that control's
# configuration plus one change (`<base>-<variant>.yaml`).
R1_SET_PREFIX, R1_BUDGET, R1_SEEDS = "r1-", 120.0, (0, 1)
R1_INSTANCES = ("ca__Scenario400_reserves_1", "sing44", "neos-960392", "item_placement_9903", "comp21-2idx")
R1_VARIANTS = ("bsync", "bnice", "ysync")       # the treatment and D-025's pre-stated fallbacks (a) renice, (b) yield
R1_CONTROL = "r1ctl"                            # D-025's control label (fallback sets: r1ctl-<variant>)
R1_CONTROLS = {"r13x": (ITX_A9_CONFIG, ""),                                # (control config, treatment prefix)
               "boY": (f"{BACKOFF_BASE}-boY.yaml", "boY-")}
R2_SET, R2_BUDGET = "r2-ld", 120.0
R2_TREATMENT, R2_CONTROL = "r2ld", "r2ctl"      # D-026's labels
R2_HINT_INSTANCES, R2_HINT_SEEDS = ("item_placement_9903", "sing44"), (0, 1, 2, 3)
R2_GUARD_INSTANCES, R2_GUARD_SEEDS = ("ca__Scenario400_reserves_1", "glass4", "neos-3656078-kumeu"), (0, 1)
R2_NICE = (10, 0)                               # D-026's rule: 10 if D-025's item EA self-CPU per wall-second < 0.5
R2_NICE_THRESHOLD = 0.5
# R2's base = A9's development default after D-025's verdict: R1 adopted (bsync, on r13x or on boY) or not (r13x / boY:
# the pre-written fallback, the decoder at nice 0 beside the spinning host): (control config, treatment stem prefix)
R2_BASES = {"bsync": (f"{BACKOFF_BASE}-bsync.yaml", "bsync-"),
            "boY-bsync": (f"{BACKOFF_BASE}-boY-bsync.yaml", "boY-bsync-"),
            "r13x": (ITX_A9_CONFIG, ""), "boY": (f"{BACKOFF_BASE}-boY.yaml", "boY-")}
# R3 (vault/30-results/2026-10-14 C1 diagnosis and improvement candidates.md §5 R3): the same-window diagnostic of
# cuOpt's thread count (A6 = 3 threads on A725 1-3 vs A6F = 5 on F) and of SCIP beside cuOpt (A2 = SCIP on X925 5 +
# the same 3-thread cuOpt, core 6 idle), all under the ext harness. Variant `r3` on every arm: A6F@r3 is A6F@r13x's
# job (the same harness, so the same run hash 82a371305f88) under another label, so its run ids never equal
# A6F@r13x's (run ids carry no set)
R3_SET, R3_VARIANT, R3_BUDGET, R3_SEEDS = "r3-diag", "r3", 120.0, (0, 1)
# Only the runs a reading rule reads (D-027's amendments of 2026-10-14, before any run; D-024 rule 4): A6 on the three
# (rules 1 and 3 on toguru / doon, rule 2's precondition on comp21), A2 on the three (rules 2 and 3), A6F on toguru and
# doon (rule 1's consequence); chromaticindex1024-7 x all three arms (rule 4, the 18:3x amendment: cuOpt's first
# incumbent alone on F, alone on the 3-thread lane, beside SCIP). sing44, item_placement_9903, ca and A6F on comp21 fed
# no rule and are not run.
R3_CHROMATIC = "chromaticindex1024-7"                                                       # rule 4
R3_INSTANCES = ("comp21-2idx", "neos-4763324-toguru", "neos-2746589-doon", R3_CHROMATIC)   # x A6
R3_A6F_INSTANCES = ("neos-4763324-toguru", "neos-2746589-doon", R3_CHROMATIC)              # x A6F as well
R3_A2_INSTANCES = ("comp21-2idx", "neos-4763324-toguru", "neos-2746589-doon", R3_CHROMATIC)  # x A2 as well
R3_OUT = "jobs/r3-diag.jsonl"
# D-030: the C1 re-read on the frozen-v2 candidate (D-026 ADOPT; Berk 2026-10-14, D-025's open question 1: "Re-run C1
# on frozen hash"): D-022's C1 runs — the A9@r13x / A6F@r13x rows of jobs/itx-r13.jsonl + itx-r13b.jsonl: the 17
# development + class-probe instances x {A9, A6F} x seeds 0-1, 120 s, harness ext = 68 runs — again, in one set
# `c1r-<a9>` under the labels A9@c1r / A6F@c1r (new run ids). A9 runs the candidate's file; A6F is A6F@r13x's job
# (the same run hash) under the new label. The run hashes are pinned: the writer refuses a job whose run hash moved.
C1R_SET_PREFIX, C1R_VARIANT, C1R_BUDGET, C1R_SEEDS = "c1r-", "c1r", 120.0, (0, 1)
C1R_A9 = {"ld0": (f"{BACKOFF_BASE}-ld0.yaml", "341267810eed"),               # D-026's adopted default (EA a05af2c732dc)
          "ysync-ld0": (f"{BACKOFF_BASE}-ysync-ld0.yaml", "f345de0ab936")}   # ld0 + D-029's ysync (EA 835c7c5a249c)
C1R_A6F_HASH = "82a371305f88"                   # A6F@r13x's run hash under ext (and A6F@r3's)
OPTIONAL =("emphasis", "ablation", "variant", "harness", "position", "priority", "cuopt")
# `cuopt` (YY.MM): the cuOpt version a job must run on. The pool refuses to start when the interpreter that runs cuOpt
# has another version installed, and cuopt_run checks it again (--expect-cuopt). Not hashed: the version lives in the
# variant (`cuopt_tag`), as run ids carry no installed version (D-034).


class JobError(ValueError):
    pass


# ----------------------------------------------------------------------------------------------------- one job
def job(instance: str, set_: str, arm: str, seed: int, budget: float, *, name: str | None = None,
        config: str | None = None, overrides: dict | None = None, stratum: str | None = None, split: str = "smoke",
        block: str | None = None, **extra) -> dict:
    if arm not in ARMS:
        raise JobError(f"unknown arm {arm!r}")
    name = name or stem(instance)
    d = dict(instance=str(instance), set=set_, name=name, arm=arm, seed=int(seed), budget=float(budget),
             config=config, overrides=dict(overrides or {}), stratum=stratum, split=split,
             block=block or f"{name}__s{int(seed)}")
    for k in OPTIONAL:
        if extra.get(k) is not None:
            d[k] = extra[k]
    unknown = set(extra) - set(OPTIONAL)
    if unknown:
        raise JobError(f"unknown job fields {sorted(unknown)}")
    try:
        resolve_harness(d.get("harness"))
    except RunError as e:
        raise JobError(str(e)) from None
    return d


def _refuse_committed_overwrite(path: str | os.PathLike, force: bool) -> None:
    """JobError if `path` is an existing file under the repository's jobs/ and not `force`: a committed job file
    records what was run (D-035: `itx-a0`'s defaults would rewrite D-021's 26.08 A0 files from the new strata)."""
    p = Path(path).resolve()
    jobs_dir = (paths.ROOT / "jobs").resolve()
    if not force and p.exists() and jobs_dir in p.parents:
        raise JobError(f"{path} exists and is a job file under jobs/ (it records what was run): not overwritten — "
                       f"give a new --out, or --force to replace it")


def write_jobs(jobs: list[dict], path: str | os.PathLike) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.tmp")
    tmp.write_text("".join(json.dumps(j) + "\n" for j in jobs))
    os.replace(tmp, p)
    return p


def _sorted(jobs: list[dict]) -> list[dict]:
    """Stable file order: by set, block, then the canonical arm order (the pool reorders by its design anyway)."""
    order = {a: i for i, a in enumerate(canonical_arms({_label(j) for j in jobs}))}
    return sorted(jobs, key=lambda j: (j["set"], j["block"], order[_label(j)]))


def _label(j: dict) -> str:
    return j["arm"] + (f"~{j['ablation']}" if j.get("ablation") else "") + (f"@{j['variant']}" if j.get("variant")
                                                                          else "")


# -------------------------------------------------------------------------------------------------- candidates
def _rel(f: Path) -> str:
    """Repository-relative path WITHOUT resolving symbolic links (data/ holds links into optopt's checkout, and the
    job files must say data/miplib/inst/x.mps.gz, not the link target)."""
    try:
        return str(Path(f).relative_to(paths.ROOT))
    except ValueError:
        return paths.relative(f)


def miplib_infeasible(solu: Path) -> set[str]:
    out = set()
    if solu.exists():
        for line in solu.read_text().splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] == "=inf=":
                out.add(parts[1])
    return out


def candidates(data: Path | None = None) -> list[dict]:
    """The screening candidates of D-002 §2 that are on disk: MIPLIB 2017 benchmark minus the `=inf=` instances and
    supportcase22; PGLib-UC `ca` and `rts_gmlc`; ML4CO item placement valid 9900–9924 and train 0–34.
    Rows: {instance (repository-relative), name, family, stratum}."""
    data = Path(data or paths.DATA)
    rows = []
    inst = data / "miplib" / "inst"
    infeasible = miplib_infeasible(data / "miplib" / "solu.txt")
    for f in sorted(inst.glob("*.mps.gz")) if inst.is_dir() else []:
        n = stem(f.name)
        if n in infeasible or n in MIPLIB_EXCLUDE:
            continue
        rows.append(dict(instance=_rel(f), name=n, family=miplib_family(n), stratum="miplib"))
    mps = data / "pglib_uc" / "mps"
    for f in sorted(mps.glob("*.mps.gz")) if mps.is_dir() else []:
        fam = f.name.split("__")[0]
        if fam in PGLIB_FAMILIES:
            rows.append(dict(instance=_rel(f), name=stem(f.name), family=fam, stratum="pglib_uc"))
    ip = data / "ml4co" / "instances" / "1_item_placement"
    for rel in ML4CO_IP:
        f = ip / f"{rel}.mps.gz"
        if f.exists():
            rows.append(dict(instance=_rel(f), name=stem(f.name), family="ml4co_ip", stratum="ml4co_ip"))
    return rows


def candidate_names(data: Path | None = None) -> set[str]:
    return {c["name"] for c in candidates(data)}


def data_roots(data: Path | None = None) -> set[Path]:
    """data/ and the real directories behind its entries (data/miplib, data/ml4co, data/pglib_uc are symbolic links
    into optopt's checkout, so a resolved instance path is never under data/ itself)."""
    d = Path(data or paths.DATA)
    roots = {d.absolute()}
    try:
        roots.add(d.resolve())
        if d.is_dir():
            for c in d.iterdir():
                try:
                    roots.add(c.resolve())
                except OSError:
                    continue
    except OSError:
        pass
    return roots


def is_candidate(job: dict, names: set[str] | None = None) -> bool:
    """The job's instance is a D-002 §2 screening candidate (by name: the file stem or the job's `name`)."""
    names = candidate_names() if names is None else names
    keys = {stem(str(job["instance"]))}
    if job.get("name"):
        keys.add(str(job["name"]))
    return bool(keys & names)


def is_toy(job: dict, names: set[str] | None = None, roots: set[Path] | None = None) -> bool:
    """A toy instance: outside data/ (absolute or resolved through symbolic links) and not named like a screening
    candidate. Only toys may use the smoke exemptions (no lease, no systemd scopes, no prereg-v1)."""
    p = Path(paths.resolve(job["instance"]))
    forms = {p.absolute()}
    try:
        forms.add(p.resolve())
    except OSError:
        pass
    roots = data_roots() if roots is None else roots
    if any(f == r or f.is_relative_to(r) for f in forms for r in roots):
        return False
    return not is_candidate(job, names)


def miplib_family(name: str) -> str:
    """Family prefix for the group split (D-002 §2): `neos-*`, `supportcase*`, `comp*`, … — the leading run of letters
    (with `neos` normalised so `neos-123-abc` and `neos859080` are one family)."""
    m = re.match(r"[A-Za-z]+", name)
    fam = (m.group(0) if m else name).lower()
    return "neos" if fam.startswith("neos") else fam


# ---------------------------------------------------------------------------------------------------- screening
def screening_stage1(cands: list[dict], budget: float = SCREEN_BUDGET, seed: int = SCREEN_SEEDS[0],
                     set_: str = "screen1") -> list[dict]:
    """Every candidate with seed 900, arm SCREEN (SCIP default, plugin inert)."""
    return _sorted([job(c["instance"], set_, "SCREEN", seed, budget, name=c["name"], stratum=c.get("stratum"),
                        split="screen") for c in sorted(cands, key=lambda c: c["name"])])


def _truthy(v) -> bool:
    if isinstance(v, bool):
        return v
    return str(v).strip().lower() in ("1", "true", "yes", "y", "t")


def _float_or_none(v) -> float | None:
    if v is None:
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    if s == "" or s.lower() in ("nan", "none", "null", "na"):
        return None
    return float(s)


def read_rows(path: str | os.PathLike) -> list[dict]:
    """CSV (header row) or JSONL rows."""
    p = Path(path)
    if p.suffix in (".jsonl", ".json"):
        return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]
    with open(p, newline="") as f:
        return list(csv.DictReader(f))


def stage2_selected(results: list[dict], p_min: float = P_STAGE2) -> list[str]:
    """Names that get the second screening seed: stage-1 P(300) >= p_min, or no feasible solution found.
    Every row needs `name` (or `instance`), `p300` and `feasible`; p300 may be blank only for an infeasible row.
    Anything else raises JobError (a malformed table must not select every instance)."""
    if not results:
        raise JobError("stage-1 table is empty")
    out = []
    for i, r in enumerate(results, 1):
        missing = [k for k in ("p300", "feasible") if k not in r]
        if missing:
            raise JobError(f"stage-1 table row {i} lacks {missing} (needs name, p300, feasible)")
        name = r.get("name") or (stem(r["instance"]) if r.get("instance") else None)
        if not name:
            raise JobError(f"stage-1 table row {i} has no name")
        feas = _truthy(r["feasible"])
        try:
            p = _float_or_none(r["p300"])
        except ValueError:
            raise JobError(f"stage-1 table row {i} ({name}): p300 {r['p300']!r} is not a number") from None
        if feas and p is None:
            raise JobError(f"stage-1 table row {i} ({name}): feasible but p300 is blank or NaN")
        if not feas or p >= p_min:
            out.append(name)
    return sorted(set(out))


def stage2_from_runs(runs_path: str | os.PathLike) -> list[str]:
    """The stage-2 list from the run table (`itrea build-runs` → datasets/runs.parquet): hardset.stage2_needed, the
    one implementation of the rule (seed-900 P(300) >= 0.05 or no solution, seed 901 not yet run)."""
    import pandas as pd

    from itrea.benchmarks import hardset
    return sorted(set(hardset.stage2_needed(pd.read_parquet(runs_path))))


def screening_stage2(results: list[dict], cands: list[dict], budget: float = SCREEN_BUDGET,
                     seed: int = SCREEN_SEEDS[1], set_: str = "screen2", p_min: float = P_STAGE2) -> list[dict]:
    return screening_stage2_names(stage2_selected(results, p_min), cands, budget, seed, set_)


def screening_stage2_names(names, cands: list[dict], budget: float = SCREEN_BUDGET, seed: int = SCREEN_SEEDS[1],
                           set_: str = "screen2") -> list[dict]:
    keep = set(names)
    by = {c["name"]: c for c in cands}
    missing = keep - set(by)
    if missing:
        raise JobError(f"stage-1 results name instances that are not candidates: {sorted(missing)[:5]}")
    return _sorted([job(by[n]["instance"], set_, "SCREEN", seed, budget, name=n, stratum=by[n].get("stratum"),
                        split="screen") for n in sorted(keep)])


# ---------------------------------------------------------------------------------------------------- the pool
def read_pool(path: str | os.PathLike, split: str | None = None) -> list[dict]:
    """datasets/hard_pool.csv rows: instance, name, stratum, split (or `side`: test | tuning)."""
    rows = []
    for r in read_rows(path):
        sp = r.get("split") or r.get("side")
        if split is not None and sp != split:
            continue
        rows.append(dict(instance=r["instance"], name=r.get("name") or stem(r["instance"]),
                         stratum=r.get("stratum") or "-", split=sp))
    return sorted(rows, key=lambda r: r["name"])


def a3r_subset(rows: list[dict], k: int = A3R_INSTANCES, seed: int = MASTER_SEED) -> list[str]:
    """k test instances for the live uncoupled arm A3r, spread over the strata: strata in name order, instances
    shuffled within each stratum with a fixed seed, then taken round robin."""
    rng = random.Random(seed)
    by: dict[str, list[str]] = {}
    for r in sorted(rows, key=lambda r: r["name"]):
        by.setdefault(r["stratum"], []).append(r["name"])
    for s in sorted(by):
        rng.shuffle(by[s])
    out: list[str] = []
    while len(out) < k and any(by.values()):
        for s in sorted(by):
            if by[s] and len(out) < k:
                out.append(by[s].pop(0))
    return sorted(out)


def confirmatory(rows: list[dict], config: str, arms=CONFIRM_ARMS, seeds=CONFIRM_SEEDS, budget: float = 300.0,
                 set_: str = "e2", emphasis: str | None = None, a3r: list[str] | None = None,
                 a6_seeds=(CONFIRM_SEEDS[0],), ablations=(), split: str = "test") -> list[dict]:
    """Blocks = test instance x seed; every arm of a block carries the frozen configuration (the runner checks its
    hash), A3r only on its subset, A6 on one seed, named A3 ablations as extra treatments of the block."""
    rows = [r for r in rows if r.get("split") in (split, None)]
    if not rows:
        raise JobError(f"no {split} instances in the pool")
    if "A0star" in arms and not emphasis:
        raise JobError("A0star needs --emphasis (the static SCIP emphasis chosen on the tuning set)")
    if not config:
        raise JobError("confirmatory jobs need the frozen configuration (--config configs/frozen-e2.yaml)")
    a3r_names = set(a3r if a3r is not None else a3r_subset(rows))
    out = []
    for r in rows:
        for s in seeds:
            for arm in arms:
                out.append(job(r["instance"], set_, arm, s, budget, name=r["name"], config=config,
                               stratum=r["stratum"], split=split, emphasis=emphasis if arm == "A0star" else None))
            if r["name"] in a3r_names:
                out.append(job(r["instance"], set_, "A3r", s, budget, name=r["name"], config=config,
                               stratum=r["stratum"], split=split))
            if s in a6_seeds:
                out.append(job(r["instance"], set_, "A6", s, budget, name=r["name"], config=config,
                               stratum=r["stratum"], split=split))
            for ab in ablations:
                out.append(job(r["instance"], set_, "A3", s, budget, name=r["name"], config=config,
                               stratum=r["stratum"], split=split, ablation=ab))
    return _sorted(out)


# ----------------------------------------------------------------------------------------------------- tuning
def e1_jobs(rows: list[dict], config: str | None = None, budget: float = 300.0, seed: int = TUNING_SEED,
            set_: str = "e1") -> list[dict]:
    """E1 (D-002 §7): the EA alone (A5) vs cuOpt alone (A6) on the tuning set."""
    rows = [r for r in rows if r.get("split") in ("tuning", None)]
    out = []
    for r in rows:
        for arm in ("A5", "A6"):
            out.append(job(r["instance"], set_, arm, seed, budget, name=r["name"], config=config,
                           stratum=r["stratum"], split="tuning"))
    return _sorted(out)


def e4_jobs(rows: list[dict], configs: list[str], default_config: str | None = "configs/itrea2-default.yaml",
            budget: float = E4_MAX_BUDGET, seed: int = TUNING_SEED, set_: str = "e4") -> list[dict]:
    """E4 (D-002 §7): at most 12 configurations x 16 tuning instances x 120 s x 1 seed, every configuration logged;
    arm A5, one treatment per configuration (`variant` = the file's stem), plus A5-default as the reference."""
    rows = [r for r in rows if r.get("split") in ("tuning", None)]
    cfgs = sorted(set(configs))
    if len(cfgs) > E4_MAX_CONFIGS:
        raise JobError(f"E4: {len(cfgs)} configurations > {E4_MAX_CONFIGS} (pre-registered cap)")
    if len(rows) > E4_MAX_INSTANCES:
        raise JobError(f"E4: {len(rows)} instances > {E4_MAX_INSTANCES} (pre-registered cap)")
    if float(budget) > E4_MAX_BUDGET:
        raise JobError(f"E4: budget {budget} s > {E4_MAX_BUDGET} s (pre-registered cap)")
    variants = [(Path(c).stem, c) for c in cfgs]
    if default_config and default_config not in cfgs:
        variants.append(("default", default_config))
    names = [v for v, _ in variants]
    if len(set(names)) != len(names):
        raise JobError(f"E4: configuration file stems must be unique: {names}")
    out = []
    for r in rows:
        for v, c in variants:
            out.append(job(r["instance"], set_, "A5", seed, budget, name=r["name"], config=c, stratum=r["stratum"],
                           split="tuning", variant=v))
    return _sorted(out)


def instance_paths(names, tables=INSTANCE_TABLES) -> dict[str, str]:
    """{name: repository-relative instance path} from the development tables (datasets/dev_set.csv,
    datasets/classprobe_set.csv); a name in none of them is an error."""
    found: dict[str, str] = {}
    for t in tables:
        p = paths.resolve(t)
        if Path(p).exists():
            for r in read_rows(p):
                found.setdefault(r.get("name") or stem(r["instance"]), r["instance"])
    missing = [n for n in names if n not in found]
    if missing:
        raise JobError(f"instances not in {', '.join(tables)}: {missing}")
    return {n: found[n] for n in names}


def backoff_stage0(budget: float = BACKOFF0_BUDGET, seed: int = BACKOFF0_SEED, set_: str = BACKOFF0_SET,
                   tables=INSTANCE_TABLES) -> list[dict]:
    """D-018 stage 0 (module docstring): 3 instances x {A6, A9@bo0, A9@bof50, A9@bof25, A9@bof12} + 2 x A9@bo0 +
    sing44 x A2 (18 runs)."""
    names = BACKOFF0_DUTY_INSTANCES + BACKOFF0_LEAD_INSTANCES
    where = instance_paths(names, tables)
    out = []
    for n in names:
        common = dict(name=n, stratum=set_, split="dev", block=f"{n}__s{int(seed)}__{set_}")
        variants = BACKOFF0_VARIANTS if n in BACKOFF0_DUTY_INSTANCES else BACKOFF0_VARIANTS[:1]
        for v in variants:
            out.append(job(where[n], set_, "A9", seed, budget, config=f"{BACKOFF_BASE}-{v}.yaml", variant=v, **common))
        if n in BACKOFF0_DUTY_INSTANCES:
            out.append(job(where[n], set_, "A6", seed, budget, config=None, **common))
        if n in BACKOFF0_A2_INSTANCES:
            out.append(job(where[n], set_, "A2", seed, budget, config=None, **common))
    return _sorted(out)


def backoff_stage1(seeds=(0, 1), budget: float = BACKOFF1_BUDGET, set_: str = BACKOFF1_SET,
                   tables=INSTANCE_TABLES) -> list[dict]:
    """D-018 stage 1: the 14 instances of `analysis.backoff.STAGE1` x seeds x {A9@bo1s (control: bo1's values in shadow mode), A9@bo1, A6} (84 runs for seeds
    0-1). `configs/itrea2-dev-rc-3way-bo1.yaml` is written from the stage-0 report before this file is used; the pool
    refuses a job whose configuration file is missing."""
    from itrea.analysis.backoff import STAGE1
    where = instance_paths(STAGE1, tables)
    out = []
    for n in STAGE1:
        for seed in seeds:
            common = dict(name=n, stratum=set_, split="dev", block=f"{n}__s{int(seed)}__{set_}")
            for v in BACKOFF1_VARIANTS:
                out.append(job(where[n], set_, "A9", seed, budget, config=f"{BACKOFF_BASE}-{v}.yaml", variant=v,
                               **common))
            out.append(job(where[n], set_, "A6", seed, budget, config=None, **common))
    return _sorted(out)


def backoff2(seeds=(0, 1), harness=None, budget: float = BACKOFF2_BUDGET, set_: str = BACKOFF2_SET,
             tables=INSTANCE_TABLES, instances=None) -> list[dict]:
    """D-023 (A9 back-off, phase Y only), as amended on 2026-10-13 (D-024 rule 5): the 11 instances of
    `analysis.backoff.STAGE1Y` (default; `instances` = "stage1" for D-018 stage 1's 14, "amended" for the 11, or a
    sequence of development instance names) x seeds x {A9@boY (configs/itrea2-dev-rc-3way-boY.yaml: bo1's values,
    active, the ladder disabled by unbounded patience), A9@bo1s (the control: bo1's values in shadow mode), A6F (cuOpt
    alone on A9's footprint F)}, 120 s, one block per instance x seed (66 runs for seeds 0-1; 84 with "stage1").
    `harness` is D-022's outcome and goes on the two A9 arms: "ext" (D-022 adopts R13 + R14 — its verdict of 2026-10-13)
    or "r13-off" (rejects: ext with cuOpt's default gaps and its thread variables kept), or a harness spec as
    `pair.resolve_harness` takes it. A6F runs under ext in either case: D-022's reject clause covers only A9's rows,
    D-021 R13 sets gaps 0 for every cuOpt process and R6 makes A6F our cuOpt alone, so A6F's runs (and run ids) are the
    same under both outcomes. No default: the file is written once D-022 has decided."""
    from itrea.analysis.backoff import STAGE1, STAGE1Y
    if harness is None:
        raise JobError("backoff2 needs the harness of D-022's outcome (ext or r13-off)")
    if instances is None or instances == BACKOFF2_AMENDED:
        names = STAGE1Y
    elif instances == "stage1":
        names = STAGE1
    elif isinstance(instances, str):
        raise JobError(f"backoff2 --instances: {BACKOFF2_AMENDED!r}, 'stage1' or a list of names, not {instances!r}")
    else:
        names = tuple(dict.fromkeys(instances))
        if not names:
            raise JobError("backoff2: no instances")
    spec = {"ext": ITX_EXT, "r13-off": ITX_R13_CONTROL}.get(harness, harness) if isinstance(harness, str) else harness
    where = instance_paths(names, tables)
    out = []
    for n in names:
        for seed in seeds:
            common = dict(name=n, stratum=set_, split="dev", block=f"{n}__s{int(seed)}__{set_}")
            for v in BACKOFF2_VARIANTS:
                out.append(job(where[n], set_, "A9", seed, budget, config=f"{BACKOFF_BASE}-{v}.yaml", variant=v,
                               harness=spec, **common))
            out.append(job(where[n], set_, BACKOFF2_A6, seed, budget, config=None, harness=ITX_EXT, **common))
    return _sorted(out)


def itx_r13_followup(instances, seeds=ITX_R13F_SEEDS, budget: float = 120.0, set_: str = ITX_R13F_SET,
                     tables=INSTANCE_TABLES) -> list[dict]:
    """D-022's INCONCLUSIVE follow-up (its clarification of 2026-10-12): `instances` (the ones the seeds 0-1 report
    names; "all" or every name = all 17) x seeds 2-3 x the same three arms and harnesses as `itx_r13` (A9@r13 under
    ITX_R13_CONTROL, A9@r13x and A6F@r13x under ext), 120 s, one block per instance x seed, in its own set — the jobs
    are `itx_r13`'s, so nothing but the seeds, the set and the instance list can differ."""
    names = development_names(tables)
    want = list(names) if instances == "all" or list(instances) == ["all"] else list(instances)
    unknown = [n for n in want if n not in names]
    if not want or unknown:
        raise JobError(f"itx-r13f needs instances of the 17 development / class-probe ones (unknown: {unknown})")
    return [j for j in itx_r13(budget, tuple(seeds), set_, tables) if j["name"] in want]


def mipfeas_calibration(budget: float = MIPFEAS_BUDGET, seed: int = MIPFEAS_SEED, set_: str = MIPFEAS_SET,
                        data: Path | None = None) -> list[dict]:
    """D-020's calibration jobs (module docstring), in D-020's order. The stratum is written as a string: the pool and
    build_runs read a falsy stratum (0) as none. A missing instance file is an error."""
    from itrea.analysis.mipfeas import STRATA
    inst = Path(data or paths.DATA) / "miplib" / "inst"
    missing = [n for s in STRATA for n in s if not (inst / f"{n}.mps.gz").is_file()]
    if missing:
        raise JobError(f"instance files missing under {inst}: {missing}")
    return [job(_rel(inst / f"{n}.mps.gz"), set_, MIPFEAS_ARM, seed, budget, name=n, config=None, stratum=str(k),
                split="dev", block=f"{n}__s{int(seed)}__{set_}")
            for k, s in enumerate(STRATA) for n in s]


# ------------------------------------------------------------------------------------------- D-021 (ITX-1) phase 1
def mipfeas_233(data: Path | None = None) -> list[str]:
    """MIPfeas's 233 instances: `data/miplib/benchmark-v2.test` minus its `=inf=` instances in solu.txt (D-020; not
    `candidates()`, which also drops the open supportcase22). Anything but 233 names is an error."""
    mip = Path(data or paths.DATA) / "miplib"
    test = mip / "benchmark-v2.test"
    if not test.is_file():
        raise JobError(f"{test} does not exist")
    names = {stem(x) for x in test.read_text().split()} - miplib_infeasible(mip / "solu.txt")
    if len(names) != 233:
        raise JobError(f"{test} minus the =inf= instances gives {len(names)} names, not MIPfeas's 233")
    return sorted(names)


def development_names(tables=INSTANCE_TABLES) -> list[str]:
    """The 17 development + class-probe instances (datasets/dev_set.csv, datasets/classprobe_set.csv), in table order."""
    out: list[str] = []
    for t in tables:
        p = paths.resolve(t)
        for r in read_rows(p):
            n = r.get("name") or stem(r["instance"])
            if n not in out:
                out.append(n)
    return out


def _miplib_paths(names, data: Path | None = None) -> dict[str, str]:
    inst = Path(data or paths.DATA) / "miplib" / "inst"
    missing = [n for n in names if not (inst / f"{n}.mps.gz").is_file()]
    if missing:
        raise JobError(f"instance files missing under {inst}: {missing}")
    return {n: _rel(inst / f"{n}.mps.gz") for n in names}


def _itx(where: str, name: str, set_: str, arm: str, seed: int, budget: float, variant: str | None, harness,
         **kw) -> dict:
    return job(where, set_, arm, seed, budget, name=name, config=ITX_A9_CONFIG if arm == "A9" else None,
               split="dev", block=kw.pop("block", f"{name}__s{int(seed)}__{set_}"),
               stratum=kw.pop("stratum", set_), variant=variant, harness=harness, **kw)


def itx_m1(budget: float = 120.0, seed: int = ITX_SEED, set_: str = "itx-m1", tables=INSTANCE_TABLES) -> list[dict]:
    """M1 smoke (D-021): 3 development instances x {A9, A6F, A2F} under the ext harness, plus the env-only contrast
    A6F with the thread variables kept (`A6F@m1env`, ext otherwise) beside A6F under ext; 120 s, seed 0, one block per
    instance (12 runs)."""
    where = instance_paths(ITX_M1_INSTANCES, tables)
    out = []
    for n in ITX_M1_INSTANCES:
        for arm in ("A9", "A6F", "A2F"):
            out.append(_itx(where[n], n, set_, arm, seed, budget, "m1", ITX_EXT))
        out.append(_itx(where[n], n, set_, "A6F", seed, budget, "m1env", ITX_ENV_KEPT))
    return _sorted(out)


def itx_m2(budget: float = 600.0, seed: int = ITX_SEED, set_: str = "itx-m2", tables=INSTANCE_TABLES) -> list[dict]:
    """M2 soak at F (D-021): comp21-2idx and neos-4763324-toguru x {A9, A6F} under the ext harness, 600 s, seed 0, in
    AB / BA order (`position`: A9 first on comp21-2idx, A6F first on toguru — the Williams row is the same for both
    blocks, so the order is written into the jobs); 4 runs. The first from fan AUTO; run with `--pause-c 90`."""
    where = instance_paths(ITX_M2_INSTANCES, tables)
    out = []
    for k, n in enumerate(ITX_M2_INSTANCES):
        order = ("A9", "A6F") if k % 2 == 0 else ("A6F", "A9")
        for arm in ("A9", "A6F"):
            out.append(_itx(where[n], n, set_, arm, seed, budget, "m2", ITX_EXT, position=order.index(arm)))
    return _sorted(out)


def itx_m3(budget: float = 600.0, seed: int = ITX_SEED, set_: str = "itx-m3", data: Path | None = None) -> list[dict]:
    """M3 memory probe (D-021 R29): the 8 instances whose RSS exceeded 14.4 GiB in GAMS's run x A6F alone at cuOpt RMM
    40 / host 40 GB (memory gate 101 GB), 600 s, seed 0, one block each (8 runs). `cuopt_memory_void: false`: a cap hit
    is the measurement — recorded in run.json (`void_info.cuopt_memory`), the run stays failed / completed."""
    where = _miplib_paths(ITX_M3_INSTANCES, data)
    return _sorted([_itx(where[n], n, set_, "A6F", seed, budget, "m3", ITX_M3_HARNESS) for n in ITX_M3_INSTANCES])


def itx_m4(budget: float = MIPFEAS_BUDGET, seed: int = MIPFEAS_SEED, set_: str = MIPFEAS_SET,
           data: Path | None = None) -> list[dict]:
    """M4 calibration (D-021, replaces D-020's A6m file): D-020's 30-instance sample x A6F under the ext harness
    (plain label `A6F`, for `itrea mipfeas-report --arm A6F`), 600 s, seed 0, set `mipfeas`, stratum "0"–"5", one block
    each, in D-020's order (30 runs)."""
    from itrea.analysis.mipfeas import STRATA
    names = [n for s in STRATA for n in s]
    where = _miplib_paths(names, data)
    return [_itx(where[n], n, set_, "A6F", seed, budget, None, ITX_EXT, stratum=str(k))
            for k, s in enumerate(STRATA) for n in s]


def itx_m5(budget: float = 600.0, seed: int = ITX_SEED, set_: str = "itx-m5", tables=INSTANCE_TABLES,
           data: Path | None = None) -> list[dict]:
    """M5 A9 preview (D-021): the development / class-probe instances that are among MIPfeas's 233 (15) x A9 under the
    ext harness, 600 s, seed 0, one block each (15 runs)."""
    the233 = set(mipfeas_233(data))
    names = [n for n in development_names(tables) if n in the233]
    where = instance_paths(names, tables)
    return _sorted([_itx(where[n], n, set_, "A9", seed, budget, "m5", ITX_EXT) for n in names])


def itx_r13(budget: float = 120.0, seeds=(0, 1), set_: str = "itx-r13", tables=INSTANCE_TABLES) -> list[dict]:
    """The A9 + R13 + R14 development test (D-021 R14): the 17 development + class-probe instances x seeds 0–1 x {A9
    (`A9@r13`: the development default under the ext harness with R13 and R14 switched off — cuOpt's default gaps and
    its thread variables kept — so it shares R29's caps, R15's CUDA cache and the void rules with the treatment), A9
    under the ext harness (`A9@r13x`), A6F under it (`A6F@r13x`)}, 120 s, one block per instance x seed (102 runs):
    only R13 + R14 differ between the two A9 arms. Its decision record fixes the rules first."""
    names = development_names(tables)
    where = instance_paths(names, tables)
    out = []
    for n in names:
        for seed in seeds:
            out.append(_itx(where[n], n, set_, "A9", seed, budget, "r13", ITX_R13_CONTROL))
            out.append(_itx(where[n], n, set_, "A9", seed, budget, "r13x", ITX_EXT))
            out.append(_itx(where[n], n, set_, "A6F", seed, budget, "r13x", ITX_EXT))
    return _sorted(out)


# ------------------------------------------------------------------------------------- D-021 (ITX-1) phase 2: v1
def cuopt_tag(version: str) -> str:
    """"26.10" -> "2610": the cuOpt version in a v1 set name and variant (run ids carry neither the set nor the
    installed cuOpt, so a 26.08 and a 26.10 run of one job must differ in their variant)."""
    if not re.fullmatch(r"\d\d\.\d\d", str(version)):
        raise JobError(f"cuOpt version {version!r} is not of the form YY.MM (e.g. 26.10)")
    return str(version).replace(".", "")


def itx_stratum(r) -> str:
    """The pool's interleaving stratum of a strata-table row: T1 by GAMS's cuOpt P (>= 0.5 or none / below), T2 W-only
    or the E quartile, T3 the E quartile or development, the panel by its group."""
    if r["tier"] == "T1":
        return "hcu-p05" if r["H_cu_p05"] else "hcu-p01"
    if r["dev"]:
        return "dev"
    if r["W_only"]:
        return "wonly"
    if r["H_cu"]:
        return "hcu"
    return f"e-q{int(r['e_quartile'])}"


def itx_v1(tier: str, cuopt: str = ITX_CUOPT, strata=None, a9_config: str = ITX_A9_FROZEN,
           budget: float = ITX_V1_BUDGET, data: Path | None = None) -> list[dict]:
    """D-021's v1 external tiers (R31) from datasets/mipfeas_strata.csv (D-035's counts; 26.08's in brackets): T1
    (H_cu unseen, 31 [64]), T2 (W-only unseen + the E-sample, 80 [57]), T3 (the rest of E unseen + the 15 development
    instances, 119 [109]) — blocks {A9, A6F} at seed 2000 —, T4 (the repeatability panel, 15 [20]: {A9, A6F} at seed
    2001) and T5 (the panel: live A2F at seed 2000, one arm per block). Every job: 600 s, the `itx1` harness (ext +
    R12's stop + cuOpt killed at a definitive outcome), split "ext"
    (A9's need prereg-v2, R33), variant `v1c<tag>` (e.g. A9@v1c2610), set `itx-t<k>` for cuOpt 26.10 and
    `itx-t<k>-c<tag>` for any other version; A9 on `a9_config`, by default `configs/frozen-v2.yaml` — the C1 freeze,
    registered with prereg-v2 — and a tier with A9 is refused while that file does not exist (no development default:
    the pool refuses an external A9 job whose config does not hash to the registered file, R33). The two arms of a
    block run in AB / BA order by the block hash (the pool's Williams rows for two arms); the blocks of a tier in the
    pool's seeded random order, strata interleaved (`itx_stratum`). The does-not-fit list is in no tier."""
    from itrea.analysis.itx_strata import STRATA_CSV, read_strata
    if tier not in ITX_TIERS:
        raise JobError(f"tier {tier!r} is not one of {', '.join(ITX_TIERS)}")
    tag = cuopt_tag(cuopt)
    df = read_strata(strata or STRATA_CSV)
    k = int(tier[1])
    set_ = f"itx-t{k}" + ("" if cuopt == ITX_CUOPT else f"-c{tag}")
    variant = f"v1c{tag}"
    if tier in ("T1", "T2", "T3"):
        rows, seed, arms = df[df["tier"] == tier], ITX_V1_SEED, ("A9", "A6F")
    elif tier == "T4":
        rows, seed, arms = df[df["t4"]], ITX_PANEL_SEED, ("A9", "A6F")
    else:
        rows, seed, arms = df[df["t5"]], ITX_V1_SEED, ("A2F",)
    if "A9" in arms and not paths.resolve(a9_config).exists():
        raise JobError(f"{a9_config} does not exist: tier {tier} runs A9 on the configuration registered with "
                       f"prereg-v2 (the C1 freeze, {ITX_A9_FROZEN}); no tier with A9 is written before it")
    where = _miplib_paths(sorted(rows["name"]), data)
    out = []
    for _, r in rows.sort_values("name").iterrows():
        n = r["name"]
        for arm in arms:
            out.append(job(where[n], set_, arm, seed, budget, name=n, config=a9_config if arm == "A9" else None,
                           stratum=itx_stratum(r), split=EXT_SPLIT, block=f"{n}__s{seed}__{set_}", variant=variant,
                           harness=ITX_V1_HARNESS, cuopt=str(cuopt)))
    return _sorted(out)


def w_cuopt_labels(pool: str | os.PathLike = "datasets/hard_pool.csv", cuopt: str = ITX_CUOPT) -> list[dict]:
    """D-036 § 3: the W_cuOpt labelling run — A6F (cuOpt alone on footprint F) on every TEST instance of the frozen
    pool (`pool-v1`), seed 902 (no evaluation seed), T = 300 s, the `ext` harness (D-021 part A: gaps 0, cuOpt RMM 24 GB,
    no R12), cuOpt `cuopt`, split "label" (pool.LABEL_SPLIT: prereg-v1, clean tree, no EA, no evaluation seed — not the
    confirmatory "test" gate, which needs E4's frozen-e2), variant `wcu` (own run ids). One arm per block; the pool orders the blocks.
    A pool with other than 32 test instances is refused (D-002 § 2's quota)."""
    import pandas as pd

    df = pd.read_csv(paths.resolve(pool))
    test = df[df["side"] == "test"].sort_values("instance", kind="mergesort")
    if len(test) != 32:
        raise JobError(f"{pool}: {len(test)} test instances, the registered pool has 32")
    out = []
    for r in test.itertuples(index=False):
        out.append(job(str(r.path), WCU_SET, "A6F", WCU_SEED, WCU_BUDGET, name=str(r.instance), stratum=str(r.stratum),
                       split="label", block=f"{r.instance}__s{WCU_SEED}__{WCU_SET}", variant=WCU_VARIANT,
                       harness=ITX_EXT, cuopt=str(cuopt)))
    return _sorted(out)


D041_SET, D041_SEEDS, D041_BUDGET = "d041-dev", (2001, 2002), 600.0
D041_INSTANCES = ("supportcase19", "neos-3216931-puriri", "dws008-01", "bab2", "neos-1354092",       # starved in A9
                  "momentum1", "neos-4722843-widden", "ns1644855", "triptim1")                     # A9 wins


def d041_dev(cuopt: str = ITX_CUOPT, smoke: bool = False) -> list[dict]:
    """D-041 § 4: the two-way development test — the 9 stage-1 instances (exposed; none in part A's 32) x seeds
    2001 / 2002 x {A10, A10o (config frozen-v2), A6F}, T = 600 s, harness itx1, cuOpt 26.10, split dev, one block of
    three arms per instance x seed (never split across windows; the pool's Williams rows order the arms). `smoke`:
    slice 5's GPU smoke instead — glass4 and dws008-01 x {A10, A10o} x seed 0, 120 s, set d041-smoke (review S6; the
    bad-offer path is probed beside it with tools/probe_cuopt_setsol.py --mode bad on the 26.10 venv)."""
    src = {j["name"]: j["instance"] for j in (json.loads(l) for l in
           (paths.ROOT / "jobs" / "itx-t1-stage1.jsonl").read_text().splitlines() if l.strip())}
    src.setdefault("glass4", "data/miplib/inst/glass4.mps.gz")
    if smoke:
        names, seeds, budget, set_, arms = ("glass4", "dws008-01"), (0,), 120.0, "d041-smoke", ("A10", "A10o")
    else:
        names, seeds, budget, set_, arms = D041_INSTANCES, D041_SEEDS, D041_BUDGET, D041_SET, ("A10", "A10o", "A6F")
    out = []
    for n in names:
        for sd in seeds:
            for arm in arms:
                out.append(job(src[n], set_, arm, sd, budget, name=n, stratum="d041", split="dev",
                               block=f"{n}__s{sd}__{set_}", variant="d041",
                               config=FROZEN_V2_CONFIG if arm != "A6F" else None, harness="itx1", cuopt=str(cuopt)))
    return _sorted(out)


def ref_topup(pool: str | os.PathLike = "datasets/hard_pool.csv", cuopt: str = ITX_CUOPT) -> list[dict]:
    """D-039 (B1, option c): cuOpt alone (A6F), 1 h, seed 903 (no evaluation seed), `ext`, cuOpt 26.10, split "label"
    (prereg-v1, clean tree, no EA), on the PGLib test instances of the frozen pool; their best checked objective, with
    the screening and W_cuOpt runs', becomes the frozen reference (tools/part_a_references.py)."""
    import pandas as pd

    df = pd.read_csv(paths.resolve(pool))
    rows = df[(df["side"] == "test") & (df["stratum"] == "pglib")].sort_values("instance", kind="mergesort")
    if len(rows) != 6:
        raise JobError(f"{pool}: {len(rows)} PGLib test instances, pool-v1 has 6")
    return _sorted([job(str(r.path), REF_SET, "A6F", REF_SEED, REF_BUDGET, name=str(r.instance), stratum="pglib",
                        split="label", block=f"{r.instance}__s{REF_SEED}__{REF_SET}", variant=REF_VARIANT,
                        harness=PA_HARNESS, cuopt=str(cuopt)) for r in rows.itertuples(index=False)])


def part_a_look(look: int, pool: str | os.PathLike = "datasets/hard_pool.csv", arms: str = "gpu",
                a9_config: str = FROZEN_V2_CONFIG, cuopt: str = ITX_CUOPT) -> list[dict]:
    """D-036 § 3 with D-038: part A's confirmatory jobs for one look. Look 1 = the pool's `look1` test rows (pool-v1,
    the first 27 of the run order); look 2 = the other test rows. Seeds 1000 / 1001 (CONFIRM_SEEDS), T = 300 s, harness
    `ext` (R12 not applied), split "test" (the pool's gate: prereg-v2 + frozen-v2), cuOpt `cuopt`, variant `pa`.
    `arms="gpu"`: blocks {A9 on frozen-v2, A6F} per instance x seed, AB / BA by the block hash (the pool's Williams rows
    for two arms; never split across windows); `arms="a0"`: A0 (SCIP alone) in its own one-arm blocks for the CPU
    lanes. Live A2F is not run in look 1 (D-036 § 4). Set `pa-look<k>` / `pa-look<k>-a0`. Every job carries
    `priority = run_order` (Fable 5.2 review S3): the pool runs the instances in the registered order, so a look cut by a
    window is always a prefix of it."""
    import pandas as pd

    if look not in (1, 2):
        raise JobError("look must be 1 or 2")
    if arms not in ("gpu", "a0"):
        raise JobError("arms must be 'gpu' or 'a0'")
    df = pd.read_csv(paths.resolve(pool))
    if "look1" not in df.columns:
        raise JobError(f"{pool} has no look1 column: run `hardset labels` first (D-036 § 3, D-038)")
    test = df[df["side"] == "test"]
    if len(test) != 32:
        raise JobError(f"{pool}: {len(test)} test instances, the registered pool has 32")
    rows = test[test["look1"].astype(bool) == (look == 1)].sort_values("instance", kind="mergesort")
    set_ = f"pa-look{look}" + ("-a0" if arms == "a0" else "")
    labels = ("A0",) if arms == "a0" else ("A9", "A6F")
    if "A9" in labels and not paths.resolve(a9_config).exists():
        raise JobError(f"{a9_config} does not exist")
    out = []
    for r in rows.itertuples(index=False):
        for sd in CONFIRM_SEEDS:
            for arm in labels:
                out.append(job(str(r.path), set_, arm, sd, PA_BUDGET, name=str(r.instance), stratum=str(r.stratum),
                               split="test", block=f"{r.instance}__s{sd}__{set_}", variant=PA_VARIANT,
                               config=a9_config if arm == "A9" else None, harness=PA_HARNESS, cuopt=str(cuopt),
                               priority=int(r.run_order)))
    return _sorted(out)


def v1_stage1_mask(df):
    """D-024 (a), Berk's "Yes, stage it" (2026-10-13 15:5x): v1's external stage 1 = the 20-instance repeatability panel
    plus the H_cu-unseen instances where cuOpt finds no solution (GAMS's cuOpt-GB10 `pt_gams` = 2, `p_cuopt` >=
    itx_strata.NO_SOLUTION), the does-not-fit list excluded. On the 26.08 strata: 25 (the 20-instance panel plus
    bnatt400, neos-3216931-puriri, peg-solitaire-a3, supportcase19, supportcase22); on D-035's committed table (cuOpt
    26.10): 15 (the panel, which holds the only one without a solution, supportcase19). A boolean mask over a strata
    table's rows."""
    from itrea.analysis.itx_strata import NO_SOLUTION
    return df["panel"] | (df["unseen"] & df["H_cu"] & ~df["does_not_fit"] & (df["p_cuopt"] >= NO_SOLUTION))


def itx_a0(strata=None, budget: float = ITX_V1_BUDGET, seed: int = ITX_V1_SEED, set_: str = ITX_A0_SET,
           data: Path | None = None, select: str = "all", instances=None) -> list[dict]:
    """D-021's A0 = SCIP alone on one X925 core (R7), harness-matched to A9's SCIP (the `itx1` harness, R12's stop
    included), 600 s, seed 2000, split "ext" (A0 may run before prereg-v2, R33: only validity is read), label A0@v1, one
    block per instance. `select` "all" (D-021): the 233 minus the does-not-fit list (230), H_cu ∪ W_SCIP unseen first
    (`priority` 0: what the decisions on A0 need — the computed race on H_cu-unseen and A9 vs A0 on W_SCIP-unseen), the
    rest after (priority 1). "d024" (D-024 (f), Berk 2026-10-13 "Yes, 81"): only those 81, v1's stage-1 instances first
    (`v1_stage1_mask`: priority 0, 25) and the other 56 after (priority 1) — the same jobs, so the same run ids, as
    the 81 of "all". "stage1" (D-024 (f) after "no hint"): only the 25, priority 0 (26.08 strata; on D-035's: 71, 15
    and 56). `instances` (names): keep only those of the selection, each job unchanged (priority and stratum as in the
    selection, so the same run id); a name outside the selection is an error. Inside a priority, the pool's
    seeded order, strata interleaved. CPU-only: run on 4 single-core X925 lanes (`--layout screen --cpu-lanes 4`, or 3
    if M6 says so), both model servers stopped (a harness)."""
    from itrea.analysis.itx_strata import STRATA_CSV, read_strata
    if select not in ITX_A0_SELECT:
        raise JobError(f"itx-a0 --select must be one of {', '.join(ITX_A0_SELECT)}, not {select!r}")
    df = read_strata(strata or STRATA_CSV)
    rows = df[~df["does_not_fit"]]
    decide = rows["unseen"] & (rows["H_cu"] | rows["W_SCIP"])
    stage1 = v1_stage1_mask(rows)
    if select != "all" and (stage1 & ~decide).any():
        raise JobError(f"v1's stage-1 instances outside H_cu ∪ W_SCIP unseen: {sorted(rows[stage1 & ~decide]['name'])}")
    if select == "d024":
        rows = rows[decide]
    elif select == "stage1":
        rows = rows[stage1]
    if instances is not None:
        want = [str(n) for n in instances]
        if not want:
            raise JobError("itx-a0 --instances names no instance")
        outside = sorted(set(want) - set(rows["name"]))
        if outside:
            raise JobError(f"itx-a0 --instances: not in --select {select} (on {strata or STRATA_CSV}): {outside}")
        rows = rows[rows["name"].isin(set(want))]
    where = _miplib_paths(sorted(rows["name"]), data)
    out = []
    for _, r in rows.sort_values("name").iterrows():
        n = r["name"]
        if select == "all":
            first = bool(r["unseen"] and (r["H_cu"] or r["W_SCIP"]))
        else:
            first = bool(stage1[r.name])
        out.append(job(where[n], set_, "A0", seed, budget, name=n, config=None, stratum=itx_stratum(r),
                       split=EXT_SPLIT, block=f"{n}__s{int(seed)}__{set_}", variant=ITX_A0_VARIANT,
                       harness=ITX_V1_HARNESS, priority=0 if first else 1))
    return _sorted(out)


def itx_m6(set_: str = "itx-m6", seed: int = ITX_SEED, tables=INSTANCE_TABLES) -> list[dict]:
    """M6 (D-021), the A0 window's opening, with 4 single-core lanes (`--layout screen --cpu-lanes 4`): 14 load runs
    (A0@m6L: the development / class-probe instances other than M6's three, 600 s) keep the lanes busy for 30+ min —
    the heat reading: keep 4 lanes if the hottest zone stays < 85 °C, else 3 — and the 3 measured runs (A0@m6b,
    ITX_M6_MEASURED x 60 s) run while 3 load runs hold the other lanes: `priority` 0 = the first 3 loads, 1 = the
    measured runs, 2 = the other 11 loads. Their nodes/s against `itx-m6a` (alone) decides the lane count: more than
    3 % slower -> fewer lanes (`itrea itx-report --m6`). Seed 0, the ext harness (no R12 stop: the loads must run their
    full length), split dev."""
    names = development_names(tables)
    loads = [n for n in names if n not in ITX_M6_MEASURED]
    where = instance_paths(names, tables)
    out = []
    for i, n in enumerate(loads):
        pr = 0 if i < ITX_M6_LOADS_FIRST else 2
        out.append(_itx(where[n], n, set_, "A0", seed, ITX_M6_LOAD_BUDGET, "m6L", ITX_EXT, stratum="m6-load",
                        priority=pr))
    for n in ITX_M6_MEASURED:
        out.append(_itx(where[n], n, set_, "A0", seed, ITX_M6_BUDGET, "m6b", ITX_EXT, stratum="m6-measured",
                        priority=1))
    return _sorted(out)


def itx_m6a(set_: str = "itx-m6a", seed: int = ITX_SEED, tables=INSTANCE_TABLES) -> list[dict]:
    """M6's reference: the 3 measured instances x A0@m6a x 60 s, alone on one lane (`--layout screen --cpu-lanes 1`,
    nothing beside), the ext harness, seed 0, split dev."""
    where = instance_paths(ITX_M6_MEASURED, tables)
    return _sorted([_itx(where[n], n, set_, "A0", seed, ITX_M6_BUDGET, "m6a", ITX_EXT) for n in ITX_M6_MEASURED])


# ------------------------------------------------------------------------------- R1 / R2 of the C1 diagnosis
def _alternated(seed: int, control: dict, treatment: dict) -> list[dict]:
    """The two arms of one block with explicit positions (`position`, as M2's AB / BA): the control first at even
    seeds, the treatment first at odd ones, so each instance runs both orders over its seeds (the pool's Williams row
    for two arms would fix one order per instance x seed by a hash). The run hash ignores `position`."""
    first = 0 if int(seed) % 2 == 0 else 1
    return [dict(control, position=first), dict(treatment, position=1 - first)]


def r1_bsync(control: str = "r13x", variant: str = "bsync", seeds=R1_SEEDS, budget: float = R1_BUDGET,
             set_: str | None = None, tables=INSTANCE_TABLES) -> list[dict]:
    """D-025's targeted test (R1): ca__Scenario400_reserves_1, sing44, neos-960392 (the hint), item_placement_9903 and
    comp21-2idx (the no-harm guards) x seeds 0-1 x {the treatment, the control}, 120 s, the ext harness, one block per
    instance x seed (20 runs), set `r1-<variant>`. `control` is D-023's verdict: "r13x" (boY not adopted: the control
    runs configs/itrea2-dev-rc-3way.yaml, A9@r13x's configuration) or "boY" (adopted: configs/itrea2-dev-rc-3way-boY.yaml).
    The control's label is A9@r1ctl (A9@r1ctl-<variant> for a fallback set): its run hash equals A9@r13x's / A9@boY's,
    its run id is this set's. The treatment is the control's configuration plus the one change: A9@<variant> on
    configs/itrea2-dev-rc-3way-<variant>.yaml (control r13x) or A9@boY-<variant> on -3way-boY-<variant>.yaml (control
    boY). `variant`: "bsync" (R1), or a pre-stated fallback of D-025, "bnice" ((a): the host reniced +10 relative to the
    LP worker after its spawn, no context flag) or "ysync" ((b): CU_CTX_SCHED_YIELD)."""
    if control not in R1_CONTROLS:
        raise JobError(f"r1-bsync --control: one of {', '.join(R1_CONTROLS)} (D-023's verdict), not {control!r}")
    if variant not in R1_VARIANTS:
        raise JobError(f"r1-bsync --variant: one of {', '.join(R1_VARIANTS)}, not {variant!r}")
    c_config, prefix = R1_CONTROLS[control]
    c_label = R1_CONTROL if variant == "bsync" else f"{R1_CONTROL}-{variant}"
    t_label = prefix + variant
    t_config = f"{BACKOFF_BASE}-{t_label}.yaml"
    set_ = set_ or R1_SET_PREFIX + variant
    where = instance_paths(R1_INSTANCES, tables)
    out = []
    for n in R1_INSTANCES:
        for seed in seeds:
            common = dict(name=n, stratum=set_, split="dev", block=f"{n}__s{int(seed)}__{set_}", harness=ITX_EXT)
            out += _alternated(seed, job(where[n], set_, "A9", seed, budget, config=c_config, variant=c_label, **common),
                               job(where[n], set_, "A9", seed, budget, config=t_config, variant=t_label, **common))
    return _sorted(out)


def r2_nice(ea_self_cpu_per_wall_s: float) -> int:
    """D-026's stated rule for the decoder's nice against the EA host, from D-025's measured EA self-CPU per
    wall-second on item_placement_9903 under the adopted R1 variant (the mean of its two treatment runs): nice 10 (the
    D-017 constant) if it is below 0.5, else 0."""
    v = float(ea_self_cpu_per_wall_s)
    if not v == v or v < 0:                                    # NaN or negative: no measurement
        raise JobError(f"r2-ld: an EA self-CPU per wall-second is a number >= 0, not {ea_self_cpu_per_wall_s!r}")
    return R2_NICE[1] if v >= R2_NICE_THRESHOLD else R2_NICE[0]


def r2_ld(base: str = "bsync", nice: int | None = None, budget: float = R2_BUDGET, set_: str = R2_SET,
          tables=INSTANCE_TABLES) -> list[dict]:
    """D-026's targeted test (R2): {A9@r2ld, A9@r2ctl} x the hint instances item_placement_9903 and sing44 x seeds 0-3
    (16 runs) and the no-harm instances ca__Scenario400_reserves_1, glass4 and neos-3656078-kumeu x seeds 0-1 (12 runs)
    = 28 runs, 120 s, the ext harness, one block per instance x seed, set `r2-ld`. `base` is A9's development default
    after D-025's verdict, re-run as the control A9@r2ctl with its configuration file: "bsync" (R1 adopted;
    configs/itrea2-dev-rc-3way-bsync.yaml) or "boY-bsync" (R1 adopted on top of D-023's phase Y); the treatment A9@r2ld
    is the base + the LP decode gated after the EA's LP worker, `<base>-ld` (nice 10) or `<base>-ld0` (nice 0) by
    `nice` — REQUIRED with these bases (`r2_nice`: D-026's rule from D-025's measured EA self-CPU; no default before
    that measurement). "r13x" or "boY" = R1 NOT adopted: the pre-written fallback `ld0` / `boY-ld0` (gated, nice 0
    beside the spinning host) against the development default; `nice` must then be 0 or None."""
    if base not in R2_BASES:
        raise JobError(f"r2-ld --base: one of {', '.join(R2_BASES)} (a base on a D-025 fallback needs its -ld files, "
                       f"written after D-025's verdict), not {base!r}")
    c_config, prefix = R2_BASES[base]
    with_bsync = "bsync" in base
    if nice is None:
        if with_bsync:
            raise JobError("r2-ld --base bsync / boY-bsync: --nice or --ea-cpu is required (D-026's rule from D-025's "
                           "measured EA self-CPU per wall-second on item_placement_9903; no default before it)")
        nice = 0
    if nice not in R2_NICE:
        raise JobError(f"r2-ld --nice: 10 or 0 (D-026's rule), not {nice!r}")
    if not with_bsync and nice != 0:
        raise JobError("r2-ld: the fallback without R1 (base r13x / boY) runs the decoder at nice 0 (D-026)")
    t_config = f"{BACKOFF_BASE}-{prefix}{'ld' if nice == 10 else 'ld0'}.yaml"
    cells = [(n, R2_HINT_SEEDS) for n in R2_HINT_INSTANCES] + [(n, R2_GUARD_SEEDS) for n in R2_GUARD_INSTANCES]
    where = instance_paths([n for n, _ in cells], tables)
    out = []
    for n, seeds in cells:
        for seed in seeds:
            common = dict(name=n, stratum=set_, split="dev", block=f"{n}__s{int(seed)}__{set_}", harness=ITX_EXT)
            out += _alternated(seed, job(where[n], set_, "A9", seed, budget, config=c_config, variant=R2_CONTROL,
                                         **common),
                               job(where[n], set_, "A9", seed, budget, config=t_config, variant=R2_TREATMENT, **common))
    return _sorted(out)


def r1_out(variant: str) -> str:
    """D-025's job file: jobs/r1-<variant>.jsonl whichever control D-023's verdict picks (jobs/r1-bsync.jsonl for R1)."""
    return f"jobs/r1-{variant}.jsonl"


R2_OUT = "jobs/r2-ld.jsonl"                     # D-026's job file


def r3_diag(seeds=R3_SEEDS, budget: float = R3_BUDGET, set_: str = R3_SET, tables=INSTANCE_TABLES) -> list[dict]:
    """R3, the same-window diagnostic of the C1 diagnosis note (2026-10-14, §5 R3; reading rules fixed there before any
    run, made exact by D-027 and applied by `tools/d027_report.py`): R3_INSTANCES x A6@r3 (cuOpt alone, 3 threads on
    A725 1-3) + R3_A6F_INSTANCES x A6F@r3 (cuOpt alone on F, 5 threads) + R3_A2_INSTANCES x A2@r3 (SCIP on X925 5 + the
    3-thread cuOpt on A725 1-3, no EA, X925 6 idle), seeds 0-1, 120 s, the ext harness on every arm, split dev, one
    block per instance x seed: 22 runs in 8 blocks (only what a reading rule reads, D-027's amendments; R3_CHROMATIC x
    all three arms for rule 4). A6F@r3 is A6F@r13x's job under another variant (same config, overrides, harness and
    budget, so the same run hash): its runs re-measure A6F in the same window as A6 and A2, and their run ids never
    equal A6F@r13x's."""
    where = instance_paths(R3_INSTANCES, tables)
    out = []
    for n in R3_INSTANCES:
        arms = ("A6",) + (("A6F",) if n in R3_A6F_INSTANCES else ()) + (("A2",) if n in R3_A2_INSTANCES else ())
        for seed in seeds:
            for arm in arms:
                out.append(_itx(where[n], n, set_, arm, seed, budget, R3_VARIANT, ITX_EXT))
    return _sorted(out)


def c1r_set(a9: str, seeds=C1R_SEEDS, cuopt: str | None = None) -> str:
    """The default set: c1r-<a9>, + -c<tag> with `cuopt`, + -s<seeds> for seeds other than 0-1 (D-034's stage 2 is
    c1r-ysync-ld0-c2610-s23), so no other choice of seeds can take a recorded set's name or file."""
    seeds = tuple(int(s) for s in seeds)
    return (C1R_SET_PREFIX + a9 + (f"-c{cuopt_tag(cuopt)}" if cuopt is not None else "")
            + ("" if seeds == tuple(C1R_SEEDS) else "-s" + "".join(map(str, seeds))))


def c1r_out(a9: str, set_: str | None = None, cuopt: str | None = None, seeds=C1R_SEEDS) -> str:
    """D-030's job file: jobs/<set>.jsonl, the set defaulting to `c1r_set` — so `--set S` without `--out` writes
    jobs/S.jsonl and never overwrites the committed jobs/c1r-<a9>.jsonl (whose sha256 D-030 records)."""
    return f"jobs/{set_ or c1r_set(a9, seeds, cuopt)}.jsonl"


def c1_rerun(a9: str = "ld0", seeds=C1R_SEEDS, budget: float = C1R_BUDGET, set_: str | None = None,
             tables=INSTANCE_TABLES, cuopt: str | None = None) -> list[dict]:
    """D-030: the C1 re-read on the frozen-v2 candidate `a9` — "ld0" (D-026's adopted development default,
    configs/itrea2-dev-rc-3way-ld0.yaml) or "ysync-ld0" (ld0 + D-029's ysync, only if D-029 adopts it and Berk approves
    the combination). D-022's C1 runs again: the 17 development + class-probe instances x {A9@c1r, A6F@c1r} x seeds
    0-1, 120 s, the ext harness, split dev, one block per instance x seed = 68 runs in 34 blocks, set `c1r-<a9>`.
    A9@c1r runs the candidate's file; A6F@c1r is A6F@r13x's job (jobs/itx-r13.jsonl / itx-r13b.jsonl) under another
    label — every field but set / stratum / block / variant / position equal, so the same run hash 82a371305f88 and a
    new run id. Order: the two arms of a block carry explicit positions, A6F first at even seeds and A9 first at odd
    ones (`_alternated`), so each instance runs both orders and the position effect cancels in its seed means (the
    pool's two-arm Williams row, by hash, gives 5 of the 17 instances the same first arm on both seeds); itx-r13 ran
    in Williams order — a stated difference. The A6F jobs of the two candidates' files are the same jobs, so their
    run ids coincide: only one of the two files runs (D-030). The run hashes are pinned (C1R_A9, C1R_A6F_HASH).

    `cuopt` (D-034): the same jobs on another cuOpt version, e.g. "26.10" -> variant `c1rc2610` (labels A9@c1rc2610,
    A6F@c1rc2610, so the run ids differ from the 26.08 runs'), set `c1r-<a9>-c2610` by default, and the job field
    `cuopt` the pool and runner check against the installed cuOpt. The run hashes stay the pinned ones: the version is
    in the label, not in the hash."""
    from itrea.experiments.pair import run_hash
    if a9 not in C1R_A9:
        raise JobError(f"c1r-rerun --a9: one of {', '.join(C1R_A9)} (D-030's candidates), not {a9!r}")
    config, a9_hash = C1R_A9[a9]
    seeds = tuple(int(s) for s in seeds)
    if len(set(seeds)) != len(seeds):
        raise JobError(f"c1r-rerun: repeated seed in {seeds}")
    variant, extra = C1R_VARIANT, {}
    if cuopt is not None:
        variant, extra = f"{C1R_VARIANT}c{cuopt_tag(cuopt)}", dict(cuopt=str(cuopt))
    set_ = set_ or c1r_set(a9, seeds, cuopt)
    names = development_names(tables)
    where = instance_paths(names, tables)
    out = []
    for n in names:
        for seed in seeds:
            common = dict(name=n, stratum=set_, split="dev", block=f"{n}__s{int(seed)}__{set_}", variant=variant,
                          harness=ITX_EXT, **extra)
            out += _alternated(seed, job(where[n], set_, "A6F", seed, budget, config=None, **common),
                               job(where[n], set_, "A9", seed, budget, config=config, **common))
    for j in out:
        want = a9_hash if j["arm"] == "A9" else C1R_A6F_HASH
        got = run_hash(j)
        if got != want:
            raise JobError(f"c1r-rerun: {j['name']} {j['arm']} s{j['seed']} hashes to {got}, not the pinned {want} "
                           f"(the configuration or the harness moved; D-030 pins them)")
    return _sorted(out)


def smoke(instances: list[str], arms, seeds=(0,), budget: float = 5.0, set_: str = "smoke",
          config: str | None = None) -> list[dict]:
    """Toy smoke-test jobs (split "smoke": the only split the pool runs without a lease)."""
    out = []
    for inst in sorted(instances):
        for s in seeds:
            for a in arms:
                out.append(job(inst, set_, a, s, budget, config=config, stratum="toy", split="smoke"))
    return _sorted(out)


# ------------------------------------------------------------------------------------------------------- CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="itrea.experiments.make_jobs", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s1 = sub.add_parser("screen1", help="stage 1: every candidate, seed 900")
    s2 = sub.add_parser("screen2", help="stage 2: seed 901 for stage-1 P(300) >= 0.05 or no solution")
    src = s2.add_mutually_exclusive_group(required=True)
    src.add_argument("--runs", help="datasets/runs.parquet (itrea build-runs): the rule is hardset.stage2_needed")
    src.add_argument("--results", help="a stage-1 table: name, p300 (blank only when infeasible), feasible")
    for p in (s1, s2):
        p.add_argument("--budget", type=float, default=SCREEN_BUDGET)
        p.add_argument("--data", type=Path, default=paths.DATA)
    e1 = sub.add_parser("e1")
    e4 = sub.add_parser("e4")
    e4.add_argument("--configs", nargs="+", required=True)
    e4.add_argument("--default-config", default="configs/itrea2-default.yaml")
    cf = sub.add_parser("confirm")
    cf.add_argument("--arms", default=",".join(CONFIRM_ARMS))
    cf.add_argument("--emphasis")
    cf.add_argument("--ablations", default="", help="comma list of configs/ablations/<name>.yaml names")
    cf.add_argument("--a3r", default="", help="comma list of instance names (default: 8 spread over the strata)")
    cf.add_argument("--seeds", default=",".join(map(str, CONFIRM_SEEDS)))
    for p in (e1, e4, cf):
        p.add_argument("--pool", required=True, help="datasets/hard_pool.csv")
    for p in (e1, cf):
        p.add_argument("--config")
        p.add_argument("--budget", type=float, default=300.0)
    e4.add_argument("--budget", type=float, default=E4_MAX_BUDGET)
    dd = sub.add_parser("d041", help="D-041: two-way development test (9 x seeds 2001/2002 x {A10, A10o, A6F}) or --smoke")
    dd.add_argument("--smoke", action="store_true")
    rt = sub.add_parser("ref-topup", help="D-039: A6F 1 h seed 903 on the 6 PGLib test instances (reference top-up)")
    rt.add_argument("--pool", default="datasets/hard_pool.csv")
    pa = sub.add_parser("part-a", help="D-036 / D-038: part A confirmatory jobs of one look ({A9, A6F} or A0)")
    pa.add_argument("--look", type=int, required=True, choices=(1, 2))
    pa.add_argument("--arms", default="gpu", choices=("gpu", "a0"))
    pa.add_argument("--pool", default="datasets/hard_pool.csv")
    wc = sub.add_parser("w-cuopt", help="D-036 § 3: W_cuOpt labels, A6F seed 902 x 300 s on the 32 test instances")
    wc.add_argument("--pool", default="datasets/hard_pool.csv")
    sm = sub.add_parser("smoke")
    sm.add_argument("--instance", nargs="+", required=True)
    sm.add_argument("--arms", default="A0")
    sm.add_argument("--budget", type=float, default=5.0)
    sm.add_argument("--config")
    b0 = sub.add_parser("backoff0", help="D-018 stage 0: A9 GPU back-off calibration (18 runs)")
    b0.add_argument("--budget", type=float, default=BACKOFF0_BUDGET)
    b0.add_argument("--seed", type=int, default=BACKOFF0_SEED)
    b1 = sub.add_parser("backoff1", help="D-018 stage 1: A9@bo1s (shadow control) vs A9@bo1 + A6 (42 runs per seed)")
    b1.add_argument("--budget", type=float, default=BACKOFF1_BUDGET)
    b1.add_argument("--seeds", default="0,1", help="comma-separated (one window per seed: 0, then 1)")
    for p in (s1, s2, e1, e4, cf, sm, b0, b1, wc, pa, rt, dd):
        p.add_argument("--out", required=True, type=Path)
    b2 = sub.add_parser("backoff2", help="D-023 (amended 2026-10-13): A9@boY (phase Y only) vs A9@bo1s + A6F under "
                                         "D-022's harness on its 11 instances (33 runs per seed)")
    b2.add_argument("--harness", required=True, choices=BACKOFF2_HARNESS,
                    help="D-022's outcome, for both A9 arms: ext (R13 + R14 adopted) or r13-off (rejected: cuOpt's "
                         "default gaps and thread variables); A6F stays ext per D-021 R13 / R6")
    b2.add_argument("--seeds", default="0,1", help="comma-separated (default 0,1: jobs/backoff2.jsonl)")
    b2.add_argument("--instances", default=BACKOFF2_AMENDED,
                    help=f"{BACKOFF2_AMENDED} (default): the 11 of D-023's amendment of 2026-10-13 "
                         "(analysis.backoff.STAGE1Y); stage1: D-018 stage 1's 14 (D-023 as first written); or "
                         "comma-separated development instance names")
    b2.add_argument("--budget", type=float, default=BACKOFF2_BUDGET)
    b2.add_argument("--out", required=True, type=Path)
    rf = sub.add_parser("itx-r13f", help="D-022's INCONCLUSIVE follow-up: the named instances x seeds 2-3 x itx-r13's "
                                         "three arms, set itx-r13f (6 runs per instance)")
    rf.add_argument("--instances", required=True,
                    help="comma-separated: the instances the seeds 0-1 report names, or 'all' when it names none")
    rf.add_argument("--out", required=True, type=Path)
    mf = sub.add_parser("mipfeas-cal", help="D-020: the MIPfeas calibration, A6m on 30 sampled MIPLIB instances (30 runs)")
    mf.add_argument("--budget", type=float, default=MIPFEAS_BUDGET)
    mf.add_argument("--seed", type=int, default=MIPFEAS_SEED)
    mf.add_argument("--data", type=Path, default=paths.DATA)
    mf.add_argument("--out", type=Path, default=paths.ROOT / MIPFEAS_CAL_OUT)
    itx_help = {"m1": "D-021 M1 smoke: 3 dev instances x {A9, A6F, A2F} ext + A6F env kept, 120 s (12 runs)",
                "m2": "D-021 M2 soak: comp21-2idx, neos-4763324-toguru x {A9, A6F} ext, 600 s, AB / BA (4 runs)",
                "m3": "D-021 M3 memory probe: 8 instances x A6F at cuOpt RMM 40 / host 40, 600 s (8 runs)",
                "m4": "D-021 M4 calibration: D-020's 30 x A6F ext, 600 s, set mipfeas (30 runs)",
                "m5": "D-021 M5 A9 preview: the 15 dev / class-probe instances in the 233 x A9 ext, 600 s (15 runs)",
                "r13": "D-021 R13 + R14 test: 17 x seeds 0-1 x {A9 ext without R13/R14, A9 ext, A6F ext}, 120 s "
                       "(102 runs)"}
    itx_help.update({
        "a0": "D-021 A0 (SCIP alone, itx1 harness): the 233 minus the does-not-fit list x 600 s, seed 2000, H_cu ∪ "
              "W_SCIP unseen first (230 runs; 4 CPU lanes: --layout screen --cpu-lanes 4); --select d024: only "
              "those (71 on D-035's strata; 81 on 26.08's), v1's stage-1 first (15; 25 on 26.08) (D-024 (f)); "
              "--select stage1: those 15 (25); --instances: only the named ones; never overwrites an existing "
              "file under jobs/ without --force",
        "m6": "D-021 M6: 14 development loads x 600 s + 3 measured x 60 s beside 3 busy lanes (17 runs; "
              "--layout screen --cpu-lanes 4)",
        "m6a": "D-021 M6's reference: the 3 measured instances x 60 s alone (3 runs; --layout screen --cpu-lanes 1)"})
    itx = {k: sub.add_parser(f"itx-{k}", help=h) for k, h in itx_help.items()}
    for k, p in itx.items():
        p.add_argument("--out", type=Path, default=None if k == "a0" else paths.ROOT / ITX_OUT[k],
                       help=f"default {ITX_OUT[k]}" + (" (--select d024: jobs/itx-a0-81.jsonl; --select stage1 "
                                                      "and --instances need an explicit --out; the committed files "
                                                      "are D-021's 26.08 selection and are not overwritten without "
                                                      "--force: give a new --out)" if k == "a0" else ""))
        if k in ("m3", "m4", "m5", "a0"):
            p.add_argument("--data", type=Path, default=paths.DATA)
        if k == "a0":
            p.add_argument("--strata", type=Path, default=None,
                           help="default datasets/mipfeas_strata.csv (D-035); the committed job files were written "
                                "from datasets/mipfeas_strata_2608.csv")
            p.add_argument("--select", choices=tuple(ITX_A0_SELECT), default="all",
                           help="all: the 230 (D-021), H_cu ∪ W_SCIP unseen first (71 on D-035's strata, 81 on "
                                "26.08's); d024: only those 71 (81), v1's stage-1 15 (25) first (D-024 (f), Berk "
                                "2026-10-13); stage1: only the 15 (25) (D-024 (f), no hint)")
            p.add_argument("--instances", default=None,
                           help="comma-separated: keep only these instances of the selection (same jobs and run ids), "
                                "e.g. an A0 run a reading lacks")
            p.add_argument("--force", action="store_true",
                           help="overwrite an existing job file under jobs/ (the committed files record what A0 ran)")
    r1 = sub.add_parser("r1-bsync", help="R1 (D-025): 5 instances x seeds 0-1 x {A9@<variant>, A9@r1ctl = the "
                                         "same-day development default}, ext, 120 s (20 runs)")
    r1.add_argument("--control", required=True, choices=tuple(R1_CONTROLS),
                    help="D-023's verdict: r13x (boY not adopted: A9@r13x's configuration) or boY (adopted: A9@boY's; "
                         "the treatment is then boY + the variant)")
    r1.add_argument("--variant", default="bsync", choices=R1_VARIANTS,
                    help="bsync (default), or a pre-stated fallback of D-025: bnice (a, renice) or ysync (b, yield)")
    r1.add_argument("--seeds", default="0,1")
    r1.add_argument("--set", dest="set_", default=None, help="default r1-<variant>; a rerun gets a set of its own")
    r1.add_argument("--out", type=Path, default=None, help="default jobs/r1-<variant>.jsonl")
    r2 = sub.add_parser("r2-ld", help="R2 (D-026): {A9@r2ld, A9@r2ctl} x item_placement_9903, sing44 x seeds 0-3 + "
                                      "ca, glass4, kumeu x seeds 0-1, ext, 120 s (28 runs)")
    r2.add_argument("--base", required=True, choices=tuple(R2_BASES),
                    help="A9's default after D-025's verdict: bsync / boY-bsync (R1 adopted; --nice or --ea-cpu "
                         "required), or r13x / boY (not adopted: the fallback ld0 at nice 0)")
    nice = r2.add_mutually_exclusive_group()
    nice.add_argument("--nice", type=int, choices=R2_NICE, default=None,
                      help="the decoder's nice against the host (D-026's rule; required with a bsync base unless "
                           "--ea-cpu is given)")
    nice.add_argument("--ea-cpu", type=float, default=None,
                      help="D-025's measured EA self-CPU per wall-second on item_placement_9903 (the mean of its two "
                           "treatment runs): D-026's rule picks the nice (< 0.5 -> 10, else 0)")
    r2.add_argument("--set", dest="set_", default=None, help="default r2-ld; a rerun gets a set of its own")
    r2.add_argument("--out", type=Path, default=None, help="default jobs/r2-ld.jsonl")
    v1 = sub.add_parser("itx-v1", help="D-021 v1 external tier T1..T5 ({A9, A6F} x seed 2000; T4 the panel at 2001; "
                                       "T5 live A2F on the panel), itx1 harness, 600 s, split ext")
    v1.add_argument("--tier", required=True, choices=ITX_TIERS)
    v1.add_argument("--cuopt", default=ITX_CUOPT, help=f"cuOpt version tag (default {ITX_CUOPT}: set itx-t<k>, "
                                                        f"variant v1c2610; another version: set itx-t<k>-c<tag>)")
    v1.add_argument("--a9-config", default=ITX_A9_FROZEN,
                    help=f"A9's configuration (default {ITX_A9_FROZEN}, the C1 freeze registered with prereg-v2; the "
                         f"pool refuses any other)")
    v1.add_argument("--strata", type=Path, default=None, help="default datasets/mipfeas_strata.csv")
    v1.add_argument("--data", type=Path, default=paths.DATA)
    v1.add_argument("--out", type=Path, required=True, help="no default: the v1 files are written when 26.10 is in")
    r3 = sub.add_parser("r3-diag", help="C1 diagnosis R3 (D-027 as amended): comp21, toguru, doon x {A6@r3, A2@r3} "
                                        "+ toguru, doon x A6F@r3 + chromaticindex1024-7 x {A6@r3, A6F@r3, A2@r3}, "
                                        "ext, 120 s, seeds 0-1 (22 runs)")
    r3.add_argument("--out", type=Path, default=paths.ROOT / R3_OUT, help=f"default {R3_OUT}")
    c1r = sub.add_parser("c1r-rerun", help="D-030: the C1 re-read on the frozen-v2 candidate — the 17 development + "
                                           "class-probe instances x {A9@c1r, A6F@c1r} x seeds 0-1, ext, 120 s, set "
                                           "c1r-<a9> (68 runs)")
    c1r.add_argument("--a9", required=True, choices=tuple(C1R_A9),
                     help="the candidate: ld0 (D-026's adopted default) or ysync-ld0 (ld0 + D-029's ysync; only if "
                          "D-029 adopts it and Berk approves the combination)")
    c1r.add_argument("--set", dest="set_", default=None, help="default c1r-<a9> (c1r-<a9>-c<tag> with --cuopt)")
    c1r.add_argument("--cuopt", default=None, help="D-034: the cuOpt version (YY.MM, e.g. 26.10): variant c1rc<tag>, "
                                                   "job field cuopt; default: none (D-030's jobs, cuOpt 26.08)")
    c1r.add_argument("--seeds", default=",".join(map(str, C1R_SEEDS)), help="comma-separated (default 0,1)")
    c1r.add_argument("--out", type=Path, default=None, help="default jobs/<set>.jsonl (jobs/c1r-<a9>.jsonl without "
                                                            "--set)")
    a = ap.parse_args(argv)
    try:
        if a.cmd == "screen1":
            jobs = screening_stage1(candidates(a.data), a.budget)
        elif a.cmd == "screen2":
            if a.runs:
                jobs = screening_stage2_names(stage2_from_runs(a.runs), candidates(a.data), a.budget)
            else:
                jobs = screening_stage2(read_rows(a.results), candidates(a.data), a.budget)
        elif a.cmd == "e1":
            jobs = e1_jobs(read_pool(a.pool, "tuning"), a.config, a.budget)
        elif a.cmd == "e4":
            jobs = e4_jobs(read_pool(a.pool, "tuning"), a.configs, a.default_config, a.budget)
        elif a.cmd == "d041":
            jobs = d041_dev(smoke=a.smoke)
        elif a.cmd == "ref-topup":
            jobs = ref_topup(a.pool)
        elif a.cmd == "part-a":
            jobs = part_a_look(a.look, a.pool, a.arms)
        elif a.cmd == "w-cuopt":
            jobs = w_cuopt_labels(a.pool)
        elif a.cmd == "confirm":
            jobs = confirmatory(read_pool(a.pool, "test"), a.config, tuple(x for x in a.arms.split(",") if x),
                                tuple(int(x) for x in a.seeds.split(",")), a.budget, emphasis=a.emphasis,
                                a3r=[x for x in a.a3r.split(",") if x] or None,
                                ablations=tuple(x for x in a.ablations.split(",") if x))
        elif a.cmd == "backoff0":
            jobs = backoff_stage0(a.budget, a.seed)
        elif a.cmd == "backoff1":
            jobs = backoff_stage1(tuple(int(x) for x in a.seeds.split(",") if x), a.budget)
        elif a.cmd == "backoff2":
            sel = a.instances if a.instances in (BACKOFF2_AMENDED, "stage1") else \
                [x for x in a.instances.split(",") if x]
            jobs = backoff2(tuple(int(x) for x in a.seeds.split(",") if x), a.harness, a.budget, instances=sel)
        elif a.cmd == "itx-r13f":
            jobs = itx_r13_followup([x for x in a.instances.split(",") if x])
        elif a.cmd == "mipfeas-cal":
            jobs = mipfeas_calibration(a.budget, a.seed, data=a.data)
        elif a.cmd == "itx-m1":
            jobs = itx_m1()
        elif a.cmd == "itx-m2":
            jobs = itx_m2()
        elif a.cmd == "itx-m3":
            jobs = itx_m3(data=a.data)
        elif a.cmd == "itx-m4":
            jobs = itx_m4(data=a.data)
        elif a.cmd == "itx-m5":
            jobs = itx_m5(data=a.data)
        elif a.cmd == "itx-r13":
            jobs = itx_r13()
        elif a.cmd == "itx-a0":
            inst = None if a.instances is None else [x.strip() for x in a.instances.split(",") if x.strip()]
            jobs = itx_a0(a.strata, data=a.data, select=a.select, instances=inst)
            if a.out is None and (a.select == "stage1" or inst is not None):
                # jobs/itx-a0-25.jsonl names D-024 (f)'s 26.08 count (15 on D-035's strata); a subset needs its own name
                raise JobError(f"itx-a0 --select {a.select}" + (" --instances" if inst is not None else "")
                               + " needs an explicit --out")
            a.out = a.out or paths.ROOT / ITX_A0_SELECT[a.select]
            _refuse_committed_overwrite(a.out, a.force)
        elif a.cmd == "itx-m6":
            jobs = itx_m6()
        elif a.cmd == "itx-m6a":
            jobs = itx_m6a()
        elif a.cmd == "itx-v1":
            jobs = itx_v1(a.tier, a.cuopt, a.strata, a.a9_config, data=a.data)
        elif a.cmd == "r1-bsync":
            jobs = r1_bsync(a.control, a.variant, tuple(int(x) for x in a.seeds.split(",") if x), set_=a.set_)
            a.out = a.out or paths.ROOT / r1_out(a.variant)
        elif a.cmd == "r2-ld":
            nv = r2_nice(a.ea_cpu) if a.ea_cpu is not None else a.nice
            jobs = r2_ld(a.base, nv, set_=a.set_ or R2_SET)
            a.out = a.out or paths.ROOT / R2_OUT
        elif a.cmd == "r3-diag":
            jobs = r3_diag()
        elif a.cmd == "c1r-rerun":
            seeds = tuple(int(x) for x in a.seeds.split(","))
            jobs = c1_rerun(a.a9, seeds=seeds, set_=a.set_, cuopt=a.cuopt)
            a.out = a.out or paths.ROOT / c1r_out(a.a9, a.set_, a.cuopt, seeds)
        else:
            jobs = smoke(a.instance, tuple(a.arms.split(",")), budget=a.budget, config=a.config)
    except (JobError, OSError, KeyError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    write_jobs(jobs, a.out)
    blocks = len({(j["set"], j["block"]) for j in jobs})
    print(f"{a.out}: {len(jobs)} jobs in {blocks} blocks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
