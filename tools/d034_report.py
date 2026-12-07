"""D-034 report: frozen-v2 re-read on cuOpt 26.10 — C1's set (the 17 development + class-probe instances x {A9, A6F},
120 s, harness ext, each block in one window) run again unchanged but for cuOpt (26.08 -> 26.10), two seeds first and
four on a hint (vault `50-decisions/D-034 …`, as revised before any run on 2026-10-30; Berk 2026-10-30: "cuopt new
version is officially stable and we can rerun experiments with the updated version"). The A9 configuration is
frozen-v2's (`configs/itrea2-dev-rc-3way-ysync-ld0.yaml` = `configs/frozen-v2.yaml`, A9 run hash f345de0ab936); A6F is
A6F@r13x's job (82a371305f88). The rules are D-034's "Validity", "Rules" and "Outcomes" sections, fixed before any run;
they reuse D-022's hint and guard (`tools/d022_report.py`) and C1's six validity legs (`tools/c1r_report.py`, as
`tools/d031_report.py` reads them). Nothing here adopts or re-tunes anything; what follows each outcome is Berk's
decision (D-034 § Outcomes).

Usage (repository root, after `itrea build-runs`; untimed analysis, pinned: OMP_NUM_THREADS=1 nice -n 19
taskset -c 10-14):

    OMP_NUM_THREADS=1 .venv/bin/python tools/d034_report.py [--failed both|exclude|keep] [--json out]
        [--runs datasets/runs.parquet] [--root .] [--stage1-json logs/d034-stage1.json]
        [--incumbents datasets/incumbents_checked.parquet] [--due]
    itrea d034-report …                       (the same, through the entry point)

Save the stage-1 reading when it is read with `--json logs/d034-stage1.json` (D-034 § Rules); the final reading compares
its seeds 0-1 half with that file (`--stage1-json`, default `logs/d034-stage1.json` under --root when it exists).
`--due`: the reading is due (e.g. the window planned for stage 1 has ended) — an INCOMPLETE stage 1 is then § Outcomes
(e); without it an INCOMPLETE stage 1 has no outcome yet.

The runs (D-034 § The runs): stage 1 = set `c1r-ysync-ld0-c2610` (seeds 0-1, `jobs/c1r-ysync-ld0-c2610.jsonl`),
stage 2 = set `c1r-ysync-ld0-c2610-s23` (seeds 2-3, `jobs/c1r-ysync-ld0-c2610-s23.jsonl`), 68 runs each, labels
A9@c1rc2610 and A6F@c1rc2610 (make_jobs variant `c1rc2610`). Expected run ids (`job_pins`): when a stage's job file
exists under --root and hashes to D-034's sha256 pin, the ids are taken from that file (`pair.run_id_for`, as the pool
computes them; every run hash checked against the pinned literals); a writer (`make_jobs.c1_rerun("ysync-ld0", …,
cuopt="26.10")`) whose output drifted from the pin is then a note, not an exit. A file that exists and hashes otherwise
is refused (exit 2); without the file the ids are the writer's, which must still hash to the pin (else exit 2).

Reads `datasets/runs.parquet` (`pt` = P(120), `status`, `crashed`, `attempt`, `run_dir`, `harness`,
`cuda_compiled_on_clock`, `window_id`, `block_void`, `cuopt_t_first` / `cuopt_t_first_event`, `exit_codes`,
`beats_ref`), `datasets/incumbents_checked.parquet` (`run_id`, `beats_ref`: the count of incumbents that beat the
reference), each run's `run.json` (`config.harness`, `compiled_on_clock_cuda`, `cupy_cache`, `env.versions.cuopt`,
`env.kernel`, `env.gpu.driver`, `processes[role cuopt]` `cmd` / `stopped_by_runner`, `exit_codes`),
`cuopt.summary.json` (`versions.cuopt`, `overrun_s`), `cuopt.events.jsonl` (incumbents marked `late`),
`solver.summary.json` (`versions`) and, for A9, `ea.summary.json` (`versions`; the rest as `tools/c1r_report.py` reads
it); A0's runs of sets `dev` / `classprobe` (seeds 0-1, earlier days: vs SCIP alone, reported); D-030's / D-031's runs
(sets `c1r-ysync-ld0` seeds 0-1, `c1r-ysync-ld0-s23` seeds 2-3, A9@c1r / A6F@c1r on cuOpt 26.08: the cross-day table and
the 26.08 numbers re-scored, reported); each set's `void.jsonl` (beside).

Validity (gating; per set, 68 runs each; D-034 § Validity):
  - C1's six legs exactly as `tools/c1r_report.py` reads them (`read_set`, d031_report's function with these labels):
    complete (68 of 68, each with P(120)); harness ext; config (each run id its job's); no compile on the clock (the
    project's CUDA cache on every run, the CuPy cache on A9); window (the two runs of a block in one window); flag (A9's
    CUDA flag `yield` set, verified and held);
  - version (`version_state`), per run, every condition required: (1) the cuOpt process's command in run.json
    `processes` (role cuopt, `cmd`) carries `--expect-cuopt 26.10` and its interpreter (the argument before
    `-m itrea.solvers.cuopt_run`) ends with `venvs/itrea-cuopt2610/bin/python`; (2) run.json `env.versions.cuopt` is
    exactly "26.10.0"; (3) where `cuopt.summary.json` holds `versions.cuopt`, it is exactly "26.10.00". No summary, or a
    summary without `versions.cuopt` (the runner stopped cuOpt after a partner's proof; a crash before the version was
    written): the run passes on (1)-(2) and is counted as "version from the command line" (the VALIDITY line prints the
    count; the cause is noted). Exact strings: any pre-release (e.g. 26.10.0a294) fails;
  - unchanged partners (`partners_state`), per run, every condition required: every A9 run's `ea.summary.json`
    `versions` has cupy 14.2.0, numpy 2.4.6, scipy 1.18.1, numba 0.64.0, highspy 1.15.1, pyscipopt 6.2.1,
    cuda_runtime 13020, cuda_driver 13000 (exact, type included); every run's `solver.summary.json` `versions`, where
    present, has pyscipopt 6.2.1 and scip "10.0"; run.json `env.kernel` is 6.17.0-1031-nvidia and `env.gpu.driver`
    580.173.02. A failed A9 run without an EA summary is noted, not charged (as the flag leg reads it). The four-seed
    reading is computed only if both stages show the same partner values (`partners_same`).
  Verdicts per set: VALID when every leg passes; INVALID when any leg other than completeness fails (the set and the leg
  named; no rule is read on that set); otherwise INCOMPLETE (n of 68).

Rules (D-034 § Rules; P̄(i, arm) = the mean of P(120) over the reading's seeds, each seed weighted equally):
  1. HINT present iff the ratio of means of P(120), A9@c1rc2610 / A6F@c1rc2610, over the FIXED 11 (D-022's
     C1_INSTANCES; not re-selected) is <= 0.95; INCOMPLETE while a run is missing; futility-only (D-024 rule 2). Beside
     the HINT line: the same ratio without the instances where both arms have P = 1 on every seed, and their count.
  2. GUARD holds iff the mean bounded d of A9 vs A6F on the seed means over all 17 is >= -0.05 (both P = 1 at d = 0);
     INCOMPLETE while a run is missing.
     Both by D-022's own `c1_hint` / `c1_guard` on the rows relabelled to D-022's labels (`_relabel`), behind this
     report's completeness gate (seeds 2-3 renumbered 0-1 for D-022's own check: `renumbered`).
  3. FLOOR: AT FLOOR iff A6F@c1rc2610 has P̄ < 0.10 on at least 6 of the fixed 11 on the result's seeds. It selects
     outcome (c) and never changes the HINT or the gate.
  STAGE-2 GATE (`gate`), read on stage 1 only at 68 of 68: INCOMPLETE stage 1 -> not read, its missing blocks run first;
  OPEN iff stage 1 is VALID and (i) its HINT is present or (ii) W_cu(26.10) (the 17 with A6F P̄ >= 0.5 on seeds 0-1)
  has at least 3 instances with A6F P̄ < 1 and the ratio of means A9 / A6F over W_cu(26.10) on seeds 0-1 is <= 0.95
  (futility-only, optimistic: selected and gated on the same seeds) — the line names the condition(s) that opened it;
  CLOSED otherwise (stage 1's reading is the result; a stage 2 run after a closed gate is labelled "after a closed
  gate", printed beside and cannot change the outcome).
  FINAL READING (seeds 0-3) only once stage 2 is complete (68 of 68) and VALID with stage 1 VALID and the same partner
  values; until then "FINAL READING: INCOMPLETE (n of 136)" and every reported block stays on seeds 0-1. HINT, GUARD and
  FLOOR on four-seed means; on the hint line, the seeds 2-3-alone ratio (the unbiased stage-2-only figure); "present on
  four seeds, absent on seeds 2-3 alone" when it is > 0.95 while the four-seed ratio is <= 0.95. Its seeds 0-1 half is
  compared with the saved stage-1 JSON: every difference printed (per instance P̄ per arm, hint ratio, guard); a move on
  ca__Scenario400_reserves_1 is its provisional reference's re-scoring, anything else goes to the journal first.
  OUTCOMES (`result`): on the result's seeds (0-3 when the gate is OPEN and the final reading is read, else 0-1), the
  first match in the order (e) stage 1 INVALID, or INCOMPLETE when due (--due); (d) GUARD fails; (c) AT FLOOR; (b) HINT
  absent; (a) HINT present and GUARD holds. Gate OPEN and stage 2 not read: the result is stage 1's reading labelled
  "two seeds; stage 2 owed", (a) cannot apply (first match among (e), (d), (c), (b), else "none: stage 2 owed").
  Reported, not criteria (on the result's seeds unless stated):
  - D-013 terms vs cuOpt alone on the fixed 11 (`d022_report.c1_interim`'s block) and vs SCIP alone (A0, dev /
    classprobe, seeds 0-1, earlier days) on SCIP's weak set among the 17;
  - per instance: P̄ per arm, d, and the count of incumbents that beat the reference (`beats_ref`; from
    incumbents_checked.parquet, else the run table's per-run flag, else "not available");
  - W_cu(26.10), selected on seeds 0-1, evaluated on seeds 2-3 ONLY (ratio of means and D-013 terms) once the final
    reading is read; with stage 1 only it is printed, not evaluated. Fewer than 3 instances, or every member with both
    arms at P̄ = 1: printed without a ratio. The instances that left / entered relative to the fixed 11;
  - 26.08 -> 26.10, cross-day, descriptive: per instance and in the means over the fixed 11 and the 17, A6F@c1r ->
    A6F@c1rc2610 and A9@c1r -> A9@c1rc2610; crashed cells marked;
  - D-031's 26.08 four-seed numbers re-scored on this run table, beside D-031's published values (HINT 0.798 / GUARD
    +0.045; seeds 2-3 alone 0.787 / +0.034);
  - chromaticindex1024-7: cuOpt's first incumbent in A6F and in A9 per seed, S_first = t(A9) / t(A6F); a run that
    exists but has no cuOpt incumbent counts t = ∞ and S_first = ∞ (never NaN; NaN only for a missing run);
  - comp21-2idx: cuOpt-alone runs per seed with status and exit code;
  - late and overrun cuOpt incumbents per arm: runs with an incumbent recorded only at the end (`cuopt.events.jsonl`
    `late`), cuOpt's time-limit overrun (`cuopt.summary.json` `overrun_s`); "not recorded" where no trace has them.
  Failed runs are outcomes of their arm (D-002 §6): the `keep` reading leads; `exclude` is printed beside. The output
  opens with the verdict lines (VALIDITY of both stages, HINT, GUARD, FLOOR, STAGE-2 GATE, FINAL, RESULT), then the
  details.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from itrea.analysis import c1_devtests as C
from itrea.analysis.backoff import RunView
from itrea.analysis.stats import effect_d
from itrea.experiments import make_jobs as mj
from itrea.experiments import pair
from itrea.paths import DATASETS, ROOT

_spec = importlib.util.spec_from_file_location("d031_report_for_d034",
                                               Path(__file__).resolve().parent / "d031_report.py")
D31 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(D31)
R, D22 = D31.R, D31.D22

A9C = D31.A9C                                           # "ysync-ld0": frozen-v2's configuration (D-033)
CONFIG, A9_HASH, A6F_HASH = D31.CONFIG, D31.A9_HASH, D31.A6F_HASH   # pinned literals (D-030 / D-031 / D-034)
CUOPT = "26.10"                                         # the job field and the --expect-cuopt value
VARIANT = f"{mj.C1R_VARIANT}c{mj.cuopt_tag(CUOPT)}"     # c1rc2610
A9, A6F = f"A9@{VARIANT}", f"A6F@{VARIANT}"             # A9@c1rc2610, A6F@c1rc2610
LABELS = (A9, A6F)
SET_1, SET_2 = "c1r-ysync-ld0-c2610", "c1r-ysync-ld0-c2610-s23"   # stage 1 (seeds 0-1), stage 2 (seeds 2-3)
SEEDS_1, SEEDS_2 = (0, 1), (2, 3)
SEEDS = SEEDS_1 + SEEDS_2
STAGES = ((SET_1, SEEDS_1), (SET_2, SEEDS_2))
# the committed job files and their sha256 as D-034 § The runs records them (written 2026-10-30, before any run)
JOB_FILES = {SET_1: ("jobs/c1r-ysync-ld0-c2610.jsonl",
                     "49862375fccb0df306ace22d1e4ea6ea8e740b53bc90f9c460ea9bda5cb4c76d"),
             SET_2: ("jobs/c1r-ysync-ld0-c2610-s23.jsonl",
                     "71d614c0a9353f6710317b250d7e83f9e7902e0b1d40b286d7c611f57178e93d")}
OLD_A9, OLD_A6F = R.A9, R.A6F                           # A9@c1r, A6F@c1r: the same jobs on cuOpt 26.08 (D-030, D-031)
OLD_SETS = {SEEDS_1: D31.SET_01, SEEDS_2: D31.SET_23}   # c1r-ysync-ld0 (10-15 / 10-16), c1r-ysync-ld0-s23 (10-16)
BUDGET = R.BUDGET
C1_INSTANCES = R.C1_INSTANCES                           # the fixed 11 (D-022 second amendment; not re-selected)
# D-034 § Validity, the version leg: exact strings (a pre-release fails) and the 26.10 interpreter
ENV_CUOPT = "26.10.0"                                   # run.json env.versions.cuopt (the package metadata)
SUMMARY_CUOPT = "26.10.00"                              # cuopt.summary.json versions.cuopt (cuopt.__version__)
INTERPRETER = ("venvs", "itrea-cuopt2610", "bin", "python")   # the cuOpt command's interpreter ends with these parts
CUOPT_MODULE = "itrea.solvers.cuopt_run"
# D-034 § Validity, the unchanged-partners leg: phase 1's values
PARTNERS_EA = dict(cupy="14.2.0", numpy="2.4.6", scipy="1.18.1", numba="0.64.0", highspy="1.15.1", pyscipopt="6.2.1",
                   cuda_runtime=13020, cuda_driver=13000)
PARTNERS_SOLVER = dict(pyscipopt="6.2.1", scip="10.0")
KERNEL, GPU_DRIVER = "6.17.0-1031-nvidia", "580.173.02"
LEGS = R.LEGS + ("version", "partners", "git")          # C1's six legs + D-034's three (git: § Validity, code fixed)
FLOOR_P, FLOOR_N = 0.10, 6                              # FLOOR: A6F P̄ < 0.10 on at least 6 of the fixed 11
W_MIN = 3                                               # gate (ii) / W_cu's ratio: at least 3 instances
TO_D022 = {A9: D22.TREAT, A6F: D22.A6F}                 # D-022's functions read these labels
FROM_D022 = {v: k for k, v in TO_D022.items()}
CHROMATIC, COMP21, CA = "chromaticindex1024-7", "comp21-2idx", "ca__Scenario400_reserves_1"
N_SET, N_ALL = 68, 136
STAGE1_JSON = "logs/d034-stage1.json"
D031_PUBLISHED = {"four": (0.798, 0.045), "s23": (0.787, 0.034)}   # D-031 § Result (keep reading): HINT, GUARD
OUTCOMES = {                                            # D-034 § Outcomes: (reading, what it means, default next step)
    "e": ("stage 1 INVALID, or INCOMPLETE when the reading is due", "no rule is read",
          "the failing leg goes to Berk; missing blocks run first"),
    "d": ("GUARD fails", "the mean bounded d of A9 vs A6F over the 17 is below -0.05 (development, descriptive)",
          "as (b), with the per-instance losses listed"),
    "c": ("AT FLOOR", "cuOpt 26.10 alone is near-best early on a majority of the fixed 11",
          "Berk is asked; nothing in v1 starts until he answers. cuOpt's weak cases are read on v1's H_cu (D-021), not "
          "on the fixed 11"),
    "b": ("HINT absent (the result's seeds)", "the futility gate stops the line on 26.10: no hint on cuOpt's "
          "26.08-weak set", "no v1 run starts until Berk answers; he is asked the same day (question panel) with "
          "these numbers"),
    "a": ("HINT present, GUARD holds", "the futility gate passes on 26.10: over the fixed 11 the ratio of mean P(120) "
          "A9 / A6F is <= 0.95, and the mean bounded d over the 17 is >= -0.05 (development, descriptive; it shows no "
          "gain)", "frozen-v2 carries to prereg-v2 on 26.10 unchanged (#32); README and paper get a 26.10 addendum "
          "beside the 26.08 numbers")}
OPTIONS = ("Berk's options under (b), (c) and (d): run v1 as planned; run v1 with the cuOpt-side targets reported as "
           "exploratory and the SCIP-side targets primary; develop the two-way exchange first (#35)")
BERK = ("nothing here adopts or re-tunes anything: what follows each outcome is Berk's decision (D-034 § Outcomes); "
        "the 26.08 result stays reported as measured, labelled with its cuOpt version")


def development_instances() -> list[str]:
    return R.development_instances()


# ----------------------------------------------------------------------------------------------- the job files
def jobs_for(set_: str) -> list[dict]:
    """One stage's 68 jobs: one call of D-030's writer with cuopt "26.10" (D-034 § The runs), make_jobs' candidate
    table checked against D-030's pins (`d031_report.pinned`) and every job's configuration, run hash, label and
    `cuopt` field against D-034's."""
    D31.pinned()
    seeds = dict(STAGES)[set_]
    jobs = mj.c1_rerun(A9C, seeds=seeds, set_=set_, cuopt=CUOPT)
    for j in jobs:
        want = (CONFIG, A9_HASH) if j["arm"] == "A9" else (None, A6F_HASH)
        got = (j.get("config"), pair.run_hash(j))
        if got != want or pair.arm_label(j) not in LABELS or j.get("cuopt") != CUOPT:
            raise ValueError(f"{j['name']} {j['arm']} s{j['seed']}: (config, run hash) {got}, label "
                             f"{pair.arm_label(j)}, cuopt {j.get('cuopt')!r} — not D-034's {want}, {LABELS}, {CUOPT}")
    return jobs


def _ids(jobs: list[dict], set_: str, source: str) -> dict:
    """{(instance, label, seed): run id} of one stage's jobs (`pair.run_id_for`, as the pool computes the ids), each
    job's set, seed, label, `cuopt` field, configuration and run hash checked against D-034's pins (ValueError
    otherwise: the jobs no longer map to D-034's runs)."""
    seeds = dict(STAGES)[set_]
    out = {}
    for j in jobs:
        want = (CONFIG, A9_HASH) if j.get("arm") == "A9" else (None, A6F_HASH)
        got = (j.get("config"), pair.run_hash(j))
        lab = pair.arm_label(j)
        if got != want or lab not in LABELS or j.get("cuopt") != CUOPT or j.get("set") != set_ \
                or int(j.get("seed", -1)) not in seeds:
            raise ValueError(f"{source}: {j.get('name')} {j.get('arm')} s{j.get('seed')}: set {j.get('set')!r}, "
                             f"(config, run hash) {got}, label {lab}, cuopt {j.get('cuopt')!r} — not D-034's {set_}, "
                             f"{want}, {LABELS}, {CUOPT}")
        out[(j["name"], lab, int(j["seed"]))] = pair.run_id_for(j)
    if len(out) != N_SET or len(set(out.values())) != N_SET:
        raise ValueError(f"{source}: {len(jobs)} jobs, {len(out)} keys, {len(set(out.values()))} run ids (want 68)")
    return out


def expected(set_: str) -> dict:
    """{(instance, label, seed): run id} of one stage's jobs as the writer makes them."""
    return _ids(jobs_for(set_), set_, "make_jobs.c1_rerun")


def _writer_bytes(jobs: list[dict]) -> bytes:
    """The bytes `make_jobs.write_jobs` writes for `jobs` (one JSON object per line)."""
    return "".join(json.dumps(j) + "\n" for j in jobs).encode()


def job_pins(root: Path = ROOT) -> dict:
    """D-034's sha256 pins and each stage's expected ids. A job file under `root` that hashes to the pin is the source
    of the ids (from the file; the writer's drift is a note, not an exit); a file that hashes otherwise is refused
    (ValueError -> exit 2); without the file the writer's ids are used, which must still hash to the pin."""
    out = {}
    for set_, (rel, want) in JOB_FILES.items():
        try:
            w = hashlib.sha256(_writer_bytes(jobs_for(set_))).hexdigest()
            drift = None if w == want else \
                f"make_jobs' writer now writes sha256 {w[:12]}…, not D-034's pin {want[:12]}…"
        except (ValueError, mj.JobError) as e:
            drift = f"make_jobs' writer no longer writes D-034's jobs ({e})"
        p = Path(root) / rel
        if p.exists():
            h = D31.sha256(p)
            if h != want:
                raise ValueError(f"{p}: sha256 {h} differs from D-034's pin {want} — not the job file D-034 fixed; "
                                 "refusing to read")
            jobs = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
            out[set_] = dict(state="same", source="file", sha256=h, drift=drift, expected=_ids(jobs, set_, str(p)),
                             text=f"{rel} sha256 {h[:12]}… = D-034's; expected ids from the file"
                             + (f"; note (not an exit): {drift}" if drift else ""))
            continue
        if drift:
            raise ValueError(f"{rel} absent under {root} and {drift}: no pinned source of the expected ids; refusing "
                             "to read")
        out[set_] = dict(state="absent", source="writer", drift=None, expected=expected(set_),
                         text=f"{rel} absent under {root}: expected ids from the writer, whose output hashes to "
                         f"D-034's pin {want[:12]}…")
    return out


# ----------------------------------------------------------------------------------------------- the version leg
def _cuopt_process(rj: dict) -> dict:
    procs = rj.get("processes") if isinstance(rj.get("processes"), list) else []
    return next((p for p in procs if isinstance(p, dict) and p.get("role") == "cuopt"), {})


def _expect_flag(cmd) -> str | None:
    """The value after `--expect-cuopt` in the cuOpt process's command line (the runner's record), None without it."""
    if not isinstance(cmd, list) or cmd.count("--expect-cuopt") != 1:     # absent or ambiguous
        return None
    i = cmd.index("--expect-cuopt")
    return str(cmd[i + 1]) if i + 1 < len(cmd) else None


def _interpreter(cmd) -> str | None:
    """The interpreter of the cuOpt process: the argument before `-m itrea.solvers.cuopt_run` in its command line (the
    runner's record: `[systemd-run …, taskset, -c, <cores>, <interpreter>, -m, itrea.solvers.cuopt_run, …]`)."""
    if not isinstance(cmd, list):
        return None
    for i in range(2, len(cmd)):
        if cmd[i] == CUOPT_MODULE and cmd[i - 1] == "-m":
            return str(cmd[i - 2])
    return None


INTERPRETER_PATH = Path.home() / Path(*INTERPRETER)          # ~/venvs/itrea-cuopt2610/bin/python, exactly (D-034)


def _interpreter_ok(path) -> bool:
    return path is not None and Path(str(path)) == INTERPRETER_PATH


def version_state(row: dict, rj: dict, cs: dict, cs_present: bool) -> dict:
    """D-034's version leg on one run (module docstring): (1) command line (`--expect-cuopt 26.10`, the 26.10
    interpreter), (2) `env.versions.cuopt` == "26.10.0", (3) `cuopt.summary.json` `versions.cuopt` == "26.10.00" where
    it is held. Without (3)'s field the run passes on (1)-(2) and is counted as "version from the command line"."""
    probs = []
    proc = _cuopt_process(rj)
    cmd = proc.get("cmd")
    flag, interp = _expect_flag(cmd), _interpreter(cmd)
    if not proc:
        probs.append("run.json records no cuOpt process (processes, role cuopt): its command line is unread")
    else:
        if flag != CUOPT:
            probs.append(f"the cuOpt command carries --expect-cuopt {flag!r}, not {CUOPT!r}")
        if not _interpreter_ok(interp):
            probs.append(f"the cuOpt interpreter {interp!r} does not end with {'/'.join(INTERPRETER)}")
    env = C.dig(rj, "env", "versions", "cuopt")
    if env != ENV_CUOPT:
        probs.append(f"run.json env.versions.cuopt {env!r} is not exactly {ENV_CUOPT!r}")
    summ = C.dig(cs, "versions", "cuopt") if cs else None
    from_cmd = summ is None
    note = None
    if not from_cmd and summ != SUMMARY_CUOPT:
        probs.append(f"cuopt.summary.json versions.cuopt {summ!r} is not exactly {SUMMARY_CUOPT!r}")
    if from_cmd:
        what = "cuopt.summary.json without versions.cuopt" if cs_present else "no cuopt.summary.json"
        why = ("the runner stopped cuOpt" if C.flag(proc.get("stopped_by_runner")) else
               "failed run" if row.get("status") == "failed" else "neither stopped by the runner nor a failed run")
        note = f"{what} ({why}): version from the command line (--expect-cuopt {flag}, {interp})"
        if not (C.flag(proc.get("stopped_by_runner")) or row.get("status") == "failed"):
            probs.append(f"{what}: the cuOpt process was neither stopped by the runner nor a failed run — no version "
                         "recorded")
    return dict(problems=probs, from_cmd=from_cmd, note=note, env=env, summary=summ, expect=flag, interpreter=interp)


# ----------------------------------------------------------------------------------------------- the partners leg
def _same(got, want) -> bool:
    """Exact, type included (13020 is not "13020"; True is not 1)."""
    return type(got) is type(want) and got == want


def partners_state(row: dict, rj: dict, ea: dict, sv: dict, is_a9: bool) -> dict:
    """D-034's unchanged-partners leg on one run (module docstring). Returns {problems, notes, values}; `values` are the
    observed partner values ({"ea.cupy": …, "solver.scip": …, "env.kernel": …, "env.gpu.driver": …}) that the four-seed
    reading compares across the stages."""
    probs, notes, vals = [], [], {}
    if is_a9:
        if not ea:
            if row.get("status") == "failed":
                notes.append("failed run without ea.summary.json: the EA's versions are unread (noted, not charged, as "
                             "the flag leg reads it)")
            else:
                probs.append("no ea.summary.json: the EA's versions are unread")
        elif not isinstance(ea.get("versions"), dict):
            probs.append("ea.summary.json holds no versions")
        else:
            v = ea["versions"]
            for k, want in PARTNERS_EA.items():
                vals[f"ea.{k}"] = v.get(k)
                if not _same(v.get(k), want):
                    probs.append(f"ea.summary.json versions.{k} {v.get(k)!r} is not {want!r}")
    v = sv.get("versions") if isinstance(sv, dict) else None
    if isinstance(v, dict):                                 # "where present"
        for k, want in PARTNERS_SOLVER.items():
            vals[f"solver.{k}"] = v.get(k)
            if not _same(v.get(k), want):
                probs.append(f"solver.summary.json versions.{k} {v.get(k)!r} is not {want!r}")
    for key, path, want in (("env.kernel", ("env", "kernel"), KERNEL), ("env.gpu.driver", ("env", "gpu", "driver"),
                                                                         GPU_DRIVER)):
        got = C.dig(rj, *path)
        vals[key] = got
        if not _same(got, want):
            probs.append(f"run.json {key} {got!r} is not {want!r}")
    return dict(problems=probs, notes=notes, values=vals)


def partners_same(o1: dict, o2: dict) -> dict:
    """Do both stages show the same partner values ({key: sorted distinct values})? Same keys, one value each, equal."""
    keys = sorted(set(o1) | set(o2))
    diff = {k: dict(stage1=o1.get(k), stage2=o2.get(k)) for k in keys if o1.get(k) != o2.get(k)}
    multi = {f"stage {n} {k}": v for n, o in ((1, o1), (2, o2)) for k, v in o.items() if len(v) > 1}
    return dict(ok=not diff and not multi and bool(keys), diff=diff, multi=multi)


def git_problems(rj: dict, revision: str | None) -> list[str]:
    """D-034 § Validity, "Code, fixed before the first run": the run's `run.json` `env.git` shows `src/` and `configs/`
    clean (`dirty` false; record_env's dirty paths cover only those two) and, with `revision` (the commit the journal
    names), a revision equal to it or later with `src/` and `configs/` unchanged since (checked in this repository)."""
    import subprocess
    g = C.dig(rj, "env", "git") or {}
    probs = [] if g.get("dirty") is False else [f"env.git.dirty {g.get('dirty')!r} {g.get('dirty_paths')}"]
    rev = g.get("revision")
    if revision:
        if not rev:
            probs.append("env.git.revision missing")
        elif subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", revision, str(rev)],
                            capture_output=True).returncode != 0:
            probs.append(f"env.git.revision {str(rev)[:12]} is not {revision[:12]} or later")
        elif subprocess.run(["git", "-C", str(ROOT), "diff", "--quiet", revision, str(rev), "--", "src", "configs"],
                            capture_output=True).returncode != 0:
            probs.append(f"src/ or configs/ differ between {revision[:12]} and {str(rev)[:12]}")
    return probs


# ----------------------------------------------------------------------------------------------- validity
def read_set(runs: pd.DataFrame, root: Path, set_: str, seeds, exp: dict, keep_failed: bool, ext: dict,
             revision: str | None = None) -> dict:
    """C1's six validity legs on one set, exactly as `d031_report.read_set` reads them (the same functions of
    `c1r_report` / `c1_devtests`) under this record's labels, plus D-034's version and unchanged-partners legs on every
    run of either arm. VALID / INVALID (a leg other than completeness fails) / INCOMPLETE."""
    sel, dropped = C.select(runs, set_, LABELS, seeds, BUDGET, keep_failed)
    by = {(r["instance"], r["arm"], int(r["seed"])): r for r in sel.to_dict("records")}
    outside = sorted(str(r["run_id"]) for k, r in by.items() if k not in exp)
    failed = C.failed_keys(runs, set_, LABELS, seeds, BUDGET)
    legs: dict[str, list[str]] = {k: [] for k in LEGS}
    legs["complete"], present = C.completeness(list(exp), by, failed)
    cells, kept, from_cmd, pnotes, observed = {}, [], [], [], {}
    for k in present:
        r = by[k]
        rj, summ = C.run_files(r, root)
        d = C.run_dir(r, root)
        cs_path = d / "cuopt.summary.json"
        cs, sv = C.read_json(cs_path), C.read_json(d / "solver.summary.json")
        if k[1] != A9:
            summ = {}                                    # A6F has no EA: never charged with an EA / CuPy record
        name = f"{k[0]} {k[1]} s{k[2]}"
        for leg, probs in C.base_problems(r, rj, summ, exp[k], ext).items():
            legs[leg] += [f"{name}: {x}" for x in probs]
        if k[1] == A9 and R.cupy_compiled(rj) and not any(x.startswith(name) for x in legs["compile"]):
            legs["compile"].append(f"{name}: compiled on the clock (CuPy cache)")
        if not C.fin(r.get("pt")):
            legs["complete"].append(f"no P(120): {name}")
        if r.get("status") == "failed":
            kept.append(name)
        note = None
        if k[1] == A9:
            fp, note = R.flag_problems(A9C, r, summ)
            legs["flag"] += [f"{name}: {x}" for x in fp]
        ver = version_state(r, rj, cs, cs_path.exists())
        legs["version"] += [f"{name}: {x}" for x in ver["problems"]]
        if ver["from_cmd"]:
            from_cmd.append(f"{name}: {ver['note']}")
        legs["git"] += [f"{name}: {x}" for x in git_problems(rj, revision)]
        par = partners_state(r, rj, summ, sv, k[1] == A9)
        legs["partners"] += [f"{name}: {x}" for x in par["problems"]]
        pnotes += [f"{name}: {x}" for x in par["notes"]]
        for key, v in par["values"].items():
            observed.setdefault(key, set()).add(json.dumps(v))
        cells[k] = dict(row=r, summ=summ, flag=R.flag_state(A9C, r, summ) if k[1] == A9 else None,
                        flag_note=note, decoder=R.decoder_state(summ) if k[1] == A9 else None, version=ver,
                        partners=par)
    for i in development_instances():
        for s in seeds:
            have = [cells[(i, lab, s)] for lab in LABELS if (i, lab, s) in cells]
            if len(have) < 2:
                continue
            ws = [h["row"].get("window_id") for h in have]
            if not all(isinstance(w, str) and w for w in ws):
                legs["window"].append(f"{i} s{s}: a window id is missing")
            elif len(set(ws)) > 1:
                legs["window"].append(f"{i} s{s}: the two runs ran in different windows {sorted(set(ws))}")
    bad = [k for k in LEGS if legs[k]]
    verdict = "INVALID" if any(k != "complete" for k in bad) else ("INCOMPLETE" if bad else "VALID")
    val = dict(verdict=verdict, failing=bad, legs=legs, version_from_cmd=from_cmd, partner_notes=pnotes,
               deviation=[f"{x} failed and is read as D-002 §6 keeps a crash (an outcome of its arm)" for x in kept])
    return dict(set=set_, seeds=list(seeds), keep_failed=keep_failed, n_expected=len(exp), n_present=len(cells),
                validity=val, duplicates=dropped, outside=outside, cells=cells,
                observed={k: sorted(v) for k, v in observed.items()})


# ----------------------------------------------------------------------------------------------- the rules
def _relabel(rows) -> pd.DataFrame:
    """D-022's long frame of the rows (`c1r_report._relabel`'s semantics under this record's labels)."""
    df = pd.DataFrame([dict(instance=r["instance"], seed=int(r["seed"]), arm=TO_D022[r["arm"]], pt=r.get("pt"))
                       for r in rows], columns=["instance", "seed", "arm", "pt"])
    df["pt"] = pd.to_numeric(df["pt"], errors="coerce")
    return df


def _ours(x: dict) -> dict:
    """A D-022 hint / guard result with its missing runs named by this record's labels (`c1r_report._ours`)."""
    return dict(x, missing=[(i, FROM_D022.get(a, a), s) for i, a, s in x.get("missing", [])])


def renumbered(rows, seeds) -> pd.DataFrame:
    """`_relabel` of the rows at `seeds`, each seed renumbered by its place in `seeds` (`d031_report.renumbered`'s
    semantics: seeds 0-1 and 0-3 unchanged; 2, 3 -> 0, 1)."""
    long = _relabel([r for r in rows if int(r["seed"]) in seeds])
    idx = {s: k for k, s in enumerate(seeds)}
    long["seed"] = [idx[int(s)] for s in long["seed"]]
    return long


def missing(p: dict, instances, seeds) -> list[tuple]:
    """The (instance, label, seed) keys of A9 / A6F at `seeds` without a P(120) in `p`."""
    return [(i, lab, s) for i in instances for lab in LABELS for s in seeds if (i, lab, s) not in p]


def gated(fn, long: pd.DataFrame, p: dict, instances, seeds, threshold: float) -> dict:
    """D-022's `c1_hint` / `c1_guard` on the reading's seeds: INCOMPLETE (no partial mean) while a run is missing,
    else D-022's own result with its labels mapped back (`d031_report.gated`'s semantics)."""
    miss = missing(p, instances, seeds)
    if miss or not instances:
        return dict(n=len(instances), threshold=threshold, missing=miss, state="INCOMPLETE", ratio=math.nan,
                    mean_d=math.nan, mean_P_a9=math.nan, mean_P_a6f=math.nan, seeds=list(seeds))
    return dict(_ours(fn(long, list(instances))), seeds=list(seeds))


def table(p: dict, instances, seeds) -> dict:
    """{instance: P̄ A6F, P̄ A9 and the bounded d of A9 vs A6F on the seed means} where every seed of both arms is
    in."""
    out = {}
    for i in instances:
        pa, p9 = [p.get((i, A6F, s)) for s in seeds], [p.get((i, A9, s)) for s in seeds]
        if any(v is None for v in pa + p9):
            continue
        ma, m9 = float(np.mean(pa)), float(np.mean(p9))
        out[i] = dict(p_a6f=ma, p_a9=m9, d=effect_d(ma, m9))
    return out


def _is_one(v) -> bool:
    return v is not None and abs(float(v) - 1.0) <= 1e-12


def _ratio(m9: float, m6: float) -> float:
    return m9 / m6 if m6 > 0 else (math.inf if m9 > 0 else math.nan)


def hint_without_ones(p: dict, seeds) -> dict | None:
    """Beside the HINT (D-034 § Rules, FLOOR): the ratio of means A9 / A6F over the fixed 11 without the instances where
    both arms have P = 1 on every seed, and their count (None while a run of the 11 is missing)."""
    if missing(p, C1_INSTANCES, seeds):
        return None
    ones = [i for i in C1_INSTANCES if all(_is_one(p[(i, lab, s)]) for lab in LABELS for s in seeds)]
    rest = [i for i in C1_INSTANCES if i not in ones]
    if not rest:
        return dict(ones=ones, n_ones=len(ones), n=0, ratio=math.nan, mean_P_a9=math.nan, mean_P_a6f=math.nan)
    m9 = float(np.mean([np.mean([p[(i, A9, s)] for s in seeds]) for i in rest]))
    m6 = float(np.mean([np.mean([p[(i, A6F, s)] for s in seeds]) for i in rest]))
    return dict(ones=ones, n_ones=len(ones), n=len(rest), ratio=_ratio(m9, m6), mean_P_a9=m9, mean_P_a6f=m6)


def floor_state(p: dict, seeds) -> dict:
    """FLOOR (D-034 § Rules 3): AT FLOOR iff A6F@c1rc2610 has P̄ < 0.10 on at least 6 of the fixed 11 at `seeds`;
    INCOMPLETE while an A6F run of the 11 is missing."""
    miss = [(i, A6F, s) for i in C1_INSTANCES for s in seeds if (i, A6F, s) not in p]
    base = dict(threshold=FLOOR_P, need=FLOOR_N, of=len(C1_INSTANCES), seeds=list(seeds), missing=miss)
    if miss:
        return dict(base, state="INCOMPLETE", n_below=None, below=[], means={})
    means = {i: float(np.mean([p[(i, A6F, s)] for s in seeds])) for i in C1_INSTANCES}
    below = [i for i in C1_INSTANCES if means[i] < FLOOR_P]
    return dict(base, state="AT FLOOR" if len(below) >= FLOOR_N else "not at floor", n_below=len(below), below=below,
                means=means)


def beats_counts(rows: list[dict], beats: dict | None) -> dict | None:
    """{instance: {A6F: n, A9: n}}: the count `beats["by_run"]` gives each run (incumbents that beat the reference, or
    runs whose best beats it), summed per instance and arm over `rows`; None when nothing exposes it."""
    if beats is None:
        return None
    by = beats["by_run"]
    out: dict = {}
    for r in rows:
        rid = str(r["run_id"])
        n = by.get(rid, by.get(C.bare_id(rid), 0))
        out.setdefault(r["instance"], {A6F: 0, A9: 0})[r["arm"]] += int(n)
    return out


def context(runs: pd.DataFrame) -> dict:
    """What every reading shares: A0 on the fixed 11 and on the 17 (sets dev / classprobe, seeds 0-1, earlier days)."""
    inst = development_instances()
    a0, _ = D22.select(runs, D22.A0_SETS, (D22.A0,), instances=list(C1_INSTANCES))
    a0_17, _ = D22.select(runs, D22.A0_SETS, (D22.A0,), instances=list(inst))
    return dict(a0=a0, a0_17=a0_17)


def rules_on(rows: list[dict], seeds, ctx: dict, beats: dict | None = None) -> dict:
    """D-034's criteria on the rows at `seeds` — HINT (fixed 11, <= 0.95; the ratio without the both-P = 1 instances
    beside) and GUARD (the 17, >= -0.05) by D-022's functions behind this report's completeness gate, FLOOR (A6F P̄ <
    0.10 on >= 6 of the 11) — and, reported, the D-013 terms vs A6F on the fixed 11 and vs A0 on SCIP's weak set among
    the 17 over the instances with every seed of both arms (never a mix of seed counts), and per instance the
    beats_ref counts."""
    inst = development_instances()
    rows = [r for r in rows if int(r["seed"]) in seeds]
    p = R._p_by(rows)
    long = renumbered(rows, seeds)
    full = [i for i in inst if not missing(p, [i], seeds)]
    lf = long[long["instance"].isin(full)]
    c1 = D22.c1_interim(lf, ctx["a0"], list(C1_INSTANCES), list(inst))      # the D-013 blocks (hint / guard: below)
    hint = gated(D22.c1_hint, long, p, list(C1_INSTANCES), seeds, D22.HINT_RATIO)
    hint["without_ones"] = hint_without_ones(p, seeds) if hint["state"] != "INCOMPLETE" else None
    return dict(seeds=list(seeds), n_runs=len(p), hint=hint,
                guard=gated(D22.c1_guard, long, p, list(inst), seeds, D22.GUARD_MEAN), floor=floor_state(p, seeds),
                vs_a6f=c1[D22.A6F][D22.TREAT]["all"], vs_a0_17=R.vs_a0_17(lf, ctx["a0_17"], inst),
                table=table(p, inst, seeds), beats_ref=beats_counts(rows, beats),
                d013_full=dict(n17=len(full), n11=sum(1 for i in full if i in C1_INSTANCES), instances=full))


# ----------------------------------------------------------------------------------------------- W_cu(26.10)
def _w_ratio(weak: list[str], m9: dict, m6: dict) -> tuple[float | None, str | None]:
    """The ratio of means A9 / A6F over `weak`, or (None, why) when D-034 prints the set without a ratio: fewer than 3
    instances, or every member with both arms at P̄ = 1 (or an A9 mean missing)."""
    if len(weak) < W_MIN:
        return None, f"{len(weak)} instance(s) (< {W_MIN})"
    if any(m9.get(i) is None or m6.get(i) is None for i in weak):
        return None, "an A9 or A6F seed mean is missing"
    if all(_is_one(m9[i]) and _is_one(m6[i]) for i in weak):
        return None, "every member has both arms at P̄ = 1"
    return _ratio(float(np.mean([m9[i] for i in weak])), float(np.mean([m6[i] for i in weak]))), None


def _means(p: dict, i: str, lab: str, seeds) -> float | None:
    v = [p.get((i, lab, s)) for s in seeds]
    return None if any(x is None for x in v) else float(np.mean(v))


def w_cu(rows: list[dict]) -> dict:
    """26.10's weak set W_cu(26.10) = the instances among the 17 where A6F@c1rc2610 has P̄ >= 0.5 (D-022's WEAK_P) on
    seeds 0-1 (an instance without both A6F seeds is unclassified: the selection is INCOMPLETE), with what the stage-2
    gate's condition (ii) reads on the same seeds 0-1: the members with A6F P̄ < 1 (at least 3 needed) and the ratio of
    means A9 / A6F over W_cu (<= 0.95; printed without a ratio under D-034's rule, `_w_ratio`). `left` / `entered`:
    relative to the fixed 11."""
    inst = development_instances()
    p = R._p_by([r for r in rows if int(r["seed"]) in SEEDS_1])
    m6, m9, unclassified = {}, {}, []
    for i in inst:
        a = _means(p, i, A6F, SEEDS_1)
        if a is None:
            unclassified.append(i)
            continue
        m6[i], m9[i] = a, _means(p, i, A9, SEEDS_1)
    weak = sorted(i for i, m in m6.items() if m >= D22.WEAK_P)
    lt1 = [i for i in weak if m6[i] < 1.0 and not _is_one(m6[i])]
    ratio, no_ratio = _w_ratio(weak, m9, m6)
    ii = bool(not unclassified and len(lt1) >= W_MIN and ratio is not None and C.fin(ratio)
              and ratio <= D22.HINT_RATIO)
    return dict(weak=weak, a6f_means=m6, a9_means=m9, unclassified=unclassified,
                state="INCOMPLETE" if unclassified else "selected", lt1=lt1, ratio_01=ratio, no_ratio_01=no_ratio,
                ii=ii, left=sorted(i for i in C1_INSTANCES if i in m6 and i not in weak),
                entered=sorted(i for i in weak if i not in C1_INSTANCES), evaluation=None)


def weak_evaluation(rows: list[dict], wc: dict) -> dict:
    """W_cu(26.10) evaluated on seeds 2-3 ONLY (D-013: selection on 0-1, evaluation on separate seeds): the ratio of
    means A9 / A6F (none under D-034's no-ratio rule) and the D-013 terms (`d022_report._weak_block`)."""
    weak = wc["weak"]
    if wc["unclassified"]:
        return dict(state="not read", why=f"selection INCOMPLETE: unclassified {wc['unclassified']}")
    if not weak:
        return dict(state="not read", why="W_cu(26.10) is empty")
    rows23 = [r for r in rows if int(r["seed"]) in SEEDS_2]
    p23 = R._p_by(rows23)
    miss = missing(p23, weak, SEEDS_2)
    if miss:
        return dict(state="INCOMPLETE", missing=miss, why=f"{len(miss)} runs of W_cu at seeds 2-3 missing")
    m9 = {i: _means(p23, i, A9, SEEDS_2) for i in weak}
    m6 = {i: _means(p23, i, A6F, SEEDS_2) for i in weak}
    ratio, no_ratio = _w_ratio(weak, m9, m6)
    return dict(state="read", seeds=list(SEEDS_2), mean_P_a9=float(np.mean(list(m9.values()))),
                mean_P_a6f=float(np.mean(list(m6.values()))), ratio=ratio, no_ratio=no_ratio,
                block=D22._weak_block(renumbered(rows23, SEEDS_2), D22.TREAT, D22.A6F, weak))


# ----------------------------------------------------------------------------------------------- 26.08 beside
def old_rows(runs: pd.DataFrame, seeds, keep_failed: bool) -> list[dict]:
    """A9@c1r / A6F@c1r (cuOpt 26.08) at `seeds`: D-030's set for seeds 0-1, D-031's for seeds 2-3 (the same jobs as
    D-034's under the 26.08 labels), selected as `c1_devtests.select` does, failed runs as the reading reads them."""
    out = []
    for half, set_ in OLD_SETS.items():
        sd = [s for s in seeds if s in half]
        if sd:
            out += C.select(runs, set_, (OLD_A9, OLD_A6F), sd, BUDGET, keep_failed)[0].to_dict("records")
    return out


def d031_rescored(runs: pd.DataFrame, keep_failed: bool) -> dict:
    """D-031's 26.08 numbers re-scored on this run table (D-034 § Rules: "The 26.08 numbers beside are re-scored on the
    same build and printed next to D-031's published values"): HINT and GUARD of A9@c1r / A6F@c1r on four seeds and on
    seeds 2-3 alone, by the same functions as this record's rules, beside D-031's published values (keep reading)."""
    rows = [dict(r, arm=A9 if r["arm"] == OLD_A9 else A6F) for r in old_rows(runs, SEEDS, keep_failed)]
    out = {}
    for name, seeds in (("four", SEEDS), ("s23", SEEDS_2)):
        rs = [r for r in rows if int(r["seed"]) in seeds]
        p, long = R._p_by(rs), renumbered(rs, seeds)
        out[name] = dict(seeds=list(seeds), published=D031_PUBLISHED[name],
                         hint=gated(D22.c1_hint, long, p, list(C1_INSTANCES), seeds, D22.HINT_RATIO),
                         guard=gated(D22.c1_guard, long, p, development_instances(), seeds, D22.GUARD_MEAN))
    return out


def _crashed(r: dict | None) -> bool:
    return r is not None and (r.get("status") == "failed" or C.flag(r.get("crashed")))


def cross_version(new: list[dict], old: list[dict], seeds) -> dict:
    """26.08 -> 26.10, cross-day, descriptive (D-034): per instance P̄ A6F@c1r -> P̄ A6F@c1rc2610 and P̄ A9@c1r -> P̄
    A9@c1rc2610 on `seeds` (a value needs every seed), each cell marked when a run among its seeds crashed (failed:
    kept, its P the truncated one), and the means over the fixed 11 and the 17 over the instances with both versions
    read."""
    new = [r for r in new if int(r["seed"]) in seeds]
    old = [r for r in old if int(r["seed"]) in seeds]
    pn, po = R._p_by(new), R._p_by(old)
    rn = {(r["instance"], r["arm"], int(r["seed"])): r for r in new}
    ro = {(r["instance"], r["arm"], int(r["seed"])): r for r in old}
    rows = {}
    for i in development_instances():
        x = {}
        for key, lo, ln in (("a6f", OLD_A6F, A6F), ("a9", OLD_A9, A9)):
            o, n = _means(po, i, lo, seeds), _means(pn, i, ln, seeds)
            x[key] = dict(old=o, new=n, diff=None if o is None or n is None else n - o,
                          old_crashed=any(_crashed(ro.get((i, lo, s))) for s in seeds),
                          new_crashed=any(_crashed(rn.get((i, ln, s))) for s in seeds))
        rows[i] = x
    means = {}
    for name, inst in (("fixed 11", list(C1_INSTANCES)), ("17", development_instances())):
        means[name] = {}
        for key in ("a6f", "a9"):
            both = [i for i in inst if rows[i][key]["diff"] is not None]
            o = float(np.mean([rows[i][key]["old"] for i in both])) if both else None
            n = float(np.mean([rows[i][key]["new"] for i in both])) if both else None
            means[name][key] = dict(n=len(both), of=len(inst), old=o, new=n, diff=None if o is None else n - o)
    return dict(seeds=list(seeds), rows=rows, means=means)


def _t_first(row: dict | None, root: Path) -> float:
    """cuOpt's first checked incumbent of one run as D-018's S_first reads it (`backoff.RunView.cuopt_t_first`): ∞
    when the run exists but has no cuOpt incumbent (censored at the budget, or no cuOpt time at all — a crash, a cuOpt
    stopped by the runner); NaN only without a run."""
    if row is None:
        return math.nan
    t = RunView(row=row, path=C.run_dir(row, root)).cuopt_t_first()
    return t if C.fin(t) or t == math.inf else math.inf


def _s_first(t9: float, t6: float) -> float:
    """S_first = t(A9) / t(A6F) of one block (D-018's ratio, A6F as the same-window cuOpt-alone reference): ∞ when a run
    has no cuOpt incumbent (D-034), NaN only when a run is missing."""
    if math.isnan(t9) or math.isnan(t6):
        return math.nan
    if math.isinf(t9) or math.isinf(t6):
        return math.inf
    return t9 / t6 if t6 > 0 else (math.inf if t9 > 0 else 1.0)


def first_incumbent(new: list[dict], old: list[dict], root: Path, seeds) -> list[dict]:
    """chromaticindex1024-7 (D-034, reported): per seed, cuOpt's first incumbent in A6F and in A9 on 26.10 and S_first,
    with 26.08's (A6F@c1r / A9@c1r) of the same seed beside."""
    def row(rs, lab, s):
        return next((r for r in rs if r["instance"] == CHROMATIC and r["arm"] == lab and int(r["seed"]) == s), None)
    out = []
    for s in seeds:
        t6, t9 = _t_first(row(new, A6F, s), root), _t_first(row(new, A9, s), root)
        o6, o9 = _t_first(row(old, OLD_A6F, s), root), _t_first(row(old, OLD_A9, s), root)
        out.append(dict(seed=s, t_a6f=t6, t_a9=t9, s_first=_s_first(t9, t6), old_t_a6f=o6, old_t_a9=o9,
                        old_s_first=_s_first(o9, o6)))
    return out


def _rc(row: dict, root: Path):
    """cuOpt's exit code: the run table's `exit_codes` (JSON), else run.json's."""
    try:
        codes = json.loads(row.get("exit_codes") or "{}")
    except (TypeError, ValueError):
        codes = {}
    if "cuopt" not in codes:
        codes = C.read_json(C.run_dir(row, root) / "run.json").get("exit_codes") or {}
    return codes.get("cuopt")


def comp21_runs(runs: pd.DataFrame, root: Path) -> list[dict]:
    """comp21-2idx (D-034, reported): A6F@c1rc2610's run per seed of both stages (the row each reading reads, failed
    included) — status and cuOpt's exit code; a seed without a run is listed as such."""
    out = []
    for set_, seeds in STAGES:
        df = C.select(runs, set_, (A6F,), seeds, BUDGET, keep_failed=True)[0]
        df = df[df["instance"] == COMP21] if len(df) else df
        have = {int(r["seed"]): r for r in df.to_dict("records")}
        for s in seeds:
            r = have.get(s)
            out.append(dict(seed=s, set=set_, run=r is not None, status=None if r is None else r.get("status"),
                            rc=None if r is None else _rc(r, root), pt=None if r is None else r.get("pt")))
    return out


def _has_late(path: Path) -> bool:
    try:
        with open(path) as fh:
            for line in fh:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if isinstance(e, dict) and e.get("kind") == "incumbent" and e.get("late") is True:
                    return True
    except OSError:
        return False
    return False


def late_overrun(cells: dict, root: Path, seeds) -> dict:
    """Late and overrun cuOpt incumbents per arm (D-034, reported) over the runs at `seeds`: runs with a cuOpt incumbent
    recorded only at the end (`cuopt.events.jsonl` incumbent `late: true`, cuopt_run's final solution that no callback
    reported) and cuOpt's time-limit overrun (`cuopt.summary.json` `overrun_s`); counts of the runs whose trace records
    each."""
    out = {}
    for lab in (A6F, A9):
        cs = [(k, c) for k, c in cells.items() if k[1] == lab and k[2] in seeds]
        events, late, ov = 0, [], []
        for k, c in sorted(cs, key=lambda kc: (kc[0][0], kc[0][2])):
            d = C.run_dir(c["row"], root)
            ep = d / "cuopt.events.jsonl"
            if ep.exists():
                events += 1
                if _has_late(ep):
                    late.append(f"{k[0]} s{k[2]}")
            o = C.read_json(d / "cuopt.summary.json").get("overrun_s")
            if C.fin(o):
                ov.append(float(o))
        out[lab] = dict(n=len(cs), events=events, late=late, overrun_n=len(ov),
                        overrun_median=float(np.median(ov)) if ov else None, overrun_max=max(ov) if ov else None)
    return out


# ----------------------------------------------------------------------------------------------- stage-1 JSON
def load_stage1(path: Path | None) -> tuple[str, dict] | None:
    if path is None:
        return None
    return str(path), json.loads(Path(path).read_text())


def vs_stage1(s1: dict, saved: tuple[str, dict] | None, keep_failed: bool, cells: dict | None = None) -> dict:
    """The final reading's seeds 0-1 half against the stage-1 reading saved as JSON when it was read (D-034 § Rules:
    "The final reading prints every difference between its seeds 0–1 half and that JSON"): per instance P̄ per arm,
    the hint (state, ratio), the guard (state, mean d). A move on ca__Scenario400_reserves_1 is its provisional
    (best_of_study) reference's re-scoring; anything else goes to the journal before the result is quoted."""
    if saved is None:
        return dict(ok=None, diffs=[], text=f"no stage-1 JSON ({STAGE1_JSON} absent under --root, no --stage1-json): "
                                            "the comparison D-034 requires is not made")
    path, js = saved
    if js.get("record") != "D-034" or js.get("cuopt") != CUOPT or SET_1 not in (js.get("sets") or []):
        return dict(ok=False, diffs=[], text=f"{path}: not a D-034 reading (record {js.get('record')!r}, cuopt "
                                             f"{js.get('cuopt')!r}, sets {js.get('sets')}) — not compared")
    rd = next((x for x in js.get("readings") or [] if bool(x.get("keep_failed")) == bool(keep_failed)), None)
    sv = (rd or {}).get("s1")
    if not sv:
        how = "keep" if keep_failed else "exclude"
        return dict(ok=False, diffs=[], text=f"{path}: no {how} reading with a stage-1 reading saved — not compared")
    diffs = []
    ts, tn = sv.get("table") or {}, s1["table"]
    for i in development_instances():
        a, b = ts.get(i), tn.get(i)
        if a is None and b is None:
            continue
        if a is None or b is None:
            diffs.append(dict(instance=i, what="per-instance row", saved="–" if a is None else "read",
                              now="–" if b is None else "read"))
            continue
        for key, lab in (("p_a6f", A6F), ("p_a9", A9)):
            if not D31._near(a.get(key), b.get(key)):
                diffs.append(dict(instance=i, what=f"P̄ {lab}", saved=D31._g(a.get(key)), now=D31._g(b.get(key))))
    now = {f"{i} {lab} s{sd}": c["row"] for (i, lab, sd), c in (cells or {}).items() if sd in SEEDS_1}
    for key_, x in (((rd.get("stage1") or {}).get("runs")) or {}).items():     # every run: id and P(120)
        r = now.get(key_)
        if r is None or str(r["run_id"]) != str(x.get("run_id")) or not D31._near(r.get("pt"), x.get("pt")):
            diffs.append(dict(instance=key_.split(" ")[0], what=f"run {key_}",
                              saved=f"{x.get('run_id')} {D31._g(x.get('pt'))}",
                              now="–" if r is None else f"{r['run_id']} {D31._g(r.get('pt'))}"))
    for name, key in (("hint", "ratio"), ("guard", "mean_d")):
        a, b = sv.get(name) or {}, s1[name]
        if a.get("state") != b["state"] or not D31._near(a.get(key), b.get(key)):
            diffs.append(dict(instance=None, what=name, saved=f"{a.get('state')} {D31._g(a.get(key))}",
                              now=f"{b['state']} {D31._g(b.get(key))}"))
    inst_moves = {d["instance"] for d in diffs if d["instance"] is not None}
    for d in diffs:
        d["ca"] = d["instance"] == CA or (d["instance"] is None and inst_moves <= {CA} and bool(inst_moves))
    ok = not diffs
    text = (f"equal to the stage-1 reading saved in {path} (every run's id and P(120), per-instance P̄ per arm, hint, "
             "guard)" if ok else
            f"DIFFERS from the stage-1 reading saved in {path}: "
            + "; ".join(f"{d['instance'] + ' ' if d['instance'] else ''}{d['what']} {d['saved']} (saved) vs "
                        f"{d['now']} (now)" + (" [ca's provisional reference re-scored]" if d["ca"] else
                                                " [→ journal before the result is quoted]") for d in diffs))
    return dict(ok=ok, diffs=diffs, text=text)


# ----------------------------------------------------------------------------------------------- gate and result
def gate(v1: dict, s1: dict | None, wc: dict | None) -> dict:
    """D-034's stage-2 gate, read on stage 1 only at 68 of 68: INCOMPLETE (not read: the missing blocks run first);
    OPEN iff stage 1 is VALID and (i) its HINT is present or (ii) W_cu(26.10) has >= 3 instances with A6F P̄ < 1 and
    its ratio of means on seeds 0-1 is <= 0.95 (`by` names the condition(s)); CLOSED otherwise. The FLOOR never changes
    it."""
    val = v1["validity"]
    if val["verdict"] == "INVALID":
        legs = ", ".join(k for k in val["failing"] if k != "complete")
        return dict(state="NOT READ", by=[], why=f"stage 1 INVALID ({legs}): no rule is read; § Outcomes (e)")
    if val["verdict"] == "INCOMPLETE":
        return dict(state="INCOMPLETE", by=[], why=f"stage 1 INCOMPLETE, {v1['n_present']} of {v1['n_expected']} runs: "
                    f"read only at {N_SET} of {N_SET} — the missing blocks run first (same job file, whole blocks)")
    h = s1["hint"]
    i_ok, ii_ok = h["state"] == "present", bool(wc and wc["ii"])
    by = [x for x, ok in (("(i)", i_ok), ("(ii)", ii_ok)) if ok]
    ii_txt = _ii_text(wc)
    i_txt = f"(i) HINT {h['state']} (ratio {C.f(h.get('ratio'))}, present iff <= {D22.HINT_RATIO:g})"
    if by:
        return dict(state="OPEN", by=by, why=f"stage 1 VALID; opened by {' and '.join(by)}: {i_txt}; {ii_txt}"
                    + ("; (ii) is futility-only and optimistic (selected and gated on seeds 0-1): it decides nothing"
                       if "(ii)" in by else "") + " — stage 2 runs")
    return dict(state="CLOSED", by=[], why=f"stage 1 VALID; {i_txt}; {ii_txt} — stage 2 does not run unless Berk asks "
                "for it; stage 1's reading is the result")


def _ii_text(wc: dict | None) -> str:
    if wc is None:
        return "(ii) not read"
    r = (f"ratio of means A9 / A6F over it on seeds 0-1 {C.f(wc['ratio_01'])}" if wc["ratio_01"] is not None else
         f"no ratio ({wc['no_ratio_01']})")
    return (f"(ii) {'met' if wc['ii'] else 'not met'}: W_cu(26.10) = {len(wc['weak'])} instance(s), {len(wc['lt1'])} "
            f"with A6F P̄ < 1 (needs >= {W_MIN}), {r} (needs <= {D22.HINT_RATIO:g})"
            + (f"; unclassified {wc['unclassified']}" if wc["unclassified"] else ""))


def final_reading(st1: dict, st2: dict, rows: list[dict], ctx: dict, g: dict, beats: dict | None) -> dict:
    """The final reading (seeds 0-3): read only once stage 2 is complete (68 of 68) and VALID, stage 1 VALID and both
    stages show the same partner values; otherwise INCOMPLETE / INVALID / partners differ (n of 136). After a CLOSED
    gate it is labelled and printed beside (it cannot change the outcome)."""
    valid = D31.combined([(SET_1, st1["validity"], st1["n_present"], st1["n_expected"]),
                          (SET_2, st2["validity"], st2["n_present"], st2["n_expected"])])
    same = partners_same(st1["observed"], st2["observed"])
    out = dict(validity=valid, n_present=valid["n_present"], n_expected=valid["n_expected"], partners=same,
               four=None, s23=None, after_closed_gate=g["state"] == "CLOSED")
    if valid["verdict"] == "INVALID":
        return dict(out, state="INVALID")
    if valid["verdict"] != "VALID":
        return dict(out, state="INCOMPLETE")
    if not same["ok"]:
        return dict(out, state="partners differ")
    return dict(out, state="read", four=rules_on(rows, SEEDS, ctx, beats), s23=rules_on(rows, SEEDS_2, ctx, beats))


def result(g: dict, v1: dict, s1: dict | None, fin: dict, due: bool) -> dict:
    """Which reading is the result and the one § Outcomes row it matches (first match in the order (e), (d), (c), (b),
    (a), on the result's seeds; defaults Berk's to change). Gate OPEN and the final reading read: four seeds. Gate OPEN
    and stage 2 not read: stage 1, "two seeds; stage 2 owed", (a) cannot apply. Gate CLOSED: stage 1 (a stage 2 after
    a closed gate is beside). Stage 1 INVALID, or INCOMPLETE when the reading is due: (e)."""
    val = v1["validity"]
    if val["verdict"] == "INVALID":
        legs = ", ".join(k for k in val["failing"] if k != "complete")
        return dict(source="stage 1 (seeds 0-1)", seeds=[], row="e", losses=[], why=f"stage 1 INVALID ({legs})")
    if val["verdict"] == "INCOMPLETE" or s1 is None:
        n = f"{v1['n_present']} of {v1['n_expected']}"
        if due:
            return dict(source="stage 1 (seeds 0-1)", seeds=[], row="e", losses=[],
                        why=f"stage 1 INCOMPLETE ({n}) when the reading is due")
        return dict(source=None, seeds=[], row=None, losses=[],
                    why=f"stage 1 INCOMPLETE ({n}): no outcome yet; when the reading is due (--due) this is § Outcomes "
                        "(e): the missing blocks run first")
    if g["state"] == "OPEN" and fin["state"] == "read":
        ru, seeds, src, allow_a = fin["four"], SEEDS, "final reading (seeds 0-3)", True
    elif g["state"] == "OPEN":
        lab = {"INCOMPLETE": f"two seeds; stage 2 owed (stage 2 not complete, {fin['n_present'] - v1['n_present']} of "
                             f"{N_SET})",
               "INVALID": f"two seeds; stage 2 INVALID ({fin['validity']['invalid']}): the failing leg goes to Berk",
               "partners differ": "two seeds; the partner values differ between the stages: the four-seed reading is "
                                  "not computed"}[fin["state"]]
        ru, seeds, src, allow_a = s1, SEEDS_1, f"stage 1, seeds 0-1 — {lab}; (a) cannot apply", False
    else:
        ru, seeds, allow_a = s1, SEEDS_1, True
        src = "stage 1, seeds 0-1; the gate closed" + ("; stage 2's four-seed numbers after a closed gate are beside, "
                                                         "they cannot change the outcome" if fin["state"] == "read"
                                                         else "")
    checks = [("d", ru["guard"]["state"] == "fails"), ("c", ru["floor"]["state"] == "AT FLOOR"),
              ("b", ru["hint"]["state"] == "absent"),
              ("a", allow_a and ru["hint"]["state"] == "present" and ru["guard"]["state"] == "holds")]
    row = next((k for k, ok in checks if ok), None)
    losses = sorted((r["instance"] for r in ru["guard"].get("rows") or [] if r["d"] < 0),
                    key=development_instances().index) if row == "d" else []
    why = None if row else ("none: (a) cannot apply on two seeds while the four-seed reading is not read" if not allow_a
                            else "no row matches")
    return dict(source=src, seeds=list(seeds), row=row, losses=losses, why=why,
                ii_alone=g["by"] == ["(ii)"] and seeds == SEEDS)


# ----------------------------------------------------------------------------------------------- one reading
def reading(runs: pd.DataFrame, root: Path, keep_failed: bool, ext: dict, ctx: dict, exp: dict,
            beats: dict | None = None, saved: tuple[str, dict] | None = None, due: bool = False,
            revision: str | None = None) -> dict:
    """One reading of failed runs (`keep` or `exclude`): both stages' validity, stage 1's rules and gate, the final
    reading when stage 2 is complete and VALID, the result, and the reported blocks on the result's seeds."""
    st1 = read_set(runs, root, SET_1, SEEDS_1, exp[SET_1], keep_failed, ext, revision)
    st2 = read_set(runs, root, SET_2, SEEDS_2, exp[SET_2], keep_failed, ext, revision)
    cells = {**st1["cells"], **st2["cells"]}                                     # keys carry the seed: no overlap
    rows = [c["row"] for c in cells.values()]
    ok1 = st1["validity"]["verdict"] != "INVALID"
    s1 = rules_on(rows, SEEDS_1, ctx, beats) if ok1 else None
    wc = w_cu(rows) if ok1 else None
    g = gate(st1, s1, wc)
    ran2 = bool(len(C.candidates(runs, SET_2, LABELS, SEEDS_2, BUDGET)))
    fin = final_reading(st1, st2, rows, ctx, g, beats)
    res = result(g, st1, s1, fin, due and keep_failed)      # --due applies to the leading (keep) reading
    # the reported blocks read the result's seeds: 0-3 only when the final reading leads, else 0-1; nothing on an
    # INVALID stage 1 (no rule is read there)
    seeds = SEEDS if res.get("seeds") == list(SEEDS) else (SEEDS_1 if ok1 else ())
    old = old_rows(runs, seeds, keep_failed) if seeds else []
    weak = None
    if wc is not None:
        weak = dict(wc, evaluation=weak_evaluation(rows, wc) if fin["state"] == "read" else None,
                    after_closed_gate=fin["after_closed_gate"] and fin["state"] == "read",
                    not_evaluated=None if fin["state"] == "read" else
                    f"the final reading is not read ({fin['state']}): with stage 1 only, the set is printed and not "
                    "evaluated (D-034)")
    return dict(keep_failed=keep_failed, stage1=st1, stage2=st2, s1=s1, w_cu=wc, gate=g, stage2_ran=ran2, final=fin,
                result=res, seeds=list(seeds), weak=weak,
                vs_stage1=vs_stage1(s1, saved, keep_failed, st1["cells"]) if fin["state"] == "read" else None,
                d031=d031_rescored(runs, keep_failed),
                cross=cross_version(rows, old, seeds) if seeds else None,
                chromatic=first_incumbent(rows, old, root, seeds), late=late_overrun(cells, root, seeds))


def beats_source(runs: pd.DataFrame, incumbents: pd.DataFrame | None) -> dict | None:
    """Where the per-instance beats_ref count comes from: incumbents_checked.parquet (`beats_ref` per checked
    incumbent: the count of incumbents that beat the reference), else the run table's per-run `beats_ref` (runs whose
    best incumbent beats it), else None ("not available")."""
    if incumbents is not None and {"run_id", "beats_ref"} <= set(incumbents.columns):
        s = incumbents[incumbents["beats_ref"].eq(True)].groupby("run_id").size()
        return dict(source="incumbents", what="incumbents that beat the reference (incumbents_checked.parquet "
                    "beats_ref)", by_run={str(k): int(v) for k, v in s.items()})
    if "beats_ref" in runs.columns:
        return dict(source="runs", what="runs whose best incumbent beats the reference (the run table's beats_ref; "
                    "incumbents_checked.parquet not available)",
                    by_run={str(r): 1 for r in runs[runs["beats_ref"].eq(True)]["run_id"]})
    return None


def report(runs: pd.DataFrame, root: Path = ROOT, failed: str = "both", stage1_json: Path | None = None,
           incumbents: pd.DataFrame | None = None, due: bool = False, revision: str | None = None) -> dict:
    pins = job_pins(root)
    exp = {s: pins[s]["expected"] for s, _ in STAGES}
    saved = load_stage1(stage1_json)
    fails = []
    for set_, seeds in STAGES:
        cand = C.candidates(runs, set_, LABELS, seeds, BUDGET)
        fails += sorted(str(r) for r in cand[cand["status"] == "failed"]["run_id"])
    modes = {"exclude": [False], "keep": [True], "both": [True, False] if fails else [True]}[failed]
    ext = C.ext_harness()
    ctx = context(runs)
    beats = beats_source(runs, incumbents)
    windows = {}
    for set_, seeds in STAGES:
        w = C.candidates(runs, set_, LABELS, seeds, BUDGET)
        windows[set_] = {str(k): int(v) for k, v in w.groupby(w["window_id"].astype(str)).size().items()} \
            if len(w) and "window_id" in w else {}
    return dict(record="D-034", revision=revision, a9=A9C, config=CONFIG, run_hash=A9_HASH, a6f_hash=A6F_HASH, cuopt=CUOPT,
                sets=[SET_1, SET_2], job_files=pins, failed_runs=fails, windows=windows, due=due,
                stage1_json=None if saved is None else saved[0],
                beats=None if beats is None else dict(source=beats["source"], what=beats["what"]),
                other_rows={s: C.others(runs, s, LABELS, sd, BUDGET) for s, sd in STAGES},
                voids={s: D31._void_summary(runs, s, root) for s, _ in STAGES},
                frozen_v2=R.frozen_v2_state(A9C, root), comp21=comp21_runs(runs, root),
                readings=[reading(runs, root, k, ext, ctx, exp, beats, saved, due, revision) for k in modes])


# ----------------------------------------------------------------------------------------------- output
def _hint_line(h: dict, label: str, sel: dict | None = None) -> str:
    """`c1r_report._hint_line` + futility-only, the ratio without the both-P = 1 instances and (final reading) the
    selection check."""
    line = R._hint_line(h, label)
    if h["state"] != "INCOMPLETE":
        line += "; futility-only (D-024 rule 2): a present hint declares no success"
        w = h.get("without_ones")
        if w is not None:
            line += (f"; beside: without the {w['n_ones']} instance(s) where both arms have P = 1 on every seed"
                     + (f" {w['ones']}" if w["ones"] else "") + f", ratio {C.f(w['ratio'])} over {w['n']}")
    if sel is not None:
        sh = sel["hint"]
        line += (f"; selection check (stage 2 runs only through a gate on seeds 0-1, so the four-seed ratio is "
                 f"optimistic given that it is read at all): seeds 2-3 alone ratio {C.f(sh.get('ratio'))} "
                 f"({sh['state']}) beside the four-seed {C.f(h.get('ratio'))}")
        if h["state"] == "present" and sh["state"] == "absent":
            line += " — present on four seeds, absent on seeds 2-3 alone"
    return line


def _floor_line(fl: dict, label: str) -> str:
    if fl["state"] == "INCOMPLETE":
        return (f"FLOOR INCOMPLETE ({label}): {len(fl['missing'])} {A6F} runs of the fixed 11 missing "
                f"{fl['missing'][:4]}")
    return (f"FLOOR {fl['state']} ({label}): {A6F} P̄ < {FLOOR_P:g} on {fl['n_below']} of the fixed {fl['of']} (AT "
            f"FLOOR iff >= {FLOOR_N})" + (f" {fl['below']}" if fl["below"] else "")
            + "; it selects § Outcomes (c) and never changes the HINT or the gate")


def _validity_line(name: str, st: dict, sd: str, ran: bool) -> str:
    v = st["validity"]
    if not ran:
        return f"VALIDITY {name} ({st['set']}, seeds {sd}): not run (0 of {st['n_expected']} runs in the table)"
    legs = ", ".join(k for k in v["failing"] if k != "complete")
    n = len(v["version_from_cmd"])
    return (f"VALIDITY {name} ({st['set']}, seeds {sd}): {v['verdict']}"
            + (f" ({st['n_present']} of {st['n_expected']})" if v["verdict"] != "INVALID" else
               f" — failing leg(s): {legs}; no rule read on this set")
            + f"; version from the command line: {n} run{'' if n == 1 else 's'}")


def _final_lines(L: list, rd: dict) -> None:
    fin, g = rd["final"], rd["gate"]
    n = f"{fin['n_present']} of {fin['n_expected']}"
    if fin["state"] == "read":
        after = fin["after_closed_gate"]
        L.append(f"FINAL READING (seeds 0-3): VALID ({n}); partner values the same in both stages"
                 + ("; AFTER A CLOSED GATE: printed beside, it cannot change the outcome (stage 1's reading is the "
                    "result)" if after else ""))
        lbl = "final, seeds 0-3" + (", after a closed gate" if after else "")
        four = fin["four"]
        L.append(_hint_line(four["hint"], lbl, fin["s23"]))
        L.append(R._guard_line(four["guard"], lbl))
        L.append(_floor_line(four["floor"], lbl))
        return
    if fin["state"] == "INVALID":
        L.append(f"FINAL READING: not read — INVALID {fin['validity']['invalid']} ({n})")
        return
    if fin["state"] == "partners differ":
        L.append(f"FINAL READING: not computed — the partner values differ between the stages "
                 f"{fin['partners']['diff'] or fin['partners']['multi']} ({n})")
        return
    why = {"OPEN": "stage 2 owed", "CLOSED": "the gate is CLOSED: stage 2 does not run unless Berk asks for it",
           "INCOMPLETE": f"the stage-2 gate is read at {N_SET} of {N_SET}"}[g["state"]]
    L.append(f"FINAL READING: INCOMPLETE ({n}) — {why}; every reported block stays on seeds 0-1")


def _result_line(res: dict) -> str:
    if res["source"] is None:
        return f"RESULT: none yet ({res['why']})"
    if res["row"] is None:
        return f"RESULT ({res['source']}): {res['why']} — Berk decides"
    reading_, meaning, nxt = OUTCOMES[res["row"]]
    return (f"RESULT ({res['source']}): D-034 § Outcomes ({res['row']}) {reading_} — {meaning}"
            + (f" [{res['why']}]" if res.get("why") else "")
            + (f"; per-instance losses (d < 0 vs A6F): {res['losses']}" if res.get("losses") else "")
            + f"; default (Berk's to change): {nxt}"
            + (f"; {OPTIONS}" if res["row"] in ("b", "c", "d") else "")
            + ("; the gate opened on (ii) alone: W_cu(26.10)'s evaluation on seeds 2-3 goes to Berk with the outcome's "
               "choices" if res.get("ii_alone") else "")
            + " — Berk decides")


def _verdicts(L: list, rd: dict) -> None:
    st1, st2 = rd["stage1"], rd["stage2"]
    L.append(_validity_line("stage 1", st1, "0-1", True))
    L.append(_validity_line("stage 2", st2, "2-3", rd["stage2_ran"]))
    s1 = rd["s1"]
    if s1 is None:
        for x in ("HINT", "GUARD", "FLOOR"):
            L.append(f"{x} (stage 1, seeds 0-1): not read (stage 1 INVALID)")
    else:
        L.append(_hint_line(s1["hint"], "stage 1, seeds 0-1"))
        L.append(R._guard_line(s1["guard"], "stage 1, seeds 0-1"))
        L.append(_floor_line(s1["floor"], "stage 1, seeds 0-1"))
    g = rd["gate"]
    L.append(f"STAGE-2 GATE: {g['state']} ({g['why']})")
    _final_lines(L, rd)
    L.append(_result_line(rd["result"]))


def _legs(L: list, name: str, st: dict) -> None:
    v = st["validity"]
    L.append(f"  {name}: {v['verdict']}, {st['n_present']} of {st['n_expected']} runs present"
             + (f"; failing leg(s): {', '.join(v['failing'])}" if v["failing"] else ""))
    for leg in LEGS:
        for x in v["legs"][leg][:8]:
            L.append(f"    ({leg}) {x}")
        if len(v["legs"][leg]) > 8:
            L.append(f"    ({leg}) … {len(v['legs'][leg]) - 8} more")
    for x in v["deviation"]:
        L.append(f"    kept: {x}")
    for x in v["version_from_cmd"]:
        L.append(f"    version from the command line (counted, passes on conditions 1-2): {x}")
    for x in v["partner_notes"]:
        L.append(f"    partners, noted (not charged): {x}")
    if st["observed"]:
        L.append("    partner values observed: " + "; ".join(f"{k} {'/'.join(str(json.loads(x)) for x in v)}"
                                                         for k, v in st["observed"].items()))
    for d in st["duplicates"]:
        L.append(f"    duplicate left out: {d['run_id']}")
    for x in st["outside"]:
        L.append(f"    not one of the 68 (ignored): {x}")


def _d013(ru: dict, w: dict, label: str, of: str, total: int) -> str:
    return D31._d013(ru, w, label, of, total)


def _rules_details(L: list, ru: dict, label: str, beats: dict | None) -> None:
    br = ru.get("beats_ref")
    if not ru["table"]:
        L.append(f"per instance, {label}: no instance has every seed of both arms yet")
    else:
        L.append(f"per instance, {label} (seed means; d vs A6F: + = A9 better; * = the fixed 11; beats_ref = "
                 + (f"{beats['what']}, A6F / A9" if br is not None else "not available") + "):")
        L.append("  " + "instance".ljust(28) + "P A6F".ljust(9) + "P A9".ljust(9) + "d".ljust(9) + "beats_ref")
        for i in development_instances():
            t = ru["table"].get(i)
            b = "not available" if br is None else (f"{br[i][A6F]} / {br[i][A9]}" if i in br else "0 / 0")
            L.append(f"  {'*' if i in C1_INSTANCES else ' '}{i:<27}"
                     + (f"{C.f(t['p_a6f']):<9}{C.f(t['p_a9']):<9}{t['d']:+.3f}".ljust(27) + b if t else
                        "– (a seed missing)"))
    L.append(f"reported, not criteria (D-013 terms, {label}) — vs cuOpt alone ({A6F}, same window per block, equal "
             f"footprint): " + _d013(ru, ru["vs_a6f"], "the fixed 11", "instances", 11))
    w = ru["vs_a0_17"]
    L.append(f"reported, not criteria (D-013 terms, {label} vs A0's seeds 0-1, earlier days, cross-day) — vs SCIP "
             f"alone (A0, dev / classprobe) on SCIP's weak set among the 17 ({len(w['weak_set'])} of {w['n_baseline']} "
             f"with A0 runs, A0 P̄ >= {D22.WEAK_P}): " + _d013(ru, w["block"], "weak set", "weak", 17))


def _weak_details(L: list, wk: dict) -> None:
    L.append(f"26.10's weak set W_cu(26.10) (reported; selected on seeds 0-1: {A6F} P̄ >= {D22.WEAK_P}) — "
             + (f"{wk['state']}: {wk['weak']}" if wk["state"] == "selected" else
                f"INCOMPLETE (unclassified {wk['unclassified']}); selected so far {wk['weak']}"))
    L.append(f"  relative to the fixed 11: left {wk['left'] or 'none'}; entered {wk['entered'] or 'none'}; on seeds "
             f"0-1 (the gate's (ii)): {len(wk['lt1'])} with A6F P̄ < 1, "
             + (f"ratio {C.f(wk['ratio_01'])}" if wk["ratio_01"] is not None else f"no ratio ({wk['no_ratio_01']})"))
    ev = wk["evaluation"]
    if ev is None:
        L.append(f"  not evaluated: {wk.get('not_evaluated')}")
    elif ev["state"] != "read":
        L.append(f"  evaluation on seeds 2-3 only: {ev['state']} ({ev['why']})")
    else:
        tag = " — after a closed gate (beside; cannot change the outcome)" if wk.get("after_closed_gate") else ""
        r = (f"ratio of means A9 / A6F over the {len(wk['weak'])} = {C.f(ev['ratio'])} ({C.f(ev['mean_P_a9'])} / "
             f"{C.f(ev['mean_P_a6f'])})" if ev["ratio"] is not None else f"no ratio ({ev['no_ratio']})")
        L.append(f"  evaluation on seeds 2-3 only (selection on 0-1, D-013){tag}: {r}; D-013 terms vs cuOpt alone: "
                 + D22._d013_line(ev["block"], "W_cu(26.10)", "weak"))


def _cross_details(L: list, cx: dict) -> None:
    sd = cx["seeds"]
    s = f"{sd[0]}-{sd[-1]}"
    L.append(f"26.08 -> 26.10, CROSS-DAY, descriptive (seeds {s}; 26.08 = sets {OLD_SETS[SEEDS_1]} / "
             f"{OLD_SETS[SEEDS_2]} of 10-15 / 10-16; 26.10 = this record's sets; it mixes the version, the environment "
             f"change and day-to-day drift): P̄ {OLD_A6F} -> P̄ {A6F}; P̄ {OLD_A9} -> P̄ {A9}; × = a crashed run "
             "among the seeds (kept, its P the truncated one)")
    L.append("  " + "instance".ljust(28) + "A6F 26.08".ljust(11) + "26.10".ljust(8) + "Δ".ljust(9)
             + "| A9 26.08".ljust(12) + "26.10".ljust(8) + "Δ")

    def num(v, crashed):
        return (C.f(v) if v is not None else "–") + ("×" if crashed else "")

    def cell(x):
        return (f"{num(x['old'], x['old_crashed']):<11}{num(x['new'], x['new_crashed']):<8}"
                + (f"{x['diff']:+.3f}".ljust(9) if x["diff"] is not None else "–".ljust(9)))
    for i in development_instances():
        x = cx["rows"][i]
        L.append(f"  {'*' if i in C1_INSTANCES else ' '}{i:<27}{cell(x['a6f'])}| {cell(x['a9'])}".rstrip())
    for name, m in cx["means"].items():
        parts = []
        for key, lab in (("a6f", "A6F"), ("a9", "A9")):
            x = m[key]
            parts.append(f"{lab} {C.f(x['old']) if x['old'] is not None else '–'} -> "
                         f"{C.f(x['new']) if x['new'] is not None else '–'}"
                         + (f" ({x['diff']:+.3f})" if x["diff"] is not None else "") + f" over {x['n']} of {x['of']}")
        L.append(f"  mean over the {name} (instances with both versions read; cross-day): " + "; ".join(parts))


def _d031_details(L: list, d: dict) -> None:
    parts = []
    for name, lbl in (("four", "four seeds"), ("s23", "seeds 2-3 alone")):
        x = d[name]
        h, g = x["hint"], x["guard"]
        ph, pg = x["published"]
        parts.append(f"{lbl} HINT {h['state']} {C.f(h.get('ratio'))} / GUARD {g['state']} "
                     + (f"{g['mean_d']:+.3f}" if C.fin(g.get("mean_d")) else "–")
                     + f" (D-031 published {ph:.3f} / {pg:+.3f})")
    L.append(f"26.08 re-scored on this run table ({OLD_A9} / {OLD_A6F}, sets {OLD_SETS[SEEDS_1]} / "
             f"{OLD_SETS[SEEDS_2]}; beside, not criteria): " + "; ".join(parts))


def _t(v: float) -> str:
    return "none (∞)" if v == math.inf else (f"{v:.2f}" if C.fin(v) else "– (no run)")


def _late_details(L: list, lo: dict, seeds) -> None:
    s = f"{seeds[0]}-{seeds[-1]}"
    parts = []
    for lab in (A6F, A9):
        x = lo[lab]
        late = ("not recorded" if not x["events"] else
                f"{len(x['late'])} of {x['events']} runs" + (f" {x['late']}" if x["late"] else ""))
        ov = ("not recorded" if not x["overrun_n"] else
              f"recorded on {x['overrun_n']} of {x['n']} runs, median {x['overrun_median']:.2f} s, max "
              f"{x['overrun_max']:.2f} s")
        parts.append(f"{lab}: incumbent recorded only at the end (late) {late}; cuOpt's time-limit overrun {ov}")
    L.append(f"late and overrun cuOpt incumbents (reported, seeds {s}; an incumbent published only at the end raises "
             "A6F's P more than A9's): " + "; ".join(parts))


def render(rep: dict) -> str:
    L = [f"D-034: frozen-v2 re-read on cuOpt {rep['cuopt']} — {A9} ({rep['config']}, run hash {rep['run_hash']}) vs "
         f"{A6F} (A6F@r13x's job, {rep['a6f_hash']}), same window per block, 17 instances, 120 s, ext; stage 1 {SET_1} "
         f"(seeds 0-1), stage 2 {SET_2} (seeds 2-3, only through the stage-2 gate); rules fixed before any run "
         f"(D-022's hint / guard, C1's legs + D-034's version and unchanged-partners legs); development, descriptive "
         f"(D-010)"]
    for rd in rep["readings"]:
        if len(rep["readings"]) > 1:
            L.append("== failed runs kept (D-002 §6; the reading that leads) ==" if rd["keep_failed"] else
                     "== failed runs excluded (the letter), beside — not the reading that leads ==")
        _verdicts(L, rd)
    L.append("")
    L.append(f"beside (not gating): {rep['frozen_v2']['text']}; job files: "
             + "; ".join(x["text"] for x in rep["job_files"].values()))
    for s in rep["sets"]:
        w, vo = rep["windows"].get(s) or {}, rep["voids"][s]
        L.append(f"beside (not gating): {s}: windows {w if w else 'none yet'}; voids {vo['n']}"
                 + (f" ({', '.join(f'{k} {v}' for k, v in sorted(vo['reasons'].items()))}; each voided block rerun "
                    "whole)" if vo["n"] else "")
                 + (f"; rows no rule reads: {rep['other_rows'][s]}" if rep["other_rows"][s] else ""))
    if rep["failed_runs"]:
        L.append(f"failed runs: {', '.join(rep['failed_runs'])}")
    for rd in rep["readings"]:
        L.append("")
        how = "kept (D-002 §6; the reading that leads)" if rd["keep_failed"] else "excluded (the letter)"
        L.append(f"== details: failed runs {how} ==")
        _legs(L, f"{SET_1} (stage 1)", rd["stage1"])
        if rd["stage2_ran"]:
            _legs(L, f"{SET_2} (stage 2)", rd["stage2"])
        cells = {**rd["stage1"]["cells"], **rd["stage2"]["cells"]}
        a9c = {k: c for k, c in cells.items() if k[1] == A9}
        if a9c:
            n_ok = sum(1 for c in a9c.values() if c["flag"]["ok"])
            L.append(f"{A9}'s CUDA flag as written (yield, gating) on {n_ok} of {len(a9c)} runs; beside (not gating): "
                     f"LP decode gate open on "
                     f"{sum(1 for c in a9c.values() if c['decoder']['gate'] == 'open')} of {len(a9c)}")
        if cells:
            ok = sum(1 for c in cells.values() if not c["version"]["problems"])
            okp = sum(1 for c in cells.values() if not c["partners"]["problems"])
            L.append(f"cuOpt {CUOPT} recorded (version leg) on {ok} of {len(cells)} runs present; unchanged partners "
                     f"on {okp} of {len(cells)}")
        fin = rd["final"]
        if fin["state"] == "read" or rd["stage2_ran"]:
            p = fin["partners"]
            L.append("partner values in both stages: " + ("the same" if p["ok"] else
                     f"NOT the same {p['diff'] or p['multi']} — the four-seed reading is not computed"))
        if rd["s1"] is not None:
            _rules_details(L, rd["s1"], "stage 1, seeds 0-1", rep["beats"])
        if fin["state"] == "read":
            after = fin["after_closed_gate"]
            _rules_details(L, fin["four"], "final, seeds 0-3" + (", after a closed gate — beside, cannot change the "
                                                                  "outcome" if after else ""), rep["beats"])
            g = fin["s23"]["guard"]
            L.append(f"  beside, seeds 2-3 alone: HINT {fin['s23']['hint']['state']} "
                     f"({C.f(fin['s23']['hint'].get('ratio'))}), GUARD {g['state']} ({C.f(g.get('mean_d'))}), FLOOR "
                     f"{fin['s23']['floor']['state']}")
            L.append(f"stage-1 JSON (seeds 0-1 half of the final reading): {rd['vs_stage1']['text']}")
        if rd["weak"] is None:
            L.append("26.10's weak set: not read (stage 1 INVALID)")
        else:
            _weak_details(L, rd["weak"])
        _d031_details(L, rd["d031"])
        if rd["cross"] is None:
            L.append("26.08 -> 26.10, chromaticindex1024-7, late / overrun: not read (stage 1 INVALID)")
            continue
        _cross_details(L, rd["cross"])
        L.append(f"{CHROMATIC}: cuOpt's first incumbent (s; D-018's S_first reading; a run without a cuOpt incumbent = "
                 "∞), 26.10 A6F / A9 -> S_first = t(A9) / t(A6F); beside, 26.08 (A6F@c1r / A9@c1r, cross-day; 6.5–12.2 "
                 "s alone vs ~65 s inside A9 recorded):")
        for x in rd["chromatic"]:
            L.append(f"  s{x['seed']}: {_t(x['t_a6f'])} / {_t(x['t_a9'])} -> S_first {C.f(x['s_first'], 2)}; 26.08 "
                     f"{_t(x['old_t_a6f'])} / {_t(x['old_t_a9'])} -> {C.f(x['old_s_first'], 2)}")
        _late_details(L, rd["late"], rd["seeds"])
    L.append("")
    lead = rep["readings"][0]
    bad = {st["set"] for st in (lead["stage1"], lead["stage2"]) if st["validity"]["verdict"] == "INVALID"}
    c21 = [x for x in rep["comp21"] if x["set"] not in bad]
    L.append(f"{COMP21}: cuOpt alone ({A6F}) per seed — "
             + "; ".join(f"s{x['seed']} " + (f"{x['status']}, cuOpt rc {x['rc']}" if x["run"] else "no run yet")
                         for x in c21)
             + (f"; not read on {sorted(bad)} (INVALID)" if bad else "")
             + f" ({sum(1 for x in c21 if x['status'] == 'failed')} failed; on 26.08 cuOpt alone crashed with rc -11 "
               "on 3 of 4 seeds; a change in the count is cross-day, not a version effect)")
    L.append(f"  {BERK}")
    return "\n".join(L)


def _json(rep: dict) -> dict:
    def strip(rd: dict) -> dict:
        out = {k: v for k, v in rd.items() if k not in ("stage1", "stage2")}
        for name in ("stage1", "stage2"):
            x = rd[name]
            out[name] = {k: v for k, v in x.items() if k != "cells"} | dict(
                runs={f"{i} {lab} s{s}": dict(run_id=c["row"]["run_id"], pt=c["row"].get("pt"),
                                              status=c["row"].get("status"), window_id=c["row"].get("window_id"),
                                              flag=c["flag"], decoder=c["decoder"], version=c["version"],
                                              partners=c["partners"])
                      for (i, lab, s), c in x["cells"].items()})
        return out
    pins = {s: {k: v for k, v in x.items() if k != "expected"} for s, x in rep["job_files"].items()}
    return C.jsonable(dict(rep, job_files=pins, readings=[strip(rd) for rd in rep["readings"]]))


def _incumbents(path: Path | None) -> pd.DataFrame | None:
    """incumbents_checked.parquet's `run_id` / `beats_ref`, or None when the file or a column is not there."""
    if path is None or not Path(path).exists():
        return None
    try:
        return pd.read_parquet(path, columns=["run_id", "beats_ref"])
    except (OSError, ValueError, KeyError):
        return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="d034_report", description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs", type=Path, default=DATASETS / "runs.parquet")
    ap.add_argument("--root", type=Path, default=ROOT, help="the run directories' root (run_dir is relative to it)")
    ap.add_argument("--failed", choices=("both", "exclude", "keep"), default="both")
    ap.add_argument("--json", type=Path, help="write the report as JSON here too (the stage-1 reading: "
                    f"{STAGE1_JSON})")
    ap.add_argument("--stage1-json", type=Path, default=None,
                    help=f"the stage-1 reading saved when it was read (default: {STAGE1_JSON} under --root if it "
                    "exists)")
    ap.add_argument("--incumbents", type=Path, default=DATASETS / "incumbents_checked.parquet",
                    help="checked incumbents (beats_ref per incumbent), for the per-instance count")
    ap.add_argument("--due", action="store_true", help="the reading is due: an INCOMPLETE stage 1 is § Outcomes (e)")
    ap.add_argument("--revision", default=None, help="the commit D-034's code was fixed in (the journal names it): every "
                    "run's env.git.revision must be it or later with src/ and configs/ unchanged; without it only "
                    "env.git.dirty is checked")
    a = ap.parse_args(argv)
    try:
        runs = pd.read_parquet(a.runs)
        s1 = a.stage1_json
        if s1 is None and (a.root / STAGE1_JSON).exists():
            s1 = a.root / STAGE1_JSON
        rep = report(runs, a.root, a.failed, stage1_json=s1, incumbents=_incumbents(a.incumbents), due=a.due,
                     revision=a.revision)
    except (OSError, ValueError, mj.JobError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    print(render(rep))
    if a.json:
        a.json.write_text(json.dumps(_json(rep), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
