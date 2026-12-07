"""`tools/d034_report.py` (D-034, as revised before any run: frozen-v2 re-read on cuOpt 26.10 — C1's set with cuOpt
alone in the same window, two seeds first, four on a hint) on synthetic run tables and run directories — no solver,
no GPU. The expected runs: the pinned job files (ids from the file when it hashes to D-034's sha256; a drifted writer
is a note, a modified file is refused). Validity per set: C1's six legs as d031_report reads them, the version leg (the cuOpt
command's --expect-cuopt 26.10 and 26.10 interpreter, env.versions.cuopt "26.10.0", cuopt.summary.json "26.10.00"
where held; a summary-less cuOpt passes on the command line and is counted) and the unchanged-partners leg (EA / SCIP
versions, kernel, driver; the four-seed reading only with the same partner values in both stages). The criteria: D-022's
hint and guard (its own functions), the FLOOR (A6F P̄ < 0.10 on >= 6 of the fixed 11), the stage-2 gate (read at 68 of
68; (i) the hint or (ii) W_cu(26.10)), the final reading only at 136 VALID, the outcome as the first match of (e), (d),
(c), (b), (a) on the result's seeds; beside: the stage-1 JSON comparison, D-031's 26.08 numbers re-scored, beats_ref,
W_cu's no-ratio rule, crashed cells, S_first = ∞, late / overrun incumbents; the CLI."""
from __future__ import annotations

import importlib.util
import json
import math
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from itrea import cli
from itrea.analysis.stats import effect_d
from itrea.experiments import make_jobs as mj
from itrea.experiments import pair

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("d034_report", ROOT / "tools" / "d034_report.py")
M = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(M)
R, D22, D31 = M.R, M.D22, M.D31

EXT = pair.resolve_harness("ext")
DEV = M.development_instances()
ELEVEN = list(M.C1_INSTANCES)
OTHERS = [i for i in DEV if i not in ELEVEN]
A9, A6F = M.A9, M.A6F
OLD_A9, OLD_A6F = M.OLD_A9, M.OLD_A6F
NO = object()                                  # "write no such file"
PY2610 = str(Path.home() / "venvs" / "itrea-cuopt2610" / "bin" / "python")   # D-034: exactly this path
PY2608 = "/home/user/git_repositories/i-trea-ii/.venv/bin/python"
EA_V = dict(python="3.12.3", numpy="2.4.6", scipy="1.18.1", highspy="1.15.1", numba="0.64.0", redis="8.1.0",
            pyscipopt="6.2.1", cupy="14.2.0", cuda_runtime=13020, cuda_driver=13000)
SOLVER_V = dict(python="3.12.3", numpy="2.4.6", pyscipopt="6.2.1", scip="10.0")


def cuopt_cmd(interp: str = PY2610, expect: str | None = "26.10") -> list[str]:
    """The runner's record of the cuOpt process's command (as run.json `processes` holds it on the real runs)."""
    c = ["systemd-run", "--user", "--scope", "--quiet", "-p", "MemoryMax=24576M", "taskset", "-c", "1,2,3", interp,
         "-m", "itrea.solvers.cuopt_run", "--seed", "0", "--budget", "120", "--cpu-threads", "5", "--gpu-mem-gb", "24"]
    return c + (["--expect-cuopt", expect] if expect is not None else []) + ["--mip-gap-zero"]


def env(cuopt="26.10.0", kernel="6.17.0-1031-nvidia", driver="580.173.02") -> dict:
    return dict(versions=dict(python="3.12.3", numpy="2.4.6", cuopt=cuopt, scip="10.0"),
                gpu=dict(name="NVIDIA GB10", driver=driver, cuda="13.0"), kernel=kernel,
                git=dict(revision="0" * 40, dirty=False, dirty_paths=[]))


class World:
    """Stage 1 complete and valid (every P 0.4 unless set; seeds 0-1), stage 2 only with `stage2` (seeds 2-3); every run
    records cuOpt 26.10 (run.json's environment, cuopt.summary.json, the cuOpt command's --expect-cuopt and 26.10
    interpreter) and phase 1's partner versions (EA and SCIP summaries on A9, kernel and driver); the same jobs on 26.08
    (A9@c1r / A6F@c1r, sets c1r-ysync-ld0 seeds 0-1 and c1r-ysync-ld0-s23 seeds 2-3, all 0.4); A0 on the 17 (set dev,
    0.8)."""

    def __init__(self, root: Path, stage2: bool = False):
        self.root, self.stage2 = root, stage2
        self.exp = {(k, s): v for s, _ in M.STAGES for k, v in M.expected(s).items()}
        self.p = {k: 0.4 for k, _ in self.exp}
        self.old = {(i, lab, s): 0.4 for i in DEV for lab in (OLD_A9, OLD_A6F) for s in M.SEEDS}
        self.old_row: dict = {}
        self.a0 = {(i, s): 0.8 for i in DEV for s in (0, 1)}
        self.t_first: dict = {}                # (instance, label, seed) -> (t, event) for new and old rows
        self.row: dict = {}
        self.rj: dict = {}
        self.cs: dict = {}
        self.sv: dict = {}
        self.summ: dict = {}
        self.events: dict = {}
        self.window: dict = {}
        self.drop: set = set()

    def set_p(self, inst: str, label: str, seeds_p, seeds=(0, 1, 2, 3)) -> None:
        for s, v in zip(seeds, seeds_p):
            self.p[(inst, label, s)] = v

    def set_old(self, inst: str, label: str, seeds_p, seeds=(0, 1, 2, 3)) -> None:
        for s, v in zip(seeds, seeds_p):
            self.old[(inst, label, s)] = v

    def _tf(self, k) -> dict:
        t, ev = self.t_first.get(k, (5.0, True))
        return dict(cuopt_t_first=t, cuopt_t_first_event=ev)

    def build(self) -> pd.DataFrame:
        rows = []
        for (k, set_), rid in self.exp.items():
            if k in self.drop or (set_ == M.SET_2 and not self.stage2):
                continue
            inst, lab, s = k
            rw = dict(run_id=rid, set=set_, instance=inst, arm=lab, seed=s, budget=120.0, status="completed",
                      attempt=0, pt=self.p[k], harness=json.dumps(EXT, sort_keys=True), cuda_compiled_on_clock=False,
                      synthetic=False, block_void=False, window_id=self.window.get(k, f"W-{set_}"),
                      exit_codes=json.dumps({"cuopt": 0}), crashed=False, **self._tf(k))
            rw.update(self.row.get(k, {}))
            d = self.root / "traces" / "raw" / set_ / str(rw["run_id"]).split("#")[0]
            d.mkdir(parents=True, exist_ok=True)
            rj = dict(run_id=rid, config=dict(harness=EXT), compiled_on_clock_cuda=False,
                      cupy_cache=dict(compiled_on_clock=False), env=env(),
                      processes=[dict(role="cuopt", cmd=cuopt_cmd(), stopped_by_runner=False)])
            rj.update(self.rj.get(k, {}))
            (d / "run.json").write_text(json.dumps(rj))
            cs = self.cs.get(k, dict(versions=dict(python="3.12.3", cuopt="26.10.00"), overrun_s=0.5))
            if cs is not NO:
                (d / "cuopt.summary.json").write_text(json.dumps(cs))
            if k in self.events:
                (d / "cuopt.events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in self.events[k]))
            if lab == A9 and not (k in self.summ and self.summ[k] is None):
                st = dict(state="verified", sched_active="yield", sched_at_end="yield", active=True)
                sm = dict(P=48, gene_dtype="float64", compiled_on_clock=False, cuda_sched=st, phase_events_block=False,
                          generations=100 + s, lp_decode=dict(gate="open", gate_why="lp_done", gate_t=20.0),
                          versions=dict(EA_V))
                sm.update(self.summ.get(k) or {})
                (d / "ea.summary.json").write_text(json.dumps(sm))
            sv = self.sv.get(k, dict(versions=dict(SOLVER_V)) if lab == A9 else NO)
            if sv is not NO:
                (d / "solver.summary.json").write_text(json.dumps(sv))
            rw["run_dir"] = str(d.relative_to(self.root))
            rows.append(rw)
        for (i, lab, s), v in self.old.items():
            rw = dict(run_id=f"{i}__{lab}__s{s}__120s__old", set=M.OLD_SETS[(0, 1) if s < 2 else (2, 3)],
                      instance=i, arm=lab, seed=s, budget=120.0, status="completed", attempt=0, pt=v, synthetic=False,
                      block_void=False, window_id="W-old", run_dir="", crashed=False, **self._tf((i, lab, s)))
            rw.update(self.old_row.get((i, lab, s), {}))
            rows.append(rw)
        for (i, s), v in self.a0.items():
            rows.append(dict(run_id=f"{i}__A0__s{s}__120s__a0", set="dev", instance=i, arm="A0", seed=s, budget=120.0,
                             status="completed", attempt=0, pt=v, synthetic=False, block_void=False, run_dir=""))
        return pd.DataFrame(rows)

    def report(self, failed: str = "both", **kw) -> dict:
        return M.report(self.build(), self.root, failed, **kw)


def _first(rep) -> dict:
    return rep["readings"][0]


def _verdict_lines(text: str) -> list[str]:
    return [x for x in text.splitlines() if x.split(" ")[0] in ("VALIDITY", "HINT", "GUARD", "FLOOR", "STAGE-2",
                                                                "FINAL", "RESULT")]


def _line(text: str, start: str) -> str:
    return next(x for x in text.splitlines() if x.startswith(start))


# ============================================================================================ the job files
@pytest.mark.parametrize("set_, seeds", M.STAGES)
def test_expected_ids_are_the_pinned_job_files(set_, seeds):
    """Each stage's 68 expected ids are the ids of its committed job file (taken from the file); the jobs carry cuopt
    26.10, the labels A9@c1rc2610 / A6F@c1rc2610 and the pinned run hashes; the writer's bytes and the file hash to
    D-034's sha256 and give the same ids."""
    rel, pin = M.JOB_FILES[set_]
    jobs = [json.loads(x) for x in (ROOT / rel).read_text().splitlines()]
    exp = M.expected(set_)
    assert len(exp) == 68 and set(exp.values()) == {pair.run_id_for(j) for j in jobs}
    assert {k[1] for k in exp} == {A9, A6F} and {k[2] for k in exp} == set(seeds) and {k[0] for k in exp} == set(DEV)
    assert {j["cuopt"] for j in jobs} == {"26.10"} and {j["variant"] for j in jobs} == {"c1rc2610"}
    assert {pair.run_hash(j) for j in jobs if j["arm"] == "A9"} == {M.A9_HASH}
    assert {pair.run_hash(j) for j in jobs if j["arm"] == "A6F"} == {M.A6F_HASH}
    assert M.D31.sha256(ROOT / rel) == pin
    assert M.hashlib.sha256(M._writer_bytes(M.jobs_for(set_))).hexdigest() == pin
    pins = M.job_pins(ROOT)[set_]
    assert pins["state"] == "same" and pins["source"] == "file" and pins["drift"] is None and pins["expected"] == exp
    assert not set(exp.values()) & set(R.expected(M.A9C, D31.SET_01).values())     # new ids: the version, in the label


def test_sha256_pin_refuses_a_modified_job_file(tmp_path, capsys):
    """A job file under --root that hashes differently from D-034's pin is refused (exit 2); an absent one falls back to
    the writer's ids (which hash to the pin); the committed bytes pass and are the source of the ids."""
    w = World(tmp_path)
    runs = tmp_path / "runs.parquet"
    w.build().to_parquet(runs)
    assert {(v["state"], v["source"]) for v in M.job_pins(tmp_path).values()} == {("absent", "writer")}
    (tmp_path / "jobs").mkdir()
    for rel, _ in M.JOB_FILES.values():
        shutil.copy(ROOT / rel, tmp_path / rel)
    assert {(v["state"], v["source"]) for v in M.job_pins(tmp_path).values()} == {("same", "file")}
    assert M.main(["--runs", str(runs), "--root", str(tmp_path)]) == 0
    capsys.readouterr()
    p = tmp_path / M.JOB_FILES[M.SET_2][0]
    b = bytearray(p.read_bytes())
    b[-3] = ord("9") if b[-3] != ord("9") else ord("8")
    p.write_bytes(bytes(b))
    with pytest.raises(ValueError, match="differs from D-034's pin"):
        M.report(w.build(), tmp_path)
    assert M.main(["--runs", str(runs), "--root", str(tmp_path)]) == 2
    assert "differs from D-034's pin" in capsys.readouterr().err
    p.unlink()
    assert M.main(["--runs", str(runs), "--root", str(tmp_path)]) == 0


def test_a_drifted_writer_is_a_note_when_the_pinned_file_is_there(tmp_path, monkeypatch, capsys):
    """make_jobs' writer drifts (its bytes or its pins move): with the pinned job file under --root the ids come from
    the file and the drift is a note (exit 0); without the file there is no pinned source and the report refuses."""
    real = mj.c1_rerun

    def drifted(*a, **kw):                         # the same jobs, the keys in another order: other bytes
        return [dict(sorted(j.items())) for j in real(*a, **kw)]
    monkeypatch.setattr(mj, "c1_rerun", drifted)
    (tmp_path / "jobs").mkdir()
    for rel, _ in M.JOB_FILES.values():
        shutil.copy(ROOT / rel, tmp_path / rel)
    pins = M.job_pins(tmp_path)
    assert {v["source"] for v in pins.values()} == {"file"}
    assert all("writer now writes sha256" in v["drift"] for v in pins.values())
    assert "note (not an exit): make_jobs' writer now writes" in pins[M.SET_1]["text"]
    assert pins[M.SET_1]["expected"] == M._ids(
        [json.loads(x) for x in (ROOT / M.JOB_FILES[M.SET_1][0]).read_text().splitlines()], M.SET_1, "x")
    monkeypatch.setitem(mj.C1R_A9, M.A9C, (M.CONFIG, "000000000000"))      # the writer's pins moved: it refuses
    pins = M.job_pins(tmp_path)
    assert all("no longer writes D-034's jobs" in v["drift"] for v in pins.values())
    (tmp_path / M.JOB_FILES[M.SET_2][0]).unlink()
    with pytest.raises(ValueError, match="no pinned source of the expected ids"):
        M.job_pins(tmp_path)


# ============================================================================================ stage 1 and the gate
def test_valid_stage1_hint_present_opens_the_gate(tmp_path):
    """A9 0.3 vs A6F 0.4 on the fixed 11, equal elsewhere: stage 1 VALID 68 of 68; hint 0.75 present, guard 11 x
    0.25 / 17 holds, FLOOR not at floor (0 of 11 below 0.10); STAGE-2 GATE OPEN by (i); FINAL READING INCOMPLETE (68 of
    136); the result: stage 1, two seeds, stage 2 owed, (a) cannot apply -> none. The verdict lines come first, in the
    order VALIDITY, VALIDITY, HINT, GUARD, FLOOR, STAGE-2 GATE, FINAL, RESULT."""
    w = World(tmp_path)
    for i in ELEVEN:
        w.set_p(i, A9, (0.3, 0.3))
    rep = w.report()
    rd = _first(rep)
    assert len(rep["readings"]) == 1 and not rep["failed_runs"]
    assert rd["stage1"]["validity"]["verdict"] == "VALID" and rd["stage1"]["n_present"] == 68
    assert rd["s1"]["hint"]["state"] == "present" and rd["s1"]["hint"]["ratio"] == pytest.approx(0.75)
    assert rd["s1"]["floor"]["state"] == "not at floor" and rd["s1"]["floor"]["n_below"] == 0
    assert rd["s1"]["guard"]["state"] == "holds" and rd["s1"]["guard"]["mean_d"] == pytest.approx(11 * 0.25 / 17)
    assert rd["gate"]["state"] == "OPEN" and rd["gate"]["by"] == ["(i)"] and not rd["stage2_ran"]
    assert rd["final"]["state"] == "INCOMPLETE" and rd["final"]["n_present"] == 68
    assert rd["result"]["row"] is None and "stage 2 owed" in rd["result"]["source"]
    assert rd["seeds"] == [0, 1]
    text = M.render(rep)
    lines = text.splitlines()
    head = _verdict_lines(text)
    assert head == lines[1:len(head) + 1]                              # the verdict lines open the output
    assert [x.split(" ")[0] for x in head] == ["VALIDITY", "VALIDITY", "HINT", "GUARD", "FLOOR", "STAGE-2", "FINAL",
                                               "RESULT"]
    assert head[0] == f"VALIDITY stage 1 ({M.SET_1}, seeds 0-1): VALID (68 of 68); version from the command line: " \
                      "0 runs"
    assert head[1] == f"VALIDITY stage 2 ({M.SET_2}, seeds 2-3): not run (0 of 68 runs in the table)"
    assert head[2].startswith("HINT present (stage 1, seeds 0-1): ratio of means of P(120) A9 / A6F over the fixed 11 "
                              "= 0.750 (0.300 / 0.400; present iff <= 0.95)")
    assert "beside: without the 0 instance(s) where both arms have P = 1 on every seed, ratio 0.750 over 11" in head[2]
    assert head[3].startswith("GUARD holds (stage 1, seeds 0-1)")
    assert head[4].startswith(f"FLOOR not at floor (stage 1, seeds 0-1): {A6F} P̄ < 0.1 on 0 of the fixed 11 (AT FLOOR "
                              "iff >= 6)")
    assert head[5].startswith("STAGE-2 GATE: OPEN (stage 1 VALID; opened by (i): (i) HINT present (ratio 0.750")
    assert head[6] == "FINAL READING: INCOMPLETE (68 of 136) — stage 2 owed; every reported block stays on seeds 0-1"
    assert head[7].startswith("RESULT (stage 1, seeds 0-1 — two seeds; stage 2 owed (stage 2 not complete, 0 of 68); "
                              "(a) cannot apply): none: (a) cannot apply on two seeds")
    assert "AT FLOOR (" not in text


def test_hint_absent_closes_the_gate_and_stage1_is_the_result(tmp_path):
    """A9 = A6F everywhere: ratio 1.0 absent; W_cu(26.10) is empty, so (ii) is not met; the gate closes; stage 1's
    reading is the result, § Outcomes (b)."""
    w = World(tmp_path)
    rd = _first(w.report())
    assert rd["s1"]["hint"]["state"] == "absent" and rd["s1"]["hint"]["ratio"] == pytest.approx(1.0)
    assert rd["gate"]["state"] == "CLOSED" and not rd["w_cu"]["ii"] and rd["w_cu"]["weak"] == []
    assert rd["result"]["source"].startswith("stage 1, seeds 0-1; the gate closed") and rd["result"]["row"] == "b"
    text = M.render(w.report())
    gl = _line(text, "STAGE-2 GATE:")
    assert gl.startswith("STAGE-2 GATE: CLOSED (stage 1 VALID; (i) HINT absent (ratio 1.000, present iff <= 0.95); "
                         "(ii) not met: W_cu(26.10) = 0 instance(s), 0 with A6F P̄ < 1 (needs >= 3), no ratio")
    assert gl.endswith("stage 2 does not run unless Berk asks for it; stage 1's reading is the result)")
    res = _line(text, "RESULT")
    assert res.startswith("RESULT (stage 1, seeds 0-1; the gate closed): D-034 § Outcomes (b) HINT absent (the "
                          "result's seeds) — the futility gate stops the line on 26.10")
    assert "default (Berk's to change): no v1 run starts until Berk answers" in res and "Berk's options" in res
    assert "FINAL READING: INCOMPLETE (68 of 136) — the gate is CLOSED" in text


@pytest.mark.parametrize("a9_p, state", [(0.38, "present"), (0.3805, "absent")])
def test_hint_threshold_is_095_on_the_fixed_11(tmp_path, a9_p, state):
    w = World(tmp_path)
    for i in ELEVEN:
        w.set_p(i, A9, (a9_p, a9_p))
    for i in OTHERS:                                                  # the other 6 never enter the hint
        w.set_p(i, A9, (0.9, 0.9))
    rd = _first(w.report())
    assert rd["s1"]["hint"]["state"] == state
    assert rd["gate"]["state"] == ("OPEN" if state == "present" else "CLOSED")


def test_gate_opens_on_condition_ii_alone(tmp_path):
    """HINT absent on the fixed 11 (A9 = A6F there), but W_cu(26.10) = three instances outside the 11 with A6F P̄ 0.8
    and A9 0.4 on seeds 0-1: >= 3 with A6F P̄ < 1, ratio 0.5 <= 0.95 -> OPEN by (ii), named; the outcome on two seeds
    while stage 2 is owed: (b) (HINT absent), (a) cannot apply. With two such instances, or with the three at A6F P̄ =
    1, (ii) is not met and the gate is CLOSED."""
    three = OTHERS[:3]
    w = World(tmp_path)
    for i in three:
        w.set_p(i, A6F, (0.8, 0.8))
        w.set_p(i, A9, (0.4, 0.4))
    rd = _first(w.report())
    assert rd["s1"]["hint"]["state"] == "absent"
    wc = rd["w_cu"]
    assert wc["weak"] == sorted(three) and wc["lt1"] == sorted(three) and wc["ratio_01"] == pytest.approx(0.5)
    assert wc["ii"] and rd["gate"]["state"] == "OPEN" and rd["gate"]["by"] == ["(ii)"]
    assert rd["result"]["row"] == "b" and "two seeds; stage 2 owed" in rd["result"]["source"]
    text = M.render(w.report())
    assert "STAGE-2 GATE: OPEN (stage 1 VALID; opened by (ii): (i) HINT absent" in text
    assert "(ii) met: W_cu(26.10) = 3 instance(s), 3 with A6F P̄ < 1 (needs >= 3), ratio of means A9 / A6F over it " \
           "on seeds 0-1 0.500 (needs <= 0.95)" in text
    assert "(ii) is futility-only and optimistic" in text
    w.set_p(three[2], A6F, (0.4, 0.4))
    rd = _first(w.report())
    assert not rd["w_cu"]["ii"] and rd["gate"]["state"] == "CLOSED" and rd["w_cu"]["ratio_01"] is None
    w2 = World(tmp_path / "w2")
    for i in three:
        w2.set_p(i, A6F, (1.0, 1.0))
        w2.set_p(i, A9, (0.4, 0.4))
    wc = _first(w2.report())["w_cu"]
    assert wc["weak"] == sorted(three) and wc["lt1"] == [] and not wc["ii"] and wc["ratio_01"] == pytest.approx(0.4)


def test_incomplete_stage1_leaves_the_gate_unread_until_68_of_68(tmp_path):
    """A run outside the 11 missing: INCOMPLETE (67 of 68), the hint reads (its 44 runs are in), the guard has no
    partial mean, the gate is not read (INCOMPLETE: the missing blocks run first); no outcome unless the reading is due
    (--due: (e)); a run of the 11 missing leaves the hint INCOMPLETE."""
    w = World(tmp_path)
    for i in ELEVEN:
        w.set_p(i, A9, (0.3, 0.3))
    w.drop.add(("glass4", A9, 1))
    rd = _first(w.report())
    assert rd["stage1"]["validity"]["verdict"] == "INCOMPLETE" and rd["stage1"]["n_present"] == 67
    assert rd["s1"]["hint"]["state"] == "present" and rd["s1"]["guard"]["state"] == "INCOMPLETE"
    assert rd["s1"]["guard"]["missing"] == [("glass4", A9, 1)]
    assert rd["gate"]["state"] == "INCOMPLETE" and "67 of 68" in rd["gate"]["why"]
    assert "the missing blocks run first" in rd["gate"]["why"]
    assert rd["result"]["source"] is None and rd["result"]["row"] is None
    text = M.render(w.report())
    assert f"VALIDITY stage 1 ({M.SET_1}, seeds 0-1): INCOMPLETE (67 of 68)" in text
    assert "RESULT: none yet (stage 1 INCOMPLETE (67 of 68): no outcome yet; when the reading is due (--due) this is " \
           "§ Outcomes (e)" in text
    rd = _first(w.report(due=True))
    assert rd["result"]["row"] == "e" and "when the reading is due" in rd["result"]["why"]
    assert "RESULT (stage 1 (seeds 0-1)): D-034 § Outcomes (e) stage 1 INVALID, or INCOMPLETE when the reading is due" \
        in M.render(w.report(due=True))
    w.drop = {("sing44", A6F, 0)}
    rd = _first(w.report())
    assert rd["s1"]["hint"]["state"] == "INCOMPLETE" and rd["s1"]["hint"]["missing"] == [("sing44", A6F, 0)]
    assert rd["s1"]["floor"]["state"] == "INCOMPLETE"


def test_empty_table_is_incomplete_0_of_68(tmp_path):
    w = World(tmp_path)
    w.drop = {k for k, _ in w.exp}
    rep = w.report()
    rd = _first(rep)
    assert rd["stage1"]["validity"]["verdict"] == "INCOMPLETE" and rd["stage1"]["n_present"] == 0
    assert rd["gate"]["state"] == "INCOMPLETE" and rd["final"]["state"] == "INCOMPLETE"
    assert rd["weak"]["state"] == "INCOMPLETE" and rd["weak"]["evaluation"] is None
    text = M.render(rep)
    assert f"VALIDITY stage 1 ({M.SET_1}, seeds 0-1): INCOMPLETE (0 of 68)" in text
    assert "STAGE-2 GATE: INCOMPLETE (stage 1 INCOMPLETE, 0 of 68 runs: read only at 68 of 68" in text
    assert "FINAL READING: INCOMPLETE (0 of 136)" in text


# ============================================================================================ validity: version
@pytest.mark.parametrize("what", ["summary_2608", "summary_prerelease", "env_2608", "env_prerelease", "env_2_digit",
                                  "flag_2608", "no_flag", "interpreter_2608", "no_process"])
def test_version_leg_makes_the_set_invalid(tmp_path, what):
    """Each of the version leg's three conditions, and the exact strings: a 26.08 or a pre-release cuopt.summary.json, a
    26.08 / pre-release / "26.10.00" environment (exactly "26.10.0" is required), a command with --expect-cuopt 26.08
    or none, the phase-1 interpreter, no cuOpt process recorded: INVALID, the set and the leg named, no rule read, the
    gate CLOSED, § Outcomes (e)."""
    w = World(tmp_path)
    for i in ELEVEN:
        w.set_p(i, A9, (0.3, 0.3))
    k = ("sing44", A6F, 1)
    proc = lambda cmd: [dict(role="cuopt", cmd=cmd, stopped_by_runner=False)]          # noqa: E731
    if what == "summary_2608":
        w.cs[k] = dict(versions=dict(cuopt="26.08.00"))
    elif what == "summary_prerelease":
        w.cs[k] = dict(versions=dict(cuopt="26.10.00a294"))
    elif what == "env_2608":
        w.rj[k] = dict(env=env(cuopt="26.8.0"))
    elif what == "env_prerelease":
        w.rj[k] = dict(env=env(cuopt="26.10.0a294.post261013051018"))
    elif what == "env_2_digit":
        w.rj[k] = dict(env=env(cuopt="26.10.00"))
    elif what == "flag_2608":
        w.rj[k] = dict(processes=proc(cuopt_cmd(expect="26.08")))
    elif what == "no_flag":
        w.rj[k] = dict(processes=proc(cuopt_cmd(expect=None)))
    elif what == "interpreter_2608":
        w.rj[k] = dict(processes=proc(cuopt_cmd(interp=PY2608)))
    else:
        w.rj[k] = dict(processes=[dict(role="solver", cmd=["x"])])
    rd = _first(w.report())
    v = rd["stage1"]["validity"]
    assert v["verdict"] == "INVALID" and v["failing"] == ["version"] and len(v["legs"]["version"]) == 1
    assert v["legs"]["version"][0].startswith(f"sing44 {A6F} s1: ")
    assert rd["s1"] is None and rd["gate"]["state"] == "NOT READ" and "stage 1 INVALID (version)" in rd["gate"]["why"]
    assert rd["weak"] is None and rd["cross"] is None
    assert rd["result"]["row"] == "e" and rd["result"]["why"] == "stage 1 INVALID (version)"
    text = M.render(w.report())
    assert f"VALIDITY stage 1 ({M.SET_1}, seeds 0-1): INVALID — failing leg(s): version; no rule read on this set" \
        in text
    assert "HINT (stage 1, seeds 0-1): not read (stage 1 INVALID)" in text
    assert "FLOOR (stage 1, seeds 0-1): not read (stage 1 INVALID)" in text
    assert "RESULT (stage 1 (seeds 0-1)): D-034 § Outcomes (e)" in text


def test_version_leg_reads_the_command_line_when_cuopt_wrote_no_version(tmp_path):
    """No cuopt.summary.json because the runner stopped cuOpt after SCIP's proof (fhnw / krka / neos-960392's A9 on
    26.08), or a crash: the run passes on conditions 1-2 and is counted as "version from the command line" (the VALIDITY
    line prints the count). A summary without versions.cuopt with neither cause fails (second review, 2026-10-30)."""
    k = ("fhnw-binpack4-48", A9, 0)
    stopped = [dict(role="cuopt", stopped_by_runner=True, cmd=cuopt_cmd())]
    w = World(tmp_path)
    w.cs[k] = NO
    w.rj[k] = dict(processes=stopped, exit_codes={"cuopt": -9})
    rd = _first(w.report())
    v = rd["stage1"]["validity"]
    assert v["verdict"] == "VALID" and len(v["version_from_cmd"]) == 1
    assert "no cuopt.summary.json (the runner stopped cuOpt): version from the command line (--expect-cuopt 26.10, " \
           f"{PY2610})" in v["version_from_cmd"][0]
    text = M.render(w.report())
    assert f"VALIDITY stage 1 ({M.SET_1}, seeds 0-1): VALID (68 of 68); version from the command line: 1 run" in text
    assert "version from the command line (counted, passes on conditions 1-2): fhnw-binpack4-48 A9@c1rc2610 s0" in text
    w.cs[("glass4", A6F, 1)] = dict(status="bad_arguments")                  # no version, neither stopped nor failed
    v = _first(w.report())["stage1"]["validity"]
    assert v["verdict"] == "INVALID" and v["failing"] == ["version"]
    assert "neither stopped by the runner nor a failed run" in v["legs"]["version"][0]
    del w.cs[("glass4", A6F, 1)]
    w.rj[k] = dict(processes=[dict(role="cuopt", stopped_by_runner=True, cmd=cuopt_cmd(expect=None))])
    v = _first(w.report())["stage1"]["validity"]
    assert v["verdict"] == "INVALID" and v["failing"] == ["version"]
    assert "--expect-cuopt None" in v["legs"]["version"][0]
    w.rj[k] = dict(processes=stopped, env=env(cuopt="26.10.0a294"))                # condition 2 still applies
    v = _first(w.report())["stage1"]["validity"]
    assert v["verdict"] == "INVALID" and "env.versions.cuopt '26.10.0a294'" in v["legs"]["version"][0]


def test_version_state_on_the_interpreter_path():
    """The interpreter is the argument before `-m itrea.solvers.cuopt_run`; it must end with
    venvs/itrea-cuopt2610/bin/python (path parts)."""
    assert M._interpreter(cuopt_cmd()) == PY2610 and M._interpreter_ok(PY2610)
    assert M._interpreter(["python", "-m", "itrea.solvers.cuopt_run"]) == "python"
    assert not M._interpreter_ok("python") and not M._interpreter_ok(PY2608) and not M._interpreter_ok(None)
    assert not M._interpreter_ok("/x/myvenvs/itrea-cuopt2610/bin/python")
    assert M._interpreter(["python", "itrea.solvers.cuopt_run"]) is None and M._interpreter(None) is None


# ============================================================================================ validity: partners
@pytest.mark.parametrize("what", ["ea_cupy", "ea_numba", "ea_runtime_str", "ea_driver", "ea_no_versions", "ea_missing",
                                  "solver_scip", "solver_pyscipopt", "kernel", "driver"])
def test_partners_leg_makes_the_set_invalid(tmp_path, what):
    """Each condition of the unchanged-partners leg: an A9 EA summary with another CuPy / numba / CUDA runtime (as a
    string: exact, type included) / driver, without versions or missing on a completed run; a SCIP summary with another
    SCIP / PySCIPOpt; another kernel or GPU driver in run.json: INVALID on the partners leg."""
    w = World(tmp_path)
    k9 = ("glass4", A9, 0)
    if what.startswith("ea_"):
        v = dict(EA_V)
        if what == "ea_cupy":
            v["cupy"] = "14.3.0"
        elif what == "ea_numba":
            v["numba"] = "0.65.0"
        elif what == "ea_runtime_str":
            v["cuda_runtime"] = "13020"
        elif what == "ea_driver":
            v["cuda_driver"] = 13010
        w.summ[k9] = None if what == "ea_missing" else dict(versions=None if what == "ea_no_versions" else v)
        if what == "ea_missing":
            w.summ[k9] = None
    elif what == "solver_scip":
        w.sv[k9] = dict(versions=dict(SOLVER_V, scip="10.0.1"))
    elif what == "solver_pyscipopt":
        w.sv[k9] = dict(versions=dict(SOLVER_V, pyscipopt="6.3.0"))
    elif what == "kernel":
        w.rj[("glass4", A6F, 0)] = dict(env=env(kernel="7.0.0-1019-nvidia"))
    else:
        w.rj[("glass4", A6F, 0)] = dict(env=env(driver="580.178"))
    v = _first(w.report())["stage1"]["validity"]
    failing = v["failing"]
    assert v["verdict"] == "INVALID" and "partners" in failing
    if what != "ea_missing":                                        # a missing EA summary also fails the flag leg
        assert failing == ["partners"]
    assert len(v["legs"]["partners"]) == 1 and v["legs"]["partners"][0].startswith("glass4 ")


def test_partners_leg_passes_where_absent_and_notes_a_failed_a9_without_summary(tmp_path):
    """No solver.summary.json (or one without versions): nothing to check ("where present"); A6F carries no EA; a
    failed A9 run without an EA summary is noted, not charged (the flag leg's reading)."""
    w = World(tmp_path)
    w.sv[("glass4", A9, 0)] = NO
    w.sv[("glass4", A9, 1)] = dict(status="crashed")
    k = ("sing44", A9, 1)
    w.summ[k] = None
    w.row[k] = dict(status="failed", exit_codes=json.dumps({"cuopt": 0, "ea": -11}))
    rd = _first(w.report("keep"))
    v = rd["stage1"]["validity"]
    assert v["legs"]["partners"] == [] and v["verdict"] == "VALID"
    assert v["partner_notes"] == [f"sing44 {A9} s1: failed run without ea.summary.json: the EA's versions are unread "
                                  "(noted, not charged, as the flag leg reads it)"]
    assert rd["stage1"]["observed"]["ea.cupy"] == ['"14.2.0"'] and rd["stage1"]["observed"]["solver.scip"] == ['"10.0"']


def test_four_seed_reading_needs_the_same_partner_values_in_both_stages(tmp_path):
    """Both stages VALID, but stage 2's A9 runs have no SCIP summaries (the leg passes "where present"), so the stages
    do not show the same partner values: the four-seed reading is not computed and stage 1 stays the result, stage 2
    owed."""
    w = World(tmp_path, stage2=True)
    for i in ELEVEN:
        w.set_p(i, A9, (0.3,) * 4)
    for i in DEV:
        for s in (2, 3):
            w.sv[(i, A9, s)] = NO
    rd = _first(w.report())
    assert rd["stage2"]["validity"]["verdict"] == "VALID" and rd["final"]["state"] == "partners differ"
    assert rd["final"]["four"] is None and rd["result"]["row"] is None
    assert "the partner values differ between the stages" in rd["result"]["source"]
    text = M.render(w.report())
    assert _line(text, "FINAL READING").startswith("FINAL READING: not computed — the partner values differ between "
                                                   "the stages")


@pytest.mark.parametrize("what", ["none", "harness", "config", "cupy_a9", "window", "flag", "drop"])
def test_six_legs_are_d031s_read_set_under_the_new_labels(tmp_path, what):
    """The six C1 legs of `read_set` equal d031_report.read_set's on the same runs relabelled to D-030's labels (the
    same functions of c1r_report / c1_devtests), the version and partners legs beside them."""
    w = World(tmp_path)
    k9, k6 = ("sing44", A9, 1), ("sing44", A6F, 1)
    if what == "harness":
        w.rj[k6] = dict(config=dict(harness={}))
    elif what == "config":
        w.row[k9] = dict(run_id=w.exp[(k9, M.SET_1)].rsplit("__", 1)[0] + "__341267810eed")
    elif what == "cupy_a9":
        w.rj[k9] = dict(cupy_cache=dict(compiled_on_clock=True))
    elif what == "window":
        w.window[k9] = "W-other"
    elif what == "flag":
        w.summ[k9] = dict(cuda_sched=dict(state="read", sched_active="auto"))
    elif what == "drop":
        w.drop.add(k6)
    runs, ext = w.build(), M.C.ext_harness()
    to_old = {A9: OLD_A9, A6F: OLD_A6F}
    rel = runs.copy()
    rel["arm"] = [to_old.get(a, a) for a in rel["arm"]]
    rel = rel[rel["set"] == M.SET_1]
    exp = M.expected(M.SET_1)
    exp_old = {(i, to_old[lab], s): v for (i, lab, s), v in exp.items()}

    def back(x: str) -> str:
        return x.replace(f" {OLD_A9} s", f" {A9} s").replace(f" {OLD_A6F} s", f" {A6F} s")
    for keep in (True, False):
        mine = M.read_set(runs, tmp_path, M.SET_1, (0, 1), exp, keep, ext)
        ref = D31.read_set(rel, tmp_path, M.SET_1, (0, 1), exp_old, keep, ext)
        assert mine["validity"]["verdict"] == ref["validity"]["verdict"] and mine["n_present"] == ref["n_present"]
        for leg in R.LEGS:
            assert mine["validity"]["legs"][leg] == [back(x) for x in ref["validity"]["legs"][leg]], leg
        assert mine["validity"]["legs"]["version"] == [] and mine["validity"]["legs"]["partners"] == []


# ============================================================================================ failed runs
def test_failed_a6f_is_kept_and_the_letter_is_beside(tmp_path):
    """comp21-2idx's cuOpt alone crashes at seed 1 (failed, rc -11, no summary, P truncated 0.9): the kept reading
    leads — VALID, the crash counted in A6F's means, the version read from its command line (counted) —; the letter
    (exclude) is beside: INCOMPLETE 67 of 68, the gate not read there. comp21's line names the crash."""
    w = World(tmp_path)
    for i in ELEVEN:
        w.set_p(i, A9, (0.3, 0.3))
    k = ("comp21-2idx", A6F, 1)
    w.row[k] = dict(status="failed", crashed=True, exit_codes=json.dumps({"cuopt": -11}))
    w.p[k] = 0.9
    w.cs[k] = NO
    rep = w.report()
    assert rep["failed_runs"] == [w.exp[(k, M.SET_1)]]
    keep, excl = rep["readings"]
    assert keep["keep_failed"] and not excl["keep_failed"]
    assert keep["stage1"]["validity"]["verdict"] == "VALID" and keep["stage1"]["validity"]["deviation"]
    assert "(failed run): version from the command line" in keep["stage1"]["validity"]["version_from_cmd"][0]
    assert keep["s1"]["hint"]["mean_P_a6f"] == pytest.approx((10 * 0.4 + (0.4 + 0.9) / 2) / 11)
    assert keep["gate"]["state"] == "OPEN"
    assert excl["stage1"]["validity"]["verdict"] == "INCOMPLETE" and excl["stage1"]["n_present"] == 67
    assert excl["gate"]["state"] == "INCOMPLETE"
    c21 = {x["seed"]: x for x in rep["comp21"]}
    assert c21[1]["status"] == "failed" and c21[1]["rc"] == -11 and c21[0]["status"] == "completed"
    assert not c21[2]["run"] and not c21[3]["run"]
    assert keep["cross"]["rows"]["comp21-2idx"]["a6f"]["new_crashed"]
    text = M.render(rep)
    lines = text.splitlines()
    i_keep = lines.index("== failed runs kept (D-002 §6; the reading that leads) ==")
    i_excl = lines.index("== failed runs excluded (the letter), beside — not the reading that leads ==")
    assert i_keep == 1 and i_excl > i_keep
    assert f"VALIDITY stage 1 ({M.SET_1}, seeds 0-1): VALID (68 of 68); version from the command line: 1 run" in text
    assert "comp21-2idx: cuOpt alone (A6F@c1rc2610) per seed — s0 completed, cuOpt rc 0; s1 failed, cuOpt rc -11; " \
           "s2 no run yet; s3 no run yet (1 failed" in text
    assert "  *comp21-2idx                0.400      0.650×" in text                 # the crashed 26.10 cell marked
    assert len(w.report("keep")["readings"]) == 1 and len(w.report("exclude")["readings"]) == 1


# ============================================================================================ the floor
def test_floor_is_six_of_the_fixed_11_below_010_and_selects_outcome_c(tmp_path):
    """AT FLOOR iff A6F P̄ < 0.10 on at least 6 of the fixed 11: 6 instances at 0.05 -> AT FLOOR; 5 -> not; exactly 0.10
    is not below. The FLOOR never changes the HINT or the gate (present hint -> OPEN); on a closed gate with the hint
    absent it selects (c) before (b); a failing guard selects (d) before (c)."""
    six = ELEVEN[:6]
    w = World(tmp_path)
    for i in six:
        w.set_p(i, A6F, (0.05, 0.05))
        w.set_p(i, A9, (0.04, 0.04))
    for i in ELEVEN[6:]:
        w.set_p(i, A9, (0.3, 0.3))
    rd = _first(w.report())
    fl = rd["s1"]["floor"]
    assert fl["state"] == "AT FLOOR" and fl["n_below"] == 6 and fl["below"] == six
    assert rd["s1"]["hint"]["state"] == "present" and rd["gate"]["state"] == "OPEN" and rd["gate"]["by"] == ["(i)"]
    assert rd["result"]["row"] == "c" and "two seeds; stage 2 owed" in rd["result"]["source"]
    text = M.render(w.report())
    assert _line(text, "FLOOR AT FLOOR (stage 1, seeds 0-1)").startswith(
        f"FLOOR AT FLOOR (stage 1, seeds 0-1): {A6F} P̄ < 0.1 on 6 of the fixed 11 (AT FLOOR iff >= 6) {six}")
    assert "RESULT (stage 1, seeds 0-1 — two seeds; stage 2 owed" in text and "§ Outcomes (c) AT FLOOR" in text
    w.set_p(six[0], A6F, (0.1, 0.1))                                  # exactly 0.10: not below -> 5 of 11
    assert _first(w.report())["s1"]["floor"]["state"] == "not at floor"
    w2 = World(tmp_path / "w2")                                       # hint absent, at floor -> (c) before (b)
    for i in six:
        w2.set_p(i, A6F, (0.05, 0.05))
        w2.set_p(i, A9, (0.05, 0.05))
    rd = _first(w2.report())
    assert rd["gate"]["state"] == "CLOSED" and rd["result"]["row"] == "c"
    for i in six:                                                      # guard fails too -> (d) first
        w2.set_p(i, A9, (0.5, 0.5))
    rd = _first(w2.report())
    assert rd["s1"]["guard"]["state"] == "fails" and rd["result"]["row"] == "d"
    assert rd["result"]["losses"] == [i for i in DEV if i in six]


def test_hint_line_shows_the_ratio_without_both_p1_instances(tmp_path):
    """cryptanalysiskb128n5obj16 and rail01 at P = 1 for both arms on every seed: the HINT line carries the ratio over
    the other 9 and the count 2."""
    w = World(tmp_path)
    for i in ("cryptanalysiskb128n5obj16", "rail01"):
        for lab in (A9, A6F):
            w.set_p(i, lab, (1.0, 1.0))
    for i in ELEVEN:
        if i not in ("cryptanalysiskb128n5obj16", "rail01"):
            w.set_p(i, A9, (0.2, 0.2))
    rd = _first(w.report())
    wo = rd["s1"]["hint"]["without_ones"]
    assert wo["n_ones"] == 2 and wo["n"] == 9 and wo["ratio"] == pytest.approx(0.5)
    assert rd["s1"]["hint"]["ratio"] == pytest.approx((9 * 0.2 + 2) / (9 * 0.4 + 2))
    head = _line(M.render(w.report()), "HINT present (stage 1")
    assert "beside: without the 2 instance(s) where both arms have P = 1 on every seed ['cryptanalysiskb128n5obj16', " \
           "'rail01'], ratio 0.500 over 9" in head


# ============================================================================================ the final reading
def test_final_reading_on_four_seed_means_with_the_selection_check(tmp_path):
    """Stage 2 in the table, gate OPEN: VALID 136 of 136; the four-seed hint and guard equal D-022's own c1_hint /
    c1_guard on all four seeds and the definitions by hand (each seed weighted equally); the seeds 2-3-alone ratio is
    on the final hint line; all present and holding -> § Outcomes (a) on four seeds."""
    rng = np.random.default_rng(34)
    w = World(tmp_path, stage2=True)
    for i in DEV:
        w.set_p(i, A6F, rng.uniform(0.3, 1.0, 4))
        w.set_p(i, A9, [x * 0.7 for x in rng.uniform(0.3, 1.0, 4)])
    for lab in (A9, A6F):
        w.set_p("rail01", lab, (1.0,) * 4)                           # both P = 1: d = 0
    rd = _first(w.report())
    fin = rd["final"]
    assert rd["gate"]["state"] == "OPEN" and fin["state"] == "read" and fin["n_present"] == 136
    assert not fin["after_closed_gate"] and fin["partners"]["ok"]
    four, s23 = fin["four"], fin["s23"]
    long = pd.DataFrame([dict(instance=i, arm=M.TO_D022[lab], seed=s, pt=v) for (i, lab, s), v in w.p.items()])
    assert four["hint"]["ratio"] == pytest.approx(D22.c1_hint(long, ELEVEN)["ratio"])
    assert four["guard"]["mean_d"] == pytest.approx(D22.c1_guard(long, DEV)["mean_d"])

    def m(i, lab, seeds):
        return float(np.mean([w.p[(i, lab, s)] for s in seeds]))
    for seeds, ru in (((0, 1, 2, 3), four), ((2, 3), s23), ((0, 1), rd["s1"])):
        assert ru["hint"]["ratio"] == pytest.approx(np.mean([m(i, A9, seeds) for i in ELEVEN])
                                                    / np.mean([m(i, A6F, seeds) for i in ELEVEN]))
        assert ru["guard"]["mean_d"] == pytest.approx(np.mean([effect_d(m(i, A6F, seeds), m(i, A9, seeds))
                                                               for i in DEV]))
    assert four["table"]["rail01"]["d"] == 0.0
    assert four["hint"]["state"] == "present" and four["guard"]["state"] == "holds"
    assert rd["result"]["source"] == "final reading (seeds 0-3)" and rd["result"]["row"] == "a"
    assert rd["seeds"] == [0, 1, 2, 3] and rd["cross"]["seeds"] == [0, 1, 2, 3]
    text = M.render(w.report())
    line = _line(text, "HINT present (final, seeds 0-3)")
    assert "selection check (stage 2 runs only through a gate on seeds 0-1, so the four-seed ratio is optimistic " \
           f"given that it is read at all): seeds 2-3 alone ratio {M.C.f(s23['hint']['ratio'])} (present) beside the " \
           f"four-seed {M.C.f(four['hint']['ratio'])}" in line
    assert "absent on seeds 2-3 alone" not in line
    assert "FINAL READING (seeds 0-3): VALID (136 of 136); partner values the same in both stages" in text
    assert f"VALIDITY stage 2 ({M.SET_2}, seeds 2-3): VALID (68 of 68)" in text
    assert _line(text, "FLOOR not at floor (final, seeds 0-3)")
    assert "RESULT (final reading (seeds 0-3)): D-034 § Outcomes (a) HINT present, GUARD holds" in text


def test_selection_check_present_on_four_absent_on_seeds_2_3(tmp_path):
    """The four-seed ratio <= 0.95 while seeds 2-3 alone > 0.95: the line says so; the outcome stays the four-seed
    reading's (a)."""
    w = World(tmp_path, stage2=True)
    for i in ELEVEN:
        w.set_p(i, A9, (0.2, 0.2, 0.39, 0.39))                       # 0-1: 0.5; 2-3: 0.975; 0-3: 0.7375
    rd = _first(w.report())
    assert rd["final"]["four"]["hint"]["state"] == "present" and rd["final"]["s23"]["hint"]["state"] == "absent"
    assert rd["result"]["row"] == "a"
    line = _line(M.render(w.report()), "HINT present (final, seeds 0-3)")
    assert line.endswith("— present on four seeds, absent on seeds 2-3 alone")


def test_stage2_after_a_closed_gate_is_beside_and_cannot_change_the_outcome(tmp_path):
    """Stage 1's HINT absent (W_cu empty): the gate is CLOSED; stage 2 runs anyway (Berk's ask) with a present four-seed
    hint: stage 1 stays the result ((b), seeds 0-1), the four-seed numbers are labelled "after a closed gate" and
    printed beside; the reported blocks stay on seeds 0-1."""
    w = World(tmp_path, stage2=True)
    for i in ELEVEN:
        w.set_p(i, A9, (0.4, 0.4, 0.1, 0.1))                        # seeds 0-1: ratio 1.0; seeds 0-3: 0.625
    rd = _first(w.report())
    assert rd["gate"]["state"] == "CLOSED" and rd["final"]["state"] == "read" and rd["final"]["after_closed_gate"]
    assert rd["final"]["four"]["hint"]["state"] == "present"
    assert rd["result"]["row"] == "b" and rd["result"]["seeds"] == [0, 1] and rd["seeds"] == [0, 1]
    assert rd["result"]["source"].startswith("stage 1, seeds 0-1; the gate closed; stage 2's four-seed numbers after a "
                                             "closed gate are beside")
    assert rd["weak"]["after_closed_gate"]
    text = M.render(w.report())
    assert "FINAL READING (seeds 0-3): VALID (136 of 136); partner values the same in both stages; AFTER A CLOSED " \
           "GATE: printed beside, it cannot change the outcome" in text
    assert _line(text, "HINT present (final, seeds 0-3, after a closed gate)")
    assert "RESULT (stage 1, seeds 0-1; the gate closed; stage 2's four-seed numbers after a closed gate are beside, " \
           "they cannot change the outcome): D-034 § Outcomes (b)" in text
    assert "per instance, final, seeds 0-3, after a closed gate — beside, cannot change the outcome" in text


def test_final_reading_incomplete_until_68_of_68_then_invalid_is_owed(tmp_path):
    """Gate OPEN, stage 2 at 67 of 68: FINAL READING INCOMPLETE (135 of 136), no four-seed numbers, the result stage 1
    "two seeds; stage 2 owed", reported blocks on seeds 0-1; stage 2 INVALID (a 26.08 cuOpt summary): not read, owed."""
    w = World(tmp_path, stage2=True)
    for i in ELEVEN:
        w.set_p(i, A9, (0.3,) * 4)
    w.drop.add(("glass4", A6F, 3))
    rd = _first(w.report())
    assert rd["gate"]["state"] == "OPEN" and rd["final"]["state"] == "INCOMPLETE" and rd["final"]["n_present"] == 135
    assert rd["final"]["four"] is None and rd["seeds"] == [0, 1] and rd["cross"]["seeds"] == [0, 1]
    assert rd["result"]["row"] is None and "stage 2 not complete, 67 of 68" in rd["result"]["source"]
    text = M.render(w.report())
    assert "FINAL READING: INCOMPLETE (135 of 136) — stage 2 owed; every reported block stays on seeds 0-1" in text
    assert "HINT present (final" not in text
    w.drop = set()
    w.cs[("glass4", A6F, 3)] = dict(versions=dict(cuopt="26.08.00"))
    rd = _first(w.report())
    assert rd["final"]["state"] == "INVALID" and rd["final"]["validity"]["invalid"] == [(M.SET_2, ["version"])]
    assert rd["s1"] is not None and rd["gate"]["state"] == "OPEN" and "stage 2 INVALID" in rd["result"]["source"]
    text = M.render(w.report())
    assert "FINAL READING: not read — INVALID" in text
    assert "  not evaluated: the final reading is not read (INVALID)" in text


def test_guard_failing_lists_the_losses(tmp_path):
    """A present hint with a failing guard over the 17 on four seeds: § Outcomes (d), the per-instance losses listed."""
    w = World(tmp_path, stage2=True)
    for i in ELEVEN:
        w.set_p(i, A9, (0.35,) * 4)                                   # hint 0.875 present; d +0.125 on 11
    for i in OTHERS:
        w.set_p(i, A9, (0.99,) * 4)                                   # d = (0.4 - 0.99) / 0.99 on 6: mean d -0.129
    rd = _first(w.report())
    four = rd["final"]["four"]
    assert four["hint"]["state"] == "present" and four["guard"]["state"] == "fails"
    assert rd["result"]["row"] == "d" and rd["result"]["losses"] == OTHERS
    assert "per-instance losses (d < 0 vs A6F)" in _line(M.render(w.report()), "RESULT")


# ============================================================================================ the stage-1 JSON
def test_stage1_json_round_trip_and_differences(tmp_path, capsys):
    """The --json of a stage-1 reading is loadable as logs/d034-stage1.json; the final reading compares its seeds 0-1
    half with it: equal when nothing moved; a move on ca__Scenario400_reserves_1 is its reference's re-scoring; a move
    elsewhere goes to the journal; the hint / guard moves are printed with both numbers."""
    w = World(tmp_path)
    for i in ELEVEN:
        w.set_p(i, A9, (0.3,) * 4)
    runs = tmp_path / "runs.parquet"
    w.build().to_parquet(runs)
    (tmp_path / "logs").mkdir()
    saved = tmp_path / M.STAGE1_JSON
    assert M.main(["--runs", str(runs), "--root", str(tmp_path), "--json", str(saved)]) == 0
    capsys.readouterr()
    js = json.loads(saved.read_text())
    assert js["record"] == "D-034" and js["readings"][0]["s1"]["table"]["sing44"]["p_a9"] == pytest.approx(0.3)
    w.stage2 = True
    w.build().to_parquet(runs)
    assert M.main(["--runs", str(runs), "--root", str(tmp_path)]) == 0         # the default path under --root
    out = capsys.readouterr().out
    assert f"stage-1 JSON (seeds 0-1 half of the final reading): equal to the stage-1 reading saved in {saved}" in out
    w.set_p(M.CA, A6F, (0.41, 0.41), seeds=(0, 1))
    w.build().to_parquet(runs)
    rd = _first(M.report(pd.read_parquet(runs), tmp_path, stage1_json=saved))
    vs = rd["vs_stage1"]
    assert not vs["ok"] and {d["what"] for d in vs["diffs"]} == {f"P̄ {A6F}", "hint", "guard",
                                                               f"run {M.CA} {A6F} s0", f"run {M.CA} {A6F} s1"}
    assert all(d["ca"] for d in vs["diffs"])
    assert f"{M.CA} P̄ {A6F} 0.4 (saved) vs 0.41 (now) [ca's provisional reference re-scored]" in vs["text"]
    w.set_p("sing44", A9, (0.31, 0.31), seeds=(0, 1))
    rd = _first(M.report(w.build(), tmp_path, stage1_json=saved))
    vs = rd["vs_stage1"]
    assert "sing44 P̄ A9@c1rc2610 0.3 (saved) vs 0.31 (now) [→ journal before the result is quoted]" in vs["text"]
    assert [d["ca"] for d in vs["diffs"] if d["instance"] is None] == [False, False]
    rd = _first(M.report(w.build(), tmp_path))
    assert "no stage-1 JSON" in rd["vs_stage1"]["text"]
    other = tmp_path / "other.json"
    other.write_text(json.dumps(dict(record="D-031", readings=[])))
    assert "not a D-034 reading" in _first(M.report(w.build(), tmp_path, stage1_json=other))["vs_stage1"]["text"]


# ============================================================================================ 26.10's weak set
def test_weak_set_is_selected_on_seeds_0_1_and_evaluated_on_seeds_2_3_only(tmp_path):
    """W_cu(26.10) = A6F@c1rc2610 P̄ >= 0.5 on seeds 0-1 among the 17: glass4 enters, sing44 (0.495) and the other 9 of
    the 11 leave; evaluated on seeds 2-3 only once the final reading is read — changing A9 at seeds 0-1 leaves the
    evaluation unchanged, changing A6F at seeds 2-3 leaves the selection unchanged; with stage 1 only the set is
    printed, not evaluated."""
    w = World(tmp_path, stage2=True)
    weak_in = ["comp21-2idx", "rail01", "glass4"]
    for i in ELEVEN:
        w.set_p(i, A9, (0.3,) * 4)                                    # hint present: the gate is OPEN on (i)
    for i in weak_in:
        w.set_p(i, A6F, (0.6, 0.8, 0.5, 0.7))
        w.set_p(i, A9, (0.2, 0.2, 0.3, 0.5))
    w.set_p("sing44", A6F, (0.5, 0.49, 0.9, 0.9))                    # seeds 0-1 mean 0.495: not weak
    wk = _first(w.report())["weak"]
    assert wk["state"] == "selected" and wk["weak"] == sorted(weak_in)
    assert wk["entered"] == ["glass4"] and wk["left"] == sorted(i for i in ELEVEN if i not in weak_in)
    ev = wk["evaluation"]
    assert ev["state"] == "read" and ev["seeds"] == [2, 3]
    assert ev["mean_P_a9"] == pytest.approx(0.4) and ev["mean_P_a6f"] == pytest.approx(0.6)
    assert ev["ratio"] == pytest.approx(0.4 / 0.6)
    b = ev["block"]
    assert b["n"] == 3 and b["better"] == 3 and b["mean_P_before"] == pytest.approx(0.6)
    assert b["mean_d"] == pytest.approx(effect_d(0.6, 0.4))
    for i in weak_in:                                                 # A9 at seeds 0-1: the evaluation does not move
        w.set_p(i, A9, (0.99, 0.01), seeds=(0, 1))
    ev2 = _first(w.report())["weak"]["evaluation"]
    assert ev2["ratio"] == pytest.approx(ev["ratio"]) and ev2["block"]["mean_d"] == pytest.approx(b["mean_d"])
    for i in DEV:                                                     # A6F at seeds 2-3: the selection does not move
        w.set_p(i, A6F, (0.0, 0.95), seeds=(2, 3))
    wk3 = _first(w.report())["weak"]
    assert wk3["weak"] == wk["weak"] and wk3["a6f_means"] == wk["a6f_means"]
    assert wk3["evaluation"]["mean_P_a6f"] == pytest.approx(np.mean([0.0, 0.95]))
    text = M.render(w.report())
    assert f"26.10's weak set W_cu(26.10) (reported; selected on seeds 0-1: {A6F} P̄ >= 0.5) — selected: " \
           f"{sorted(weak_in)}" in text
    assert "evaluation on seeds 2-3 only (selection on 0-1, D-013): ratio of means A9 / A6F over the 3" in text
    w1 = World(tmp_path / "s1")
    for i in weak_in:
        w1.set_p(i, A6F, (0.6, 0.8))
    wk1 = _first(w1.report())["weak"]
    assert wk1["weak"] == sorted(weak_in) and wk1["evaluation"] is None
    assert "not evaluated: the final reading is not read (INCOMPLETE): with stage 1 only, the set is printed and not " \
           "evaluated" in M.render(w1.report())


def test_weak_set_without_a_ratio_under_3_or_all_at_p1(tmp_path):
    """A W_cu(26.10) of fewer than 3 instances, or whose members all have both arms at P̄ = 1, is printed without a
    ratio (selection on seeds 0-1 and evaluation on seeds 2-3)."""
    w = World(tmp_path, stage2=True)
    for i in ELEVEN:
        w.set_p(i, A9, (0.3,) * 4)
    for i in ("glass4", "sing44"):
        w.set_p(i, A6F, (0.8,) * 4)
    wk = _first(w.report())["weak"]
    assert wk["weak"] == ["glass4", "sing44"] and wk["ratio_01"] is None and "< 3" in wk["no_ratio_01"]
    assert wk["evaluation"]["ratio"] is None and "< 3" in wk["evaluation"]["no_ratio"]
    assert "no ratio (2 instance(s) (< 3))" in M.render(w.report())
    w2 = World(tmp_path / "w2", stage2=True)
    for i in ELEVEN:
        w2.set_p(i, A9, (0.3,) * 4)
    for i in ("glass4", "neos-3656078-kumeu", "fhnw-binpack4-48"):
        for lab in (A9, A6F):
            w2.set_p(i, lab, (1.0,) * 4)
    wk = _first(w2.report())["weak"]
    assert len(wk["weak"]) == 3 and wk["ratio_01"] is None
    assert wk["no_ratio_01"] == "every member has both arms at P̄ = 1"
    assert wk["evaluation"]["ratio"] is None and not wk["ii"]


def test_weak_set_with_a_missing_seed_is_incomplete(tmp_path):
    w = World(tmp_path, stage2=True)
    w.drop.add(("glass4", A6F, 0))
    wk = _first(w.report())["weak"]
    assert wk["state"] == "INCOMPLETE" and wk["unclassified"] == ["glass4"]
    assert wk["evaluation"] is None and not wk["ii"]


# ============================================================================================ 26.08 beside
def test_cross_version_table_reads_26_08_at_the_readings_seeds_and_marks_crashes(tmp_path):
    """Per instance P̄ A6F@c1r -> P̄ A6F@c1rc2610 and P̄ A9@c1r -> P̄ A9@c1rc2610 at the reading's seeds (stage 1:
    0-1 of set c1r-ysync-ld0; final: 0-3 with c1r-ysync-ld0-s23's 2-3), the means over the fixed 11 and the 17; a cell
    with a crashed run is marked."""
    w = World(tmp_path)
    w.set_old("sing44", OLD_A6F, (0.6, 0.8, 0.1, 0.1))
    w.set_old("sing44", OLD_A9, (0.2, 0.4, 0.9, 0.9))
    w.old_row[("comp21-2idx", OLD_A6F, 0)] = dict(status="failed", crashed=True)
    w.set_p("sing44", A6F, (0.3, 0.5))
    cx = _first(w.report())["cross"]
    assert cx["seeds"] == [0, 1]
    r = cx["rows"]["sing44"]
    assert r["a6f"]["old"] == pytest.approx(0.7) and r["a6f"]["new"] == pytest.approx(0.4)
    assert r["a6f"]["diff"] == pytest.approx(-0.3) and r["a9"]["old"] == pytest.approx(0.3)
    assert cx["rows"]["comp21-2idx"]["a6f"]["old_crashed"] and not cx["rows"]["comp21-2idx"]["a9"]["old_crashed"]
    m11, m17 = cx["means"]["fixed 11"]["a6f"], cx["means"]["17"]["a6f"]
    assert m11["n"] == 11 and m11["old"] == pytest.approx((10 * 0.4 + 0.7) / 11)
    assert m11["new"] == pytest.approx(0.4) and m17["n"] == 17 and m17["diff"] == pytest.approx(-0.3 / 17)
    text = M.render(w.report())
    assert "  *comp21-2idx                0.400×" in text
    w.stage2 = True
    for i in ELEVEN:
        w.set_p(i, A9, (0.3,) * 4)                                    # the gate opens: the final reading leads
    w.set_p("sing44", A6F, (0.3, 0.5, 0.2, 0.2))
    w.set_p("sing44", A9, (0.4, 0.4, 0.4, 0.4))
    cx = _first(w.report())["cross"]
    assert cx["seeds"] == [0, 1, 2, 3]
    r = cx["rows"]["sing44"]
    assert r["a6f"]["old"] == pytest.approx(0.4) and r["a6f"]["new"] == pytest.approx(0.3)
    assert r["a9"]["old"] == pytest.approx(0.6) and r["a9"]["new"] == pytest.approx(0.4)
    text = M.render(w.report())
    assert "26.08 -> 26.10, CROSS-DAY, descriptive (seeds 0-3;" in text
    assert "mean over the fixed 11 (instances with both versions read; cross-day): A6F" in text


def test_d031s_26_08_numbers_are_re_scored_beside_the_published_values(tmp_path):
    """The 26.08 four-seed and seeds 2-3-alone HINT / GUARD of A9@c1r / A6F@c1r on this run table equal D-022's own
    functions on those rows, printed next to D-031's published 0.798 / +0.045 and 0.787 / +0.034."""
    w = World(tmp_path)
    for i in ELEVEN:
        w.set_old(i, OLD_A9, (0.32, 0.28, 0.31, 0.29))
    d = _first(w.report())["d031"]
    assert d["four"]["hint"]["ratio"] == pytest.approx(0.3 / 0.4) and d["s23"]["hint"]["ratio"] == pytest.approx(0.75)
    long = pd.DataFrame([dict(instance=i, arm=D22.TREAT if lab == OLD_A9 else D22.A6F, seed=s, pt=v)
                         for (i, lab, s), v in w.old.items()])
    assert d["four"]["guard"]["mean_d"] == pytest.approx(D22.c1_guard(long, DEV)["mean_d"])
    assert d["four"]["published"] == (0.798, 0.045) and d["s23"]["published"] == (0.787, 0.034)
    line = _line(M.render(w.report()), "26.08 re-scored on this run table")
    assert "four seeds HINT present 0.750 / GUARD holds" in line and "(D-031 published 0.798 / +0.045)" in line
    assert "(D-031 published 0.787 / +0.034)" in line


# ============================================================================================ beats_ref
def test_beats_ref_per_instance_from_the_incumbents_or_not_available(tmp_path):
    """The per-instance count of incumbents that beat the reference: from incumbents_checked.parquet (per incumbent),
    else the run table's per-run flag (labelled as runs), else "not available"."""
    w = World(tmp_path)
    runs = w.build()
    rid9 = w.exp[(("item_placement_9903", A9, 0), M.SET_1)]
    rid6 = w.exp[(("item_placement_9903", A6F, 1), M.SET_1)]
    inc = pd.DataFrame(dict(run_id=[rid9] * 3 + [rid6] * 2 + ["other"], beats_ref=[True, True, False, True, True,
                                                                                 True]))
    rep = M.report(runs, tmp_path, incumbents=inc)
    br = _first(rep)["s1"]["beats_ref"]
    assert br["item_placement_9903"] == {A6F: 2, A9: 2} and br["sing44"] == {A6F: 0, A9: 0}
    text = M.render(rep)
    assert "beats_ref = incumbents that beat the reference (incumbents_checked.parquet beats_ref), A6F / A9" in text
    assert _line(text, "  *item_placement_9903").endswith("2 / 2")
    rep = M.report(runs, tmp_path)
    assert _first(rep)["s1"]["beats_ref"] is None
    assert "beats_ref = not available" in M.render(rep)
    runs2 = runs.assign(beats_ref=runs["run_id"].eq(rid9))
    rep = M.report(runs2, tmp_path)
    assert _first(rep)["s1"]["beats_ref"]["item_placement_9903"] == {A6F: 0, A9: 1}
    assert "runs whose best incumbent beats the reference" in M.render(rep)


# ============================================================================================ chromaticindex
def test_chromaticindex_first_incumbent_per_seed_and_s_first_infinite(tmp_path):
    """cuOpt's first incumbent on chromaticindex1024-7 per seed in A6F and A9 (`cuopt_t_first`), S_first = t(A9) /
    t(A6F); a run that exists without a cuOpt incumbent — censored at the budget, or no cuOpt time at all (a crash, a
    stopped cuOpt) — is t = ∞ and S_first = ∞, never NaN; NaN only without a run; 26.08's beside."""
    w = World(tmp_path)
    c = M.CHROMATIC
    w.t_first.update({(c, A6F, 0): (4.0, True), (c, A9, 0): (12.0, True), (c, A6F, 1): (5.0, True),
                      (c, A9, 1): (120.0, False), (c, OLD_A6F, 0): (7.94, True), (c, OLD_A9, 0): (65.24, True),
                      (c, OLD_A6F, 1): (math.nan, False), (c, OLD_A9, 1): (60.0, True)})
    ch = {x["seed"]: x for x in _first(w.report())["chromatic"]}
    assert ch[0]["t_a6f"] == 4.0 and ch[0]["t_a9"] == 12.0 and ch[0]["s_first"] == pytest.approx(3.0)
    assert ch[1]["t_a9"] == math.inf and ch[1]["s_first"] == math.inf
    assert ch[0]["old_t_a9"] == pytest.approx(65.24) and ch[0]["old_s_first"] == pytest.approx(65.24 / 7.94)
    assert ch[1]["old_t_a6f"] == math.inf and ch[1]["old_s_first"] == math.inf        # A6F without an incumbent
    text = M.render(w.report())
    assert "  s0: 4.00 / 12.00 -> S_first 3.00; 26.08 7.94 / 65.24 -> 8.22" in text
    assert "  s1: 5.00 / none (∞) -> S_first inf; 26.08 none (∞) / 60.00 -> inf" in text
    assert math.isnan(M._t_first(None, tmp_path)) and math.isnan(M._s_first(math.nan, 3.0))
    assert M._t_first(dict(cuopt_t_first=math.nan, cuopt_t_first_event=math.nan, run_dir=""), tmp_path) == math.inf


# ============================================================================================ late / overrun
def test_late_and_overrun_cuopt_incumbents_per_arm(tmp_path):
    """Runs with a cuOpt incumbent recorded only at the end (`late: true` in cuopt.events.jsonl) and cuOpt's overrun
    (`overrun_s` in cuopt.summary.json), per arm; "not recorded" where no trace holds them."""
    w = World(tmp_path)
    w.events[("sing44", A6F, 1)] = [dict(t=3.0, kind="incumbent", obj=5.0, source="self"),
                                    dict(t=120.3, kind="incumbent", obj=4.0, source="self", late=True)]
    w.events[("glass4", A6F, 0)] = [dict(t=3.0, kind="incumbent", obj=5.0, source="self")]
    w.cs[("glass4", A6F, 0)] = dict(versions=dict(cuopt="26.10.00"), overrun_s=3.25)
    lo = _first(w.report())["late"]
    assert lo[A6F]["events"] == 2 and lo[A6F]["late"] == ["sing44 s1"]
    assert lo[A6F]["overrun_n"] == 34 and lo[A6F]["overrun_max"] == pytest.approx(3.25)
    assert lo[A9]["events"] == 0 and lo[A9]["late"] == []
    text = M.render(w.report())
    line = _line(text, "late and overrun cuOpt incumbents")
    assert f"{A6F}: incumbent recorded only at the end (late) 1 of 2 runs ['sing44 s1']; cuOpt's time-limit overrun " \
           "recorded on 34 of 34 runs, median 0.50 s, max 3.25 s" in line
    assert f"{A9}: incumbent recorded only at the end (late) not recorded" in line
    for k, _ in w.exp:
        w.cs[k] = dict(versions=dict(cuopt="26.10.00"))
    assert "cuOpt's time-limit overrun not recorded" in _line(M.render(w.report()), "late and overrun")


# ============================================================================================ output and CLI
def test_main_render_json_and_the_cli_entry(tmp_path, capsys):
    w = World(tmp_path, stage2=True)
    for i in ELEVEN:
        w.set_p(i, A9, (0.3,) * 4)
    runs = tmp_path / "runs.parquet"
    w.build().to_parquet(runs)
    out = tmp_path / "d034.json"
    assert M.main(["--runs", str(runs), "--root", str(tmp_path), "--json", str(out),
                   "--incumbents", str(tmp_path / "none.parquet")]) == 0
    text = capsys.readouterr().out
    for s in (f"VALIDITY stage 1 ({M.SET_1}, seeds 0-1): VALID (68 of 68)", "HINT present (stage 1, seeds 0-1)",
              "GUARD holds (stage 1, seeds 0-1)", "FLOOR not at floor (stage 1, seeds 0-1)", "STAGE-2 GATE: OPEN",
              "FINAL READING (seeds 0-3): VALID (136 of 136)",
              "HINT present (final, seeds 0-3)", "GUARD holds (final, seeds 0-3)", "RESULT (final reading (seeds 0-3))",
              "reported, not criteria (D-013 terms, final, seeds 0-3) — vs cuOpt alone",
              "vs SCIP alone (A0, dev / classprobe) on SCIP's weak set among the 17",
              "cuOpt 26.10 recorded (version leg) on 136 of 136 runs present; unchanged partners on 136 of 136",
              "partner values in both stages: the same", "Berk's decision"):
        assert s in text, s
    assert "partial:" not in text
    js = json.loads(out.read_text())
    rd = js["readings"][0]
    assert rd["gate"]["state"] == "OPEN" and len(rd["stage1"]["runs"]) == len(rd["stage2"]["runs"]) == 68
    assert rd["final"]["four"]["hint"]["state"] == "present" and rd["result"]["row"] == "a"
    assert "expected" not in js["job_files"][M.SET_1]
    assert M.main(["--runs", str(tmp_path / "none.parquet")]) == 2
    assert M.main(["--runs", str(runs), "--root", str(tmp_path), "--stage1-json", str(tmp_path / "none.json")]) == 2
    capsys.readouterr()
    assert cli.COMMANDS["d034-report"][0] == "path:tools/d034_report.py"
    assert cli.resolve_main("d034-report").__module__ == "itrea_cli_d034_report"
    assert cli.main(["d034-report", "--runs", str(runs), "--root", str(tmp_path), "--failed", "keep"]) == 0
    assert "STAGE-2 GATE: OPEN" in capsys.readouterr().out



# ---- second review (2026-10-30): env.git, a version missing without a named cause, the exact interpreter, a doubled
# flag, the gate on an INVALID stage 1, --due on the leading reading only, S_first with t(A6F) = 0
def test_git_leg_dirty_and_revision(tmp_path, monkeypatch):
    rj = dict(env=dict(git=dict(revision="0" * 40, dirty=False, dirty_paths=[])))
    assert M.git_problems(rj, None) == []
    assert M.git_problems(dict(env=dict(git=dict(revision="x", dirty=True, dirty_paths=["src/a.py"]))), None)
    assert M.git_problems(dict(env=dict()), None)                                       # no record: charged
    head = __import__("subprocess").run(["git", "-C", str(M.ROOT), "rev-parse", "HEAD"], capture_output=True,
                                        text=True).stdout.strip()
    ok = dict(env=dict(git=dict(revision=head, dirty=False, dirty_paths=[])))
    assert M.git_problems(ok, head) == []
    assert "is not" in M.git_problems(dict(env=dict(git=dict(revision="0" * 40, dirty=False))), head)[0]


def test_git_leg_makes_a_set_invalid(tmp_path):
    w = World(tmp_path)
    k = ("sing44", A9, 0)
    w.rj[k] = dict(env=dict(env(), git=dict(revision="1" * 40, dirty=True, dirty_paths=["src/itrea/x.py"])))
    rd = _first(w.report())
    v = rd["stage1"]["validity"]
    assert v["verdict"] == "INVALID" and v["failing"] == ["git"]
    assert rd["gate"]["state"] == "NOT READ" and rd["result"]["row"] == "e"


def test_version_missing_without_a_named_cause_fails():
    proc = dict(role="cuopt", cmd=["taskset", "-c", "1", PY2610, "-m", M.CUOPT_MODULE, "--expect-cuopt", "26.10"])
    rj = dict(processes=[proc], env=env())
    v = M.version_state(dict(status="completed"), rj, {}, False)
    assert v["from_cmd"] and any("neither stopped" in x for x in v["problems"])
    v = M.version_state(dict(status="failed"), rj, {}, False)                            # a crash: counted, not charged
    assert v["from_cmd"] and not v["problems"]
    stopped = dict(proc, stopped_by_runner=True)
    v = M.version_state(dict(status="completed"), dict(rj, processes=[stopped]), {}, False)
    assert v["from_cmd"] and not v["problems"]


def test_interpreter_exact_and_doubled_flag():
    assert M._interpreter_ok(PY2610) and not M._interpreter_ok("/tmp/x/venvs/itrea-cuopt2610/bin/python")
    assert not M._interpreter_ok(PY2610 + "3")
    assert M._expect_flag(["a", "--expect-cuopt", "26.10"]) == "26.10"
    assert M._expect_flag(["--expect-cuopt", "26.08", "--expect-cuopt", "26.10"]) is None


def test_s_first_with_a_zero_reference():
    assert M._s_first(5.0, 0.0) == math.inf and M._s_first(0.0, 0.0) == 1.0 and M._s_first(6.0, 3.0) == 2.0
    assert math.isnan(M._s_first(math.nan, 3.0))
