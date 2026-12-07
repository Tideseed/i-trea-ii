"""D-048 N phase B: the neighbourhood sub-MIP worker (`itrea.ea.submip`) and its engine hook (`repair.submip`).

Configuration (late defaults: every recorded hash stands; A5 only), the planner (round robin, skips, share
adaptation, no repeats of a deterministic neighbourhood), the solver in-process on toy models (a better point or a
proof of none, the persistent model restored after every request, maximisation, the deadline), the worker process
(ready, a result, a digest mismatch, stop), and the engine on toy models with `repair.submip: on` (replies counted,
points checked, the workers stopped, off = inert). CPU only; toy models only.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import pytest

from itrea.benchmarks import toy
from itrea.config import EAConfig
from itrea.ea import lp_decode as L
from itrea.ea import submip as S
from itrea.ea.engine import Engine, plan_memory
from itrea.ea.population import ORIGIN_LP_DECODE, gene_dtype_for
from itrea.problem import load
from itrea.trace import Trace, read_events

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"population.size": 48, "population.offspring_per_gen": 48, "gpu_mem_gb": 1.0, "backend": "numpy"}
ON = {"repair.submip": "on", "repair.submip_time_limit": 2.0}


def cfg_for(**over) -> EAConfig:
    return EAConfig().with_overrides(dict(SMALL, **over))


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    d = tmp_path_factory.mktemp("smip")
    out = {}
    for name, p in (("knap", toy.knapsack(200, seed=1)), ("mixed", toy.mixed()), ("cover", toy.set_cover(60, 40))):
        path = toy.write_mps(p, d / f"{name}.mps")
        q = load(path)
        if hasattr(p, "toy_optimum"):
            q.toy_optimum = p.toy_optimum  # type: ignore[attr-defined]
        out[name] = (path, q)
    return out


def _gone(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


# ============================================================================================ configuration / hashes
def test_recorded_hashes_stand():
    assert EAConfig.from_yaml(ROOT / "configs/frozen-v2.yaml").hash() == "835c7c5a249c"
    assert EAConfig.from_yaml(ROOT / "configs/frozen-v2-f1-b3-r5-cold.yaml").hash() == "f36223973ff4"
    assert EAConfig.from_yaml(ROOT / "configs/itrea2-default.yaml").hash() == "9ac4a93bf93b"
    assert EAConfig().hash() == "9ac4a93bf93b"
    base = EAConfig()
    same = base.with_overrides({"repair.submip": "off", "repair.submip_time_limit": 20.0,
                                "repair.submip_free_share": 0.1, "repair.submip_workers": 1})
    assert same.hash() == base.hash()
    hs = {base.with_overrides(o).hash() for o in ({"repair.submip": "on"}, {"repair.submip_time_limit": 10.0},
                                                   {"repair.submip_free_share": 0.2}, {"repair.submip_workers": 2})}
    assert len(hs) == 4 and base.hash() not in hs


def test_yaml_bool_on_off_is_normalised():
    """YAML 1.1 reads a bare `on` / `off` as a bool: it is the same configuration (and hash) as the string."""
    a, b = EAConfig().with_overrides({"repair.submip": True}), EAConfig().with_overrides({"repair.submip": "on"})
    assert a.repair.submip == "on" and a.hash() == b.hash()
    assert EAConfig().with_overrides({"repair.submip": False}).hash() == EAConfig().hash()


def test_default_yaml_lists_the_fields_at_their_defaults():
    import yaml
    rp = yaml.safe_load((ROOT / "configs/itrea2-default.yaml").read_text())["repair"]
    assert (rp["submip"], rp["submip_time_limit"], rp["submip_free_share"], rp["submip_workers"]) == ("off", 20.0, 0.1, 1)


@pytest.mark.parametrize("over, what", [
    ({"repair.submip": "yes"}, "repair.submip in"),
    ({"repair.submip": 1}, "repair.submip in"),
    ({"repair.submip_time_limit": 0.0}, "submip_time_limit"),
    ({"repair.submip_free_share": 0.0}, "submip_free_share"),
    ({"repair.submip_free_share": 1.5}, "submip_free_share"),
    ({"repair.submip_workers": 0}, "submip_workers"),
    ({"repair.submip_workers": 1.0}, "submip_workers"),
    ({"repair.submip": "on", "exchange.from_cuopt": True}, "A5 only"),
])
def test_validation(over, what):
    with pytest.raises(ValueError, match=what):
        EAConfig().with_overrides(over)


def test_plan_memory_counts_one_row_per_worker(files):
    _, p = files["knap"]
    g = gene_dtype_for(p.lb, p.ub, p.isint)
    a = plan_memory(p, cfg_for(**{"population.size_rule": "fixed"}), g)
    b = plan_memory(p, cfg_for(**{"population.size_rule": "fixed", **ON, "repair.submip_workers": 2}), g)
    assert b.terms["peak_survival"] > a.terms["peak_survival"] and b.P == a.P


# ===================================================================================================== planner
def test_planner_round_robin_skips_and_n4_alternation():
    pl = S.Planner(20.0, 0.1, has_binaries=True)
    pl.recenter(5.0)
    partner = lambda: (np.zeros(3), "b")                     # noqa: E731
    kinds = []
    for _ in range(8):
        spec, aux = pl.next(True, partner)
        kinds.append(S.nbh_label(spec) + (str(spec["k"]) if spec["kind"] == "N4" else ""))
        pl.update(spec, dict(status="Time limit reached", has_point=False, seconds=20.0))
    # N1 once (deterministic, answered), N4 k = 10 then 20, then neither again for this incumbent
    assert kinds == ["N1", "N2b", "N3", "N410", "N2b", "N3", "N420", "N2b"]
    pl2 = S.Planner(20.0, 0.1, has_binaries=False)            # no LP, no partner, no binaries: N3 only, never spins
    assert [pl2.next(False, lambda: None)[0]["kind"] for _ in range(5)] == ["N3"] * 5
    assert pl.recenter(4.0) and ("N1",) not in pl.tried        # a new incumbent: N1 / N4 again


def test_planner_share_adaptation_and_exhaustion():
    pl = S.Planner(20.0, 0.1, has_binaries=False)
    pl.recenter(1.0)
    spec = dict(kind="N3", share=0.1, seed=1)
    pl.update(spec, dict(status="Infeasible", has_point=False, seconds=1.0))          # fast proof: x 1.5
    assert pl.share == pytest.approx(0.15)
    pl.update(spec, dict(status="Infeasible", has_point=False, seconds=6.0))          # slow proof: unchanged
    assert pl.share == pytest.approx(0.15)
    pl.update(spec, dict(status="Time limit reached", has_point=False, seconds=20.0))  # time-out: / 1.5
    assert pl.share == pytest.approx(0.1)
    pl.update(spec, dict(status="Time limit reached", has_point=True, seconds=20.0))   # with a point: unchanged
    assert pl.share == pytest.approx(0.1)
    for _ in range(30):
        pl.update(spec, dict(status="Time limit reached", has_point=False, seconds=20.0))
    assert pl.share == S.SHARE_MIN
    pl.share = 1.0                                             # a time-out at share 1: the search goes on, smaller
    pl.update(dict(kind="N3", share=1.0, seed=8), dict(status="Time limit reached", has_point=False, seconds=20.0,
                                                       n_free=10, n_ints=10))
    assert pl.next(True, lambda: None) is not None and pl.share == pytest.approx(1 / 1.5)
    pl.share = 1.0                                             # a proof with some integer still fixed: goes on
    pl.update(dict(kind="N3", share=1.0, seed=9), dict(status="Infeasible", has_point=False, seconds=1.0,
                                                       n_free=9, n_ints=10))
    assert pl.next(True, lambda: None) is not None
    pl.update(dict(kind="N3", share=1.0, seed=10), dict(status="Infeasible", has_point=False, seconds=1.0,
                                                        n_free=10, n_ints=10))
    assert pl.next(True, lambda: None) is None                 # the whole model was searched under this incumbent
    pl.recenter(0.5)
    assert pl.next(False, lambda: None) is not None


# ====================================================================================================== solver
def test_solver_better_point_then_proof_and_model_restored(files):
    """Maximisation (knapsack): from x = 0 a wide N3 finds a better point; at the optimum every neighbourhood proves
    none; after every request the model has its m rows and its own bounds again."""
    path, p = files["knap"]
    sv = S.SubMIPSolver(str(path), L.model_digest(p.names, p.isint), 5.0)
    assert sv.digest_ok and sv.sense == -1
    lb0, ub0 = np.array(sv.h.getLp().col_lower_), np.array(sv.h.getLp().col_upper_)
    x = np.zeros(p.n)
    r = sv.solve(x, dict(kind="N3", share=1.0, seed=1))
    assert r["has_point"] and r["status"] == "Optimal"
    assert p.check(r["x"]).feasible and p.objective(r["x"]) == p.toy_optimum
    assert sv.h.getNumRow() == p.m
    lp = sv.h.getLp()
    assert np.array_equal(np.array(lp.col_lower_), lb0) and np.array_equal(np.array(lp.col_upper_), ub0)
    for spec in (dict(kind="N3", share=0.2, seed=2), dict(kind="N4", k=10, seed=3),
                 dict(kind="N2", share=0.1, seed=4, partner="a")):
        aux = np.zeros(p.n) if spec["kind"] == "N2" else None
        q = sv.solve(r["x"], spec, aux)
        assert q["status"] == "Infeasible" and not q["has_point"], (spec, q["status"])
        assert sv.h.getNumRow() == p.m
    # a small neighbourhood from x = 0: either a better point or a proof, never a worse point
    q = sv.solve(x, dict(kind="N3", share=0.02, seed=5))
    assert q["status"] in ("Optimal", "Infeasible")
    if q["has_point"]:
        assert p.check(q["x"]).feasible and p.objective(q["x"]) > 0
    assert sv.stats["requests"] == 5 and sv.stats["solves"] == 5


def test_solver_rins_and_agreement_free_sets(files):
    path, p = files["mixed"]
    sv = S.SubMIPSolver(str(path), None, 2.0)
    x = np.array([5.0, 4.0, 0.0, -4.0])                      # only the free sets are read here (no solve)
    F = sv.free_set(x, dict(kind="N1", seed=1), np.array([5.2, 3.9, 0.3, 1.0]))
    assert list(np.flatnonzero(F)) == []                     # rint(lp) == x on both integers
    F = sv.free_set(x, dict(kind="N1", seed=1), np.array([2.6, 3.9, 0.3, 1.0]))
    assert list(np.flatnonzero(F)) == [0]
    F = sv.free_set(x, dict(kind="N2", seed=1, share=0.01, partner="a"), np.array([5.0, 1.0, 0.0, 0.0]))
    assert list(np.flatnonzero(F)) == [1]
    assert not F[2:].any()                                   # continuous columns are never in F (always free)


def test_solver_deadline_and_cutoff_on_a_minimisation(files):
    path, p = files["cover"]
    sv = S.SubMIPSolver(str(path), None, 2.0)
    x = np.ones(p.n)                                         # every set taken: feasible, far from optimal
    assert p.check(x).feasible
    r = sv.solve(x, dict(kind="N3", share=0.5, seed=1))
    if r["has_point"]:
        assert p.check(r["x"]).feasible and p.objective(r["x"]) < p.objective(x) - 1e-6
    else:
        assert r["status"] == "Infeasible"
    late = S.SubMIPSolver(str(path), None, 2.0, deadline=time.monotonic() - 1.0)
    q = late.solve(x, dict(kind="N3", share=0.5, seed=1))
    assert q["status"] == "after_deadline" and not q["has_point"] and late.stats["solves"] == 0


# ====================================================================================================== worker
def _wait(w, states=("idle",), timeout=60.0):
    end = time.monotonic() + timeout
    msgs = []
    while w.state not in states and time.monotonic() < end:
        msgs += w.poll()
        time.sleep(0.005)
    assert w.state in states, (w.state, w.error, msgs)
    return msgs


@pytest.mark.solver
def test_worker_process_result_and_stop(files):
    path, p = files["knap"]
    w = S.SubMIPWorker(path, L.model_digest(p.names, p.isint), 5.0).start()
    try:
        msgs = _wait(w)
        assert msgs[0][0] == "ready" and w.ready_info["n_int"] == p.n and w.ready_info["nice"] >= S.NICE
        assert w.ready_info["omp_num_threads"] == "1"
        assert w.offer(1, np.zeros(p.n), dict(kind="N3", share=1.0, seed=1))
        assert not w.offer(2, np.zeros(p.n), dict(kind="N3", share=1.0, seed=2))   # one request outstanding
        res = [m for m in _wait(w) if m[0] == "result"]
        assert len(res) == 1 and res[0][1] == 1
        rep = res[0][2]
        assert rep["has_point"] and p.objective(rep["x"]) == p.toy_optimum and rep["nbh"] == "N3"
    finally:
        pid = w.pid
        w.stop()
        w.stop()                                             # idempotent
    assert _gone(pid) and w.state == "stopped"


@pytest.mark.solver
def test_worker_digest_mismatch_fails(files):
    path, p = files["knap"]
    w = S.SubMIPWorker(path, "0" * 32, 5.0).start()
    try:
        msgs = _wait(w, states=("failed",))
        assert any(m[0] == "failed" and "digest" in m[1] for m in msgs)
    finally:
        w.stop()


# ====================================================================================================== engine
@pytest.mark.solver
def test_engine_with_submip_on_counts_replies_and_stops_the_worker(files, tmp_path):
    """Pure-integer toy, `continuous: auto` (no LP decode): replies are counted and traced, every point joins the
    candidate set as ORIGIN_LP_DECODE with `lpd_src` = -(1 + code), the workers are stopped at the end."""
    path, p = files["knap"]
    tr = Trace(tmp_path, "ea")
    eng = Engine(p, cfg_for(**ON, log_every=1), seed=3, trace=tr, warmup=False)
    eng.prepare()
    assert eng.startup["submip"]["state"] == "configured" and not eng.lpd_on
    pids = []
    real = eng._smip_begin

    def begin():
        real()
        pids.extend(w.pid for w in eng.smip)
    eng._smip_begin = begin
    out = eng.run(4.0, time.monotonic())
    c = {k: v for k, v in out.items() if k.startswith("smip_")}
    assert out["exit_reason"] == "budget" and c["smip_replies"] >= 1 and c["smip_failed"] == 0
    assert c["smip_requests"] == c["smip_replies"] + c["smip_lost"] and c["smip_lost"] <= 1
    assert c["smip_requests"] == sum(c[f"smip_by_nbh_{nb}"] for nb in ("N1", "N2a", "N2b", "N3", "N4"))
    assert c["smip_better"] <= c["smip_points"] <= c["smip_replies"]
    assert c["smip_incumbents"] == sum(c[f"smip_incumbents_{nb}"] for nb in ("N1", "N2a", "N2b", "N3", "N4"))
    blk = out["submip"]
    assert blk["states"] in (["idle"], ["busy"]) and blk["errors"] == [None] and blk["ready"][0]["n_int"] == p.n
    assert pids and all(_gone(pid) for pid in pids)
    ev = [e for e in read_events(tmp_path / "ea.events.jsonl") if e["kind"] == "submip"]
    res = [e for e in ev if e["what"] == "result"]
    assert len(res) == c["smip_replies"] and sum(bool(e["better"]) for e in res) == c["smip_better"]
    assert sum(1 for e in ev if e["what"] == "ready") == 1
    assert all(e["better"] is False or (e["checked_ok"] and e["key"] < e["inc_key_sent"]) for e in res)
    g = eng.genealogy()
    neg = g["lpd_src"][g["lpd_src"] < -1]
    assert set(neg.tolist()) <= {-(1 + v) for v in S.NBH_CODES.values()}
    if neg.size:
        assert np.all(g["origin"][g["lpd_src"] < -1] & ORIGIN_LP_DECODE)
    assert out["best_obj"] == p.toy_optimum                  # knapsack(200): the sub-MIP proves / finds the optimum


@pytest.mark.solver
def test_engine_submip_beside_lp_decode_on_a_mixed_toy(files):
    path, p = files["mixed"]
    eng = Engine(p, cfg_for(**ON, **{"repair.continuous": "lp_decode"}), seed=2, warmup=False)
    eng.prepare()
    out = eng.run(2.5, time.monotonic())
    assert out["smip_replies"] >= 1 and out["smip_failed"] == 0 and "lp_decode" in out and "submip" in out
    assert all(_gone(w.pid) for w in eng.smip)


def test_engine_off_is_inert(files):
    path, p = files["knap"]
    eng = Engine(p, cfg_for(), seed=3, warmup=False)
    eng.prepare()
    out = eng.run(0.5, time.monotonic(), max_gens=3)
    assert "submip" not in out and "submip" not in eng.startup
    assert not any(k.startswith("smip_") for k in out) and eng.smip == []
    assert "lpd_src" not in eng.genealogy()


def test_engine_on_needs_the_instance_file():
    with pytest.raises(ValueError, match="submip"):
        Engine(toy.knapsack(20), cfg_for(**ON), seed=1, warmup=False).prepare()


def test_engine_records_a_failed_worker(files):
    """A worker that fails (here: a stub whose state goes "failed" at the first poll) is recorded and never waited on."""
    path, p = files["knap"]

    class Bad:
        state, pid, error = "not_started", None, None

        def start(self):
            self.state = "starting"
            return self

        def poll(self):
            self.state = "failed"
            return [("failed", "boom", "")]

        def offer(self, *a, **k):
            return False

        def stop(self):
            return False

    eng = Engine(p, cfg_for(**ON), seed=1, warmup=False, submip_factory=lambda e: Bad())
    eng.prepare()
    out = eng.run(0.5, time.monotonic(), max_gens=4)
    assert out["smip_failed"] == 1 and out["submip"]["errors"] == ["boom"] and out["smip_requests"] == 0


@pytest.mark.solver
def test_solver_time_limit_holds_per_request(tmp_path):
    """T bounds every request of the persistent model, not only the first (HiGHS applies a MIP's time_limit per run;
    a cumulative rebase gave the second request 2 T on nag)."""
    p = toy.set_cover(600, 400, density=0.02, seed=3)
    sv = S.SubMIPSolver(str(toy.write_mps(p, tmp_path / "cover.mps")), None, 0.3)
    secs = [sv.solve(np.ones(p.n), dict(kind="N3", share=1.0, seed=i + 1))["seconds"] for i in range(3)]
    assert max(secs) < 1.0, secs


@pytest.mark.solver
def test_run_entry_point_writes_summary_and_genealogy(tmp_path):
    """The real run path (`python -m itrea.ea.run`, numpy backend): the summary, events and genealogy files are
    written with `repair.submip: on`, and the genealogy goes through the lineage analysis."""
    import json
    import subprocess
    import sys
    from itrea.analysis.lineage import run_tables
    inst = toy.write_mps(toy.knapsack(200, seed=1), tmp_path / "knap.mps")
    rd = tmp_path / "run"
    env = dict(os.environ, OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="",
               PYTHONPATH=str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    pr = subprocess.run([sys.executable, "-m", "itrea.ea.run", "--instance", str(inst), "--seed", "0", "--budget", "4",
                         "--run-dir", str(rd), "--no-barrier", "--backend", "numpy", "--set", "repair.submip=on",
                         "--set", "repair.submip_time_limit=2", "--set", "population.size=48",
                         "--set", "population.offspring_per_gen=48", "--gpu-mem-gb", "1"],
                        env=env, capture_output=True, timeout=300)
    assert pr.returncode == 0, (pr.stdout + pr.stderr).decode(errors="replace")
    s = json.loads((rd / "ea.summary.json").read_text())
    assert s["startup"]["submip"]["state"] == "configured" and s["smip_replies"] >= 1 and s["smip_failed"] == 0
    assert s["submip"]["errors"] == [None]
    g = dict(np.load(rd / "ea.genealogy.npz"))
    assert "lpd_src" in g
    run_tables(rd)                                           # the lineage analysis reads the run


def test_d048c_seed_offset_shifts_every_seed_and_zero_keeps_phase_b():
    from itrea.ea import submip as S
    a = S.Planner(20.0, 0.1, True)
    b = S.Planner(20.0, 0.1, True, seed_offset=0)
    c = S.Planner(20.0, 0.1, True, seed_offset=2)
    for p in (a, b, c):
        p.recenter(1.0)
    sa = [a.next(True)[0]["seed"] for _ in range(4)]
    sb = [b.next(True)[0]["seed"] for _ in range(4)]
    sc = [c.next(True)[0]["seed"] for _ in range(4)]
    assert sa == sb
    assert sc == [s + 2_000_000 for s in sa]


def test_d048c_seed_offset_is_a_late_default_and_checked():
    import pytest
    from itrea.config import EAConfig
    from itrea import paths
    base = EAConfig.from_yaml(paths.ROOT / "configs/frozen-v2-f1-b3-r5-cold-smip.yaml")
    assert base.repair.submip_seed_offset == 0
    assert base.hash().startswith("b334a40aecdd")             # the phase-B arm's hash is unchanged
    assert base.with_overrides({"repair.submip_seed_offset": 1}).hash() != base.hash()
    with pytest.raises(Exception):
        base.with_overrides({"repair.submip_seed_offset": -1}).validate()


# ---- D-050: N2 restarts ------------------------------------------------------------------------------------------
def _d050_solver(script):
    from itrea.ea import submip as S
    s = S.SubMIPSolver.__new__(S.SubMIPSolver)
    s.T, s.last_padded, s.calls = 20.0, None, []

    def once(x, spec, aux=None, limit=None):
        st, has, padded = script[len(s.calls)]
        s.calls.append((spec["seed"], limit))
        s.last_padded = padded
        return dict(kind=spec["kind"], nbh="N2b", seed=spec["seed"], status=st, seconds=1.0, cpu=1.0, nodes=3,
                    has_point=has, x=None, obj=None, n_free=5, n_ints=10, limit=limit)
    s._solve_once = once
    return s


def test_d050_slices_one_sends_the_phase_b_spec_unchanged():
    from itrea.ea import submip as S
    a, b = S.Planner(20.0, 0.1, True), S.Planner(20.0, 0.1, True, n2_slices=1)
    c = S.Planner(20.0, 0.1, True, n2_slices=2)
    for p in (a, b, c):
        p.recenter(1.0)
    part = lambda: (np.zeros(3), "b")  # noqa: E731
    sa = [a.next(True, part)[0] for _ in range(5)]
    sb = [b.next(True, part)[0] for _ in range(5)]
    sc = [c.next(True, part)[0] for _ in range(5)]
    assert sa == sb and all("slices" not in x for x in sa)
    assert [x.get("slices") for x in sc if x["kind"] == "N2"] == [2] * sum(x["kind"] == "N2" for x in sc)
    assert [dict((k, v) for k, v in x.items() if k != "slices") for x in sc] == sa


def test_d050_time_out_then_point_reports_the_second_try():
    s = _d050_solver([("Time limit reached", False, True), ("Optimal", True, True)])
    rep = s.solve(np.zeros(3), dict(kind="N2", seed=7, share=0.1, partner="b", slices=2))
    assert s.calls == [(7, 10.0), (500_007, 10.0)]
    assert rep["has_point"] and rep["win_try"] == 1 and rep["seed"] == 7 and rep["seconds"] == 2.0
    assert rep["tries"] == [["Time limit reached", 1.0, False], ["Optimal", 1.0, True]]


def test_d050_infeasible_on_an_unpadded_set_skips_the_rest_and_padded_retries():
    s = _d050_solver([("Infeasible", False, False)])
    rep = s.solve(np.zeros(3), dict(kind="N2", seed=1, share=0.1, partner="b", slices=2))
    assert len(s.calls) == 1 and rep["status"] == "Infeasible" and rep["win_try"] is None
    s = _d050_solver([("Infeasible", False, True), ("Time limit reached", False, True)])
    rep = s.solve(np.zeros(3), dict(kind="N2", seed=1, share=0.1, partner="b", slices=2))
    assert len(s.calls) == 2 and rep["status"] == "Time limit reached"


def test_d050_deadline_stops_the_tries_and_other_kinds_ignore_slices():
    s = _d050_solver([("after_deadline", False, None)])
    rep = s.solve(np.zeros(3), dict(kind="N2", seed=1, share=0.1, partner="b", slices=2))
    assert len(s.calls) == 1 and rep["status"] == "after_deadline"
    s = _d050_solver([("Time limit reached", False, None)])
    rep = s.solve(np.zeros(3), dict(kind="N3", seed=1, share=0.1, slices=2))
    assert s.calls == [(1, None)] and "tries" not in rep


def test_d050_field_is_a_late_default():
    from itrea import paths
    from itrea.config import EAConfig
    base = EAConfig.from_yaml(paths.ROOT / "configs/frozen-v2-f1-b3-r5-cold-smip.yaml")
    assert base.repair.submip_n2_slices == 1 and base.hash().startswith("b334a40aecdd")
    assert base.with_overrides({"repair.submip_n2_slices": 2}).hash() != base.hash()
