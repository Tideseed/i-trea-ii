"""D-037's four tests of the one checker rule (vault/50-decisions/D-037): (a) the same vector gets the same verdict
whichever producer role (reader) it comes from; (b) an integrality violation of 5e-6 fails at the rule and passes in the
1e-5 sensitivity reading; (c) an incumbent that beats the reference gives gap 0 under z* and its recomputed gap under the
best-of-study reference; (d) TOL and OBJ_TOL are pinned to 1e-6 and CHECKER_VERSION follows the module's bump rule."""
from __future__ import annotations

import re

import numpy as np
import pytest
import scipy.sparse as sps

from itrea.analysis import check_solutions as C
from itrea.analysis import metrics as M
from itrea.benchmarks import toy
from itrea.problem import from_arrays

ROLES = ("cuopt", "ea", "scip", "highs")


@pytest.fixture(scope="module")
def mixed_mps(tmp_path_factory):
    p = toy.mixed()
    return p, toy.write_mps(p, tmp_path_factory.mktemp("d037") / "mixed.mps")


def test_a_same_vector_same_verdict_for_every_producer_role(mixed_mps):
    """(a) A vector streamed by cuOpt into A9 and the same vector posted by the EA are read by different readers
    (PRODUCER_READER) and must get one verdict: feasible, ok, reason, and the recomputed objective to 1e-12."""
    p, mps = mixed_mps
    vectors = [np.array([3.0, 2.0, 0.0, 0.0]),            # feasible
               np.array([3.0 + 2e-6, 2.0, 0.0, 0.0]),     # integrality (and row) violation at the rule
               np.array([3.0, 2.0, -2e-6, 6e-6]),         # bound violation
               np.array([3.0, 2.0, 0.0, 5e-7])]           # inside the rule
    verdicts = {}
    for role in ROLES:
        m = C.read_model(mps, C.reader_for(role))
        verdicts[role] = [C.check_named(m, p.names, x, p.objective(x)) for x in vectors]
    keys = ("feasible", "ok", "obj_ok", "reason")
    for i in range(len(vectors)):
        ref = verdicts["cuopt"][i]
        for role in ROLES[1:]:
            r = verdicts[role][i]
            assert {k: r[k] for k in keys} == {k: ref[k] for k in keys}, (role, i)
            assert r["obj_recomputed"] == pytest.approx(ref["obj_recomputed"], rel=0, abs=1e-12)


def test_b_integrality_5e6_fails_at_the_rule_and_passes_in_the_1e5_sensitivity(tmp_path):
    """(b) z integer in [0, 10], w continuous, one slack row z + w <= 100: z = 3 + 5e-6 is an integrality violation of
    5e-6 only (no row or bound is near). It fails at TOL = 1e-6 (the arm's trajectory loses it) and passes when the
    check is re-run at 1e-5, which is the sensitivity column D-037 reports beside the rule."""
    p = from_arrays(sps.csr_matrix(np.array([[1.0, 1.0]])), [-np.inf], [100.0], [0.0, 0.0], [10.0, 100.0],
                    [1.0, 1.0], [True, False], names=["z", "w"])
    m = C.read_model(toy.write_mps(p, tmp_path / "int5e6.mps"), "highs")
    x = np.array([3.0 + 5e-6, 0.0])
    at_rule = C.check_named(m, p.names, x, None)
    assert not at_rule["ok"] and at_rule["reason"] == "integrality"
    assert at_rule["worst_int"] == pytest.approx(5e-6, rel=1e-6) and at_rule["n_viol_rows"] == 0
    sens = C.check_named(m, p.names, x, None, tol=1e-5)
    assert sens["ok"] and sens["feasible"] and sens["reason"] == ""
    # cuOpt's own integrality tolerance is 1e-5 (D-034 § Environment): the rule is stricter than cuOpt, by this case.
    assert C.TOL < 1e-5


def test_c_beats_ref_gives_gap_zero_under_zstar_and_the_recomputed_gap_under_best_of_study():
    """(c) One incumbent at t = 10 s of T = 100 s, value 99.0 against z* = 100 (minimisation): under z* the gap is 0 with
    the flag beats_ref (P = 10/100 = 0.10); under the best-of-study reference (the same 99.0) the gap is 0 without the
    flag; under a best-of-study reference below it (98.0) the gap is recomputed and P grows."""
    steps = [(10.0, 99.0)]
    under_zstar = M.primal_integral(steps, 100.0, 1, 100.0)
    assert under_zstar.value == pytest.approx(0.10) and M.BEATS_REF in under_zstar.flags
    assert under_zstar.beats_ref_t == 10.0
    best = M.primal_integral(steps, 99.0, 1, 100.0)
    assert best.value == pytest.approx(0.10) and M.BEATS_REF not in best.flags and best.beats_ref_t is None
    deeper = M.primal_integral(steps, 98.0, 1, 100.0)
    gap, flags = M.primal_gap(99.0, 98.0, 1)
    assert gap > 0 and M.BEATS_REF not in flags
    assert deeper.value == pytest.approx(0.10 + 0.90 * gap) and deeper.value > under_zstar.value
    # maximisation reads the same way
    mx = M.primal_integral([(10.0, 101.0)], 100.0, -1, 100.0)
    assert mx.value == pytest.approx(0.10) and M.BEATS_REF in mx.flags


def test_d_tolerances_pinned_to_1e6_and_checker_version_follows_the_bump_rule():
    """(d) D-037: 1e-6 for every arm. Any change to TOL or OBJ_TOL is a new decision (Berk's) and must bump
    CHECKER_VERSION (module docstring); this test pins the three so the change cannot pass unnoticed."""
    assert C.TOL == 1e-6 and C.OBJ_TOL == 1e-6
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}\.\d+", C.CHECKER_VERSION), C.CHECKER_VERSION
    assert C.CHECKER_VERSION == "2026-10-06.1", "TOL/OBJ_TOL unchanged -> the version must not have moved without a decision"
    # the rule reaches every producer role through one reader map
    assert set(C.PRODUCER_READER) == {"scip", "highs", "ea", "cuopt"} and set(C.PRODUCER_READER.values()) == {"scip", "highs"}


def test_b2_integrality_only_sensitivity_keeps_bounds_and_rows_at_the_rule(tmp_path):
    """D-037 sensitivity column: `int_tol=1e-5` relaxes integrality alone. z = 3 + 5e-6 passes with it; adding a bound
    violation of 5e-6 on w (w = -5e-6 below its lower bound 0) still fails, because bounds stay at TOL = 1e-6."""
    p = from_arrays(sps.csr_matrix(np.array([[1.0, 1.0]])), [-np.inf], [100.0], [0.0, 0.0], [10.0, 100.0],
                    [1.0, 1.0], [True, False], names=["z", "w"])
    m = C.read_model(toy.write_mps(p, tmp_path / "int5e6b.mps"), "highs")
    ok = C.check_named(m, p.names, np.array([3.0 + 5e-6, 0.0]), None, int_tol=1e-5)
    assert ok["ok"] and ok["reason"] == ""
    bad = C.check_named(m, p.names, np.array([3.0 + 5e-6, -5e-6]), None, int_tol=1e-5)
    assert not bad["ok"] and bad["reason"] == "bound"
    default = C.check_named(m, p.names, np.array([3.0 + 5e-6, 0.0]), None)
    assert not default["ok"] and default["reason"] == "integrality"
