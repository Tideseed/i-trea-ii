"""Part A's reader (itrea.analysis.part_a) on synthetic runs: completeness, membership, the one-sided exact test,
the decision words, the guard and the enlargement rule (D-036, D-038, D-039)."""
from __future__ import annotations

import itertools
import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats as st

from itrea.analysis import part_a as PA
from itrea.analysis import stats as S


def _pool(n=32):
    rows = []
    for k in range(n):
        rows.append(dict(instance=f"i{k:02d}", side="test", look1=k < 27, run_order=k + 1,
                         stratum="miplib_feas" if k == 9 else ("pglib" if k in (7, 8) else "miplib_opt"),
                         p_degenerate=k == 6, w_scip=k < 10, w_cuopt=k in (0, 1, 2, 9)))
        if 10 <= k:
            rows[-1]["stratum"] = "ml4co"
    rows.append(dict(instance="t0", side="tuning", look1=False, run_order=np.nan, stratum="miplib_opt",
                     p_degenerate=False, w_scip=False, w_cuopt=False))
    return pd.DataFrame(rows)


def _runs(pool, p9=0.3, p0=0.6, p6=0.5, drop=None, hash9=PA.A9_RUN_HASH, frozen=True, **extra):
    out = []
    for r in pool[(pool.side == "test") & pool.look1].itertuples():
        for sd in PA.SEEDS:
            for arm, p, s_, h in (("A9", p9, "pa-look1", hash9), ("A6F", p6, "pa-look1", PA.A6F_RUN_HASH),
                                  ("A0", p0, "pa-look1-a0", PA.A0_RUN_HASH)):
                if drop and (r.instance, sd, arm) in (drop if isinstance(drop, list) else [drop]):
                    continue
                out.append(dict(set=s_, instance=r.instance, seed=sd, arm=PA.ARMS[arm], budget=300.0,
                                harness=PA._ext_harness(), split="test", block=f"{r.instance}__s{sd}__{s_}",
                                block_void=False, gpu_void=False, pre_t0=False, n_inc_unchecked=0,
                                incumbents_missing="", **extra,
                                status="completed", synthetic=False, ref_frozen=frozen, run_hash=h,
                                pt=p + 0.01 * (int(r.instance[1:]) % 5) * (arm == "A9"), t_first=10.0,
                                t_first_event=True))
    return pd.DataFrame(out)


def test_exact_one_sided_matches_scipy_without_ties():
    d = np.array([0.31, -0.05, 0.22, 0.4, 0.13, -0.11, 0.27, 0.36])
    ours = PA.wilcoxon_one_sided_exact(d)["p"]
    ref = st.wilcoxon(d, alternative="greater", method="exact").pvalue
    assert ours == pytest.approx(ref, abs=1e-12)


def test_exact_one_sided_floor_values():
    assert PA.wilcoxon_one_sided_exact([0.2] * 3)["p"] == pytest.approx(1 / 8)
    assert PA.wilcoxon_one_sided_exact([0.1, 0.2, 0.3, 0.4, 0.5])["p"] == pytest.approx(1 / 32)
    assert PA.wilcoxon_one_sided_exact([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])["p"] == pytest.approx(1 / 64)
    # ties stay exact: enumerate by hand
    d = [0.2, 0.2, -0.2, 0.4]
    ranks = pd.Series(np.abs(d)).rank().to_numpy()
    w = ranks[np.array(d) > 0].sum()
    allw = [np.dot(s, ranks) for s in itertools.product((0, 1), repeat=4)]
    assert PA.wilcoxon_one_sided_exact(d)["p"] == pytest.approx(np.mean(np.array(allw) >= w))


def test_decision_words():
    assert PA.decide_one_sided(0.01, 0.05, 0.05, 0.4) == S.SUPPORTED
    assert PA.decide_one_sided(0.03, 0.05, 0.05, 0.4) == S.INCONCLUSIVE        # p above 0.025
    assert PA.decide_one_sided(0.01, -0.01, -0.01, 0.4) == S.INCONCLUSIVE      # lower bound not above 0
    assert PA.decide_one_sided(0.5, -0.2, -0.2, 0.04) == S.NEGATIVE
    assert PA.decide_one_sided(0.9, -0.3, -0.3, -0.01) == S.ARM_WORSE


def test_read_look_membership_and_verdicts():
    pool = _pool()
    res = PA.read_look(1, _runs(pool), pool)
    # P-testable W_SCIP in look 1: i00..i09 minus i06 (P-degenerate) and i09 (feasibility) = 8
    assert res["scip_side"]["n"] == 8 and res["scip_side"]["verdict"] == S.SUPPORTED
    # cuOpt side: i00, i01, i02 (i09 is feasibility) -> 3, cannot be supported
    assert res["cuopt_side"]["n"] == 3 and res["cuopt_side"]["verdict"] != S.SUPPORTED
    assert res["cuopt_side"]["wilcoxon"]["p"] >= 1 / 8 - 1e-12
    assert res["guard"]["A0"]["ok"] and res["guard"]["A6F"]["ok"]
    assert {r["instance"] for r in res["not_p_testable_weak"]} == {"i06", "i09"}
    assert res["enlarge_to_look2"] is True                       # cuOpt side inconclusive, nothing negative
    assert res["sensitivities"]["scip_without_pglib"]["n"] == 6
    # d uses the epsilon floor 0.2: P 0.6 vs ~0.3 -> d = (0.6 - p9) / 0.6
    one = res["scip_side"]["per_instance"][0]
    assert one["d"] == pytest.approx((one["p_ctrl"] - one["p_arm"]) / max(one["p_ctrl"], one["p_arm"], 0.2), abs=1e-6)


def test_arm_worse_stops_enlargement():
    pool = _pool()
    res = PA.read_look(1, _runs(pool, p9=0.9, p0=0.3, p6=0.3), pool)
    assert res["scip_side"]["verdict"] == S.ARM_WORSE and res["enlarge_to_look2"] is False
    assert not res["guard"]["A0"]["ok"]


def test_incomplete_or_invalid_look_is_refused():
    pool = _pool()
    with pytest.raises(PA.IncompleteLook, match="incomplete"):
        PA.read_look(1, _runs(pool, drop=("i03", 1000, "A9")), pool)
    sk = {("pa-look1", "i03__s1000__pa-look1")}
    with pytest.raises(PA.IncompleteLook, match="kept runs"):        # half a skipped block is not a skipped block
        PA.read_look(1, _runs(pool, drop=("i03", 1000, "A9")), pool, skipped=sk)
    res = PA.read_look(1, _runs(pool, drop=[("i03", 1000, "A9"), ("i03", 1000, "A6F")]), pool, skipped=sk)
    assert res["validity"]["skipped_twice_void"] == ["i03 s1000 A9@pa", "i03 s1000 A6F@pa"]
    with pytest.raises(PA.IncompleteLook, match="incomplete"):       # a GPU skip never excuses A0
        PA.read_look(1, _runs(pool, drop=[("i03", 1000, "A9"), ("i03", 1000, "A6F"), ("i03", 1000, "A0")]), pool,
                     skipped=sk)
    with pytest.raises(PA.IncompleteLook, match="harness"):
        PA.read_look(1, _runs(pool).assign(harness="ext"), pool)
    with pytest.raises(PA.IncompleteLook, match="NaN"):
        r = _runs(pool)
        r.loc[0, "pt"] = float("nan")
        PA.read_look(1, r, pool)
    with pytest.raises(PA.IncompleteLook, match="block_void"):
        PA.read_look(1, _runs(pool).assign(block_void=True), pool)
    with pytest.raises(PA.IncompleteLook, match="look 2"):
        PA.read_look(2, _runs(pool), pool)
    with pytest.raises(PA.IncompleteLook, match="run hash"):
        PA.read_look(1, _runs(pool, hash9="deadbeef0000"), pool)
    r = _runs(pool)
    r.loc[r["arm"] == "A0@pa", "status"] = "failed"                   # a crash is kept (D-002 §6)
    assert PA.read_look(1, r, pool)["validity"]["kept_failed"] == 54
    with pytest.raises(PA.IncompleteLook, match="frozen reference"):
        PA.read_look(1, _runs(pool, frozen=False), pool)
