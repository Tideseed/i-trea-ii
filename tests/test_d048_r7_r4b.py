"""D-048 R7 (`ranks.rank1_distinct: integer_part`) and R4b (`repair_clock.warm_post`): late defaults, hashes unchanged;
R7 keeps one feasible candidate per integer assignment in Rank 1."""
from __future__ import annotations

import numpy as np

from itrea.config import EAConfig, RankCfg
from itrea.ea.ranks import R1, three_rank_survival


def test_defaults_and_hash():
    c = EAConfig()
    assert c.ranks.rank1_distinct == "vector" and c.repair_clock.warm_post is False
    assert c.hash() == c.with_overrides({"ranks.rank1_distinct": "vector", "repair_clock.warm_post": False}).hash()


def test_r7_one_per_integer_assignment():
    N = 40
    key = np.arange(N, dtype=float)                      # all feasible, distinct keys
    viol = np.zeros(N)
    feas = np.ones(N, bool)
    ik = np.repeat(np.arange(4), 10).astype(complex)     # 4 integer assignments, 10 rows each
    base = RankCfg(y=0.5, elite_basis="population", rank1_twins="keep")
    s0 = three_rank_survival(key, viol, feas, 20, base)
    s1 = three_rank_survival(key, viol, feas, 20, RankCfg(y=0.5, elite_basis="population", rank1_twins="keep",
                                                           rank1_distinct="integer_part"), int_key=ik)
    r1_0 = s0.idx[s0.rank == R1]
    r1_1 = s1.idx[s1.rank == R1]
    assert r1_0.size == 10                                # ceil(0.5 * 20)
    assert sorted(r1_1.tolist()) == [0, 10, 20, 30]       # the best of each assignment


def test_r7_and_r4b_in_the_engine():
    from itrea.benchmarks import toy
    from test_engine import cfg_for, prepared, run_checked
    p = toy.knapsack(30)
    eng = prepared(p, cfg_for(**{"ranks.rank1_distinct": "integer_part", "ranks.elite_basis": "population",
                                 "ranks.rank1_twins": "keep", "repair_clock.warm_post": True}), seed=3)
    run_checked(eng, 4)
    out = eng.finish()
    assert out["generations"] >= 4
