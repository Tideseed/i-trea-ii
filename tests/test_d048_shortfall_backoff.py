"""D-048 R3a: `seeding.shortfall_backoff` skips the shortfall fill for 10 generations after 3 consecutive fills that
admitted nothing, then makes one trial fill; off by default (hash unchanged)."""
from __future__ import annotations

from itrea.benchmarks import toy
from itrea.config import EAConfig
from test_engine import cfg_for, prepared, run_checked




def test_backoff_off_by_default_and_hash():
    assert EAConfig().seeding.shortfall_backoff is False
    assert EAConfig().hash() == EAConfig().with_overrides({"seeding.shortfall_backoff": False}).hash()


def test_backoff_state_machine_direct():
    p = toy.knapsack(30)
    eng = prepared(p, cfg_for(**{"seeding.shortfall_backoff": True}), seed=4)
    eng.begin(__import__("time").monotonic(), 3600.0)
    n_fill = 0

    def admit(Xn, onv, replace=None, strat=None):
        nonlocal n_fill
        n_fill += 1
        return 0
    eng._admit = admit

    class S:
        shortfall = 1
    eng.last_surv = S()
    import numpy as np
    full = eng.pop
    eng.pop = full.take(eng.bk, np.arange(full.size - 2))
    seq = []
    for _ in range(30):
        before = n_fill
        eng._after_survival()
        seq.append(n_fill - before)
    # 3 fills, 10 skips, 1 trial (0) -> 10 skips, 1 trial ...
    assert seq[:3] == [1, 1, 1] and seq[3:13] == [0] * 10 and seq[13] == 1 and seq[14:24] == [0] * 10 and seq[24] == 1


def test_r5_ls_budget_late_default_and_effect():
    from itrea.ea.engine import transient_budgets
    c = EAConfig().with_overrides({"gpu_mem_gb": 12.0})
    assert EAConfig().repair.ls_mem_frac == 0.0
    assert EAConfig().hash() == EAConfig().with_overrides({"repair.ls_mem_frac": 0.0}).hash()
    b0 = transient_budgets(c)
    b1 = transient_budgets(c.with_overrides({"repair.ls_mem_frac": 0.5}))
    assert b1["local_search"] == 6 * 1024 ** 3 and b1["evaluate"] == b0["evaluate"] and b1["operators"] == b0["operators"]


def test_r4_clock_descends_without_gains():
    from itrea.config import RepairClockCfg
    from itrea.ea.repair_clock import RepairClock
    assert EAConfig().repair_clock.no_gain == "stay"
    assert EAConfig().hash() == EAConfig().with_overrides({"repair_clock.no_gain": "stay"}).hash()
    rc = RepairClock(RepairClockCfg(enabled=True, mode="active", min_gens=2, no_gain="descend"))
    rc.selfstop_steps.extend([1000] * 50)
    rc.nogain = 1
    assert rc._choose() == rc.NONE                          # not yet min_gens gain-free generations
    rc.nogain = 2
    seq = []
    for _ in range(6):
        rc.cur = rc._choose()
        seq.append(rc.label(rc.cur))
        rc.nogain = 2
    assert seq == [512, 256, 128, 128, 128, 128]
    stay = RepairClock(RepairClockCfg(enabled=True, mode="active", min_gens=2))
    stay.nogain = 10
    assert stay._choose() == stay.NONE
