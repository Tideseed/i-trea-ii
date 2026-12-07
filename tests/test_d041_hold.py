"""D-041 slice 4: back-off mode "hold" on a fake clock — no work before the release, then the forced duty."""
from __future__ import annotations

import pytest

from itrea.config import BackoffCfg, EAConfig
from itrea.ea.backoff import Backoff


def _bo(**kw):
    cfg = BackoffCfg(enabled=True, mode="hold", forced_duty=0.25, hold_s=60.0, **kw)
    return Backoff(cfg, t0=100.0, clock=lambda: 100.0)


def test_hold_sleeps_until_release_then_quarter_duty():
    bo = _bo()
    assert bo.in_phase_y and bo.duty == 0.0
    assert bo.sleep_due(100.0) == pytest.approx(60.0)           # asleep to hold_s (the engine slices and peeks)
    assert bo.sleep_due(158.0) == pytest.approx(2.0)
    assert bo.phase_y_exit(110.0, "own") is None and bo.phase == "H"   # the EA's own incumbent does not release (S2)
    bo.slept(4.0, "gen")
    assert bo.c == 0.0                                          # no debt or credit accrues in phase H
    rec = bo.phase_y_exit(130.0, "peek")                        # cuOpt's first incumbent at 30 s
    assert rec["reason"] == "h_peek" and bo.phase == "forced" and bo.duty == 0.25 and not bo.in_phase_y
    assert bo.phase_y_exit(131.0, "tick") is None
    bo.update(132.0)                                            # 2 s of work at duty 1/4 -> a sleep is due
    assert bo.sleep_due(132.0) > 0


def test_hold_expiry():
    bo = _bo()
    out = bo.update(161.0)
    assert out and out[0]["reason"] == "h_expiry" and bo.y_exit["t"] == pytest.approx(60.0)


def test_hold_hash_rule_and_validation():
    on = EAConfig().with_overrides({"backoff.enabled": True, "backoff.mode": "hold"})
    assert on.hash() != EAConfig().hash()
    a = EAConfig().with_overrides({"backoff.enabled": True, "backoff.mode": "forced"})
    b = a.with_overrides({"backoff.hold_s": 60.0})
    assert a.hash() == b.hash()                                 # hold_s at its default is out of the hash
    with pytest.raises(ValueError):
        EAConfig().with_overrides({"backoff.enabled": True, "backoff.mode": "nap"})
