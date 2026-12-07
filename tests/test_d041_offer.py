"""D-041 slice 1: the EA -> cuOpt offer channel and rule (two-way arm A10), and that frozen-v2's hash is unchanged."""
from __future__ import annotations

import math
import types

import numpy as np
import pytest

from itrea import paths
from itrea.config import EAConfig
from itrea.ea import engine as E
from itrea.exchange.mailbox import Mailbox


def test_hashes_unchanged_by_the_new_field():
    assert EAConfig().hash() == "9ac4a93bf93b"
    assert EAConfig.from_yaml(paths.resolve("configs/frozen-v2.yaml")).hash() == "835c7c5a249c"
    on = EAConfig().with_overrides({"exchange.from_cuopt": True, "exchange.to_cuopt": True})
    assert on.hash() != "9ac4a93bf93b"                      # switched on, it is part of the configuration


class _Trace:
    def __init__(self):
        self.ev = []

    def event(self, kind, **kw):
        self.ev.append((kind, kw))


def _stub(tmp_path, inc_cuopt, gain=1e-9):
    mb = Mailbox(tmp_path / "mb", "runner", create=True, run_id="r")
    return types.SimpleNamespace(inc_cuopt=inc_cuopt, mailbox=mb, cuopt_offered={}, c={"cuopt_offers": 0},
                                 trace=_Trace(), cfg=types.SimpleNamespace(exchange=types.SimpleNamespace(
                                     post_min_gain=gain)))


def test_offer_when_cuopt_has_nothing_and_when_better(tmp_path):
    s = _stub(tmp_path, math.inf)
    x = np.array([1.0, 0.0, 2.0])
    seq = E.Engine._offer_cuopt(s, x, 5.0, 5.0, 0, 7)
    assert seq is not None and s.c["cuopt_offers"] == 1
    msg = s.mailbox.to_cuopt.poll()
    assert msg is not None and np.array_equal(msg.X[0], x) and float(msg.obj[0]) == 5.0
    assert s.trace.ev[0][0] == "offer_cuopt" and s.trace.ev[0][1]["hash"] == s.cuopt_offered[seq]
    s.inc_cuopt = 6.0                                       # key 5 beats cuOpt's 6 (minimisation key)
    assert E.Engine._offer_cuopt(s, x, 5.0, 5.0, 0, 8) is not None


def test_no_offer_when_not_better(tmp_path):
    s = _stub(tmp_path, 5.0)
    assert E.Engine._offer_cuopt(s, np.zeros(3), 5.0, 5.0, 0, 1) is None   # equal is not better
    assert E.Engine._offer_cuopt(s, np.zeros(3), 6.0, 6.0, 0, 1) is None   # worse
    assert s.c["cuopt_offers"] == 0 and s.mailbox.to_cuopt.poll() is None


def test_unchanged_cuopt_vectors_are_never_offered():
    import inspect
    src = inspect.getsource(E.Engine._new_incumbent)
    assert 'if self.to_cuopt and src != "cuopt"' in src


def test_to_cuopt_needs_from_cuopt():
    with pytest.raises(ValueError, match="to_cuopt"):
        EAConfig().with_overrides({"exchange.to_cuopt": True})
