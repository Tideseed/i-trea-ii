"""D-041 (review B1): the EA run as A10 configures it (NumPy backend, from_cuopt + to_cuopt, solver channels off, a
real Trace): its own incumbents are offered to cuOpt on `to_cuopt`, JSON-clean in the event stream; with to_cuopt off
nothing is offered."""
from __future__ import annotations

import numpy as np

from itrea.benchmarks import toy
from itrea.trace import Trace, read_events
from test_engine import cfg_for, prepared, run_checked
from test_three_way import ThreeWayMailbox

A10 = {"exchange.from_cuopt": True, "exchange.to_cuopt": True, "exchange.to_solver": False,
       "exchange.from_solver": False, "exchange.use_dual_bound": False, "exchange.use_root_lp": False,
       "lp_stream.enabled": False}


class _Offers:
    def __init__(self):
        self.posts = []

    def post(self, X, obj, origin=None):
        self.posts.append((np.asarray(X), np.asarray(obj), origin))
        return len(self.posts)


def _run(tmp_path, overrides):
    p = toy.knapsack(30)
    mb = ThreeWayMailbox()                       # cuOpt silent: no incumbent, so every own improvement is offered
    mb.to_cuopt = _Offers()
    tr = Trace(tmp_path, "ea")
    eng = prepared(p, cfg_for(**overrides, **{"exchange.poll_s": 1e-6, "log_every": 1}), seed=3, mailbox=mb, trace=tr)
    run_checked(eng, 4)
    out = eng.finish()
    tr.close()
    return eng, out, mb, read_events(tmp_path / "ea.events.jsonl")


def test_a10_offers_own_incumbents_json_clean(tmp_path):
    eng, out, mb, ev = _run(tmp_path, A10)
    offers = [e for e in ev if e["kind"] == "offer_cuopt"]
    assert eng.to_cuopt and len(mb.to_cuopt.posts) == out["cuopt_offers"] == len(offers) >= 1
    assert all(isinstance(e["hash"], str) and len(e["hash"]) == 32 for e in offers)
    assert mb.posts == []                        # no solver: nothing on to_solver
    assert [e["seq"] for e in offers] == list(range(1, len(offers) + 1))


def test_to_cuopt_off_offers_nothing(tmp_path):
    off = dict(A10, **{"exchange.to_cuopt": False})
    eng, out, mb, ev = _run(tmp_path, off)
    assert not eng.to_cuopt and mb.to_cuopt.posts == [] and "cuopt_offers" not in out
    assert not any(e["kind"] == "offer_cuopt" for e in ev)
