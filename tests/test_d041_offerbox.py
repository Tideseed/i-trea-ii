"""D-041 slice 2: cuOpt's side of the two-way exchange (cuopt_run.OfferBox), without cuOpt."""
from __future__ import annotations

import types

import numpy as np
import pytest

from itrea.solvers import cuopt_run as C


class _Chan:
    def __init__(self):
        self.q = []

    def post(self, x, obj, seq):
        self.q.append(types.SimpleNamespace(X=np.array([x], float), obj=np.array([obj], float), seq=seq))

    def poll(self):
        return self.q.pop() if self.q else None          # latest wins: the newest only


def _box(mode="offers", ok=True):
    ch, log = _Chan(), []
    to_local = lambda x: x[::-1]                       # canonical -> local: reversed order, to prove the mapping is used
    check = (lambda x, o: (True, "ok")) if ok else (lambda x, o: (False, "row 3 violated"))
    return C.OfferBox(ch, to_local, check, lambda k, **kw: log.append((k, kw)), mode=mode), ch, log


def test_receive_check_and_write_once():
    box, ch, log = _box()
    ch.post([1.0, 2.0, 3.0], 10.0, seq=4)
    box.poll()
    assert box.pending[0] == 4 and np.array_equal(box.pending[1], [3.0, 2.0, 1.0])
    got = box.take(12.0, 1)                              # 10 beats cuOpt's 12 (minimise)
    assert got is not None and np.array_equal(got[1], [3.0, 2.0, 1.0]) and got[2] == 10.0
    box.commit(got)
    assert box.take(12.0, 1) is None                     # committed: written once
    assert box.echo_of([3.0, 2.0, 1.0]) == 4 and box.n["echoes"] == 1
    assert [k for k, _ in log] == ["offer_recv", "set_call", "set_call"]


def test_not_written_when_cuopt_is_better_or_inert():
    box, ch, _ = _box()
    ch.post([0.0, 0.0], 10.0, seq=1)
    box.poll()
    assert box.take(9.0, 1) is None and box.pending is not None   # cuOpt's 9 is better: kept, not written
    p = box.take(None, 1)                                         # cuOpt has no incumbent: offered
    box.failed(p, "TypeError: bad buffer")                        # the write raised (review S5): retried once
    assert box.n["written"] == 0 and box.n["write_errors"] == 1 and box.pending is p
    box.failed(p, "TypeError: bad buffer")                        # twice: dropped (review N5)
    assert box.pending is None
    assert box.echo_of([0.0, 0.0]) is None
    inert, ch2, _ = _box(mode="inert")
    ch2.post([0.0], 1.0, seq=2)
    inert.poll()
    assert inert.take(None, 1) is None and inert.n["written"] == 0


def test_failed_check_is_dropped():
    box, ch, log = _box(ok=False)
    ch.post([1.0], 1.0, seq=7)
    box.poll()
    assert box.pending is None and box.n["dropped"] == 1 and log[-1][0] == "offer_drop"


def test_receive_needs_send():
    a = C.build_parser().parse_args(["--instance", "data/miplib/inst/glass4.mps.gz", "--seed", "0", "--budget", "1", "--run-dir", "/tmp/x", "--no-barrier",
                                     "--receive", "offers"])
    with pytest.raises(C.BadArguments, match="--receive needs --send"):
        C.validate(a)


def test_echo_by_objective_when_the_vector_differs():
    box, ch, _ = _box()
    ch.post([1.0, 2.0], 10.0, seq=5)
    box.poll()
    box.commit(box.take(None, 1))
    assert box.echo_of([2.0, 1.00001]) is None               # not an exact echo: never relabelled (review N2) ...
    assert box.obj_match(10.0) == 5 and box.obj_match(11.0) is None   # ... only logged as an objective match
    assert box.echo_of([2.0, 1.0]) == 5
