"""D-041 slice 0 replay helpers on a synthetic trace."""
from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("s0", Path(__file__).resolve().parents[1] / "tools" / "d041_slice0.py")
s0 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s0)


def test_best_so_far_and_sense():
    assert s0.best_so_far([(1, 10), (2, 12), (3, 8)], 1) == [(1, 10), (3, 8)]
    assert s0.best_so_far([(1, 10), (2, 12)], -1) == [(1, -10), (2, -12)]      # maximise: 12 is better


def test_share_better():
    ea = [(100.0, 5.0)]                          # EA has 5 from t=100
    cu = [(300.0, 4.0)]                          # cuOpt has nothing until 300, then 4 (better)
    assert s0.share_better(ea, cu, 600.0) == pytest.approx(200 / 600)
    assert s0.share_better([], cu, 600.0) == 0.0
    assert s0.share_better(ea, [], 600.0) == pytest.approx(500 / 600)       # cuOpt never: EA better from 100
    assert s0.share_better([(0.0, 1.0)], [(0.0, 1.0)], 600.0) == 0.0          # ties are not better
