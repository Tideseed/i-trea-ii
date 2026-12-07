"""D-044: `seeding.warm_start` injects one solution (a `<role>.sol.json.gz`) into the first candidate set: the EA's best
at generation 0 is at least as good as the warm solution and never gets worse; off by default, and the recorded
configuration hashes stand (the field is in `_LATE_DEFAULTS`)."""
from __future__ import annotations

import gzip
import json

import numpy as np

from itrea.benchmarks import toy
from itrea.config import EAConfig
from itrea.trace import Trace, read_events
from test_engine import cfg_for, prepared, run_checked


def _greedy_knapsack(p) -> np.ndarray:
    """A feasible, good knapsack point (items by value / weight while the row fits)."""
    x = np.zeros(p.n)
    w = np.asarray(p.A.todense()).ravel() if p.m == 1 else None
    order = np.argsort(-(np.asarray(p.c) / np.maximum(w, 1e-9)))
    for j in order:
        x[j] = 1.0
        if float(w @ x) > float(p.ru[0]) + 1e-9:
            x[j] = 0.0
    return x


def _write(tmp_path, p, x) -> str:
    path = tmp_path / "warm.sol.json.gz"
    with gzip.open(path, "wt") as f:
        json.dump({p.names[j]: float(x[j]) for j in np.flatnonzero(x)} | {"not_a_variable": 1.0}, f)
    return str(path)


def test_warm_start_enters_and_is_kept(tmp_path):
    p = toy.knapsack(30)
    x = _greedy_knapsack(p)
    assert p.violation(x) <= 1e-9
    warm_key = float(p.key_of_objective(float(p.objective(x))))
    tr = Trace(tmp_path, "ea")
    eng = prepared(p, cfg_for(**{"seeding.warm_start": _write(tmp_path, p, x), "log_every": 1}), seed=5, trace=tr)
    run_checked(eng, 3)
    out = eng.finish()
    tr.close()
    ev = read_events(tmp_path / "ea.events.jsonl")
    warm = [e for e in ev if e["kind"] == "warm_start"]
    assert len(warm) == 1 and warm[0]["unknown"] == 1
    gens = [e for e in ev if e["kind"] == "gen"]
    assert gens and gens[0]["best_key"] <= warm_key + 1e-9          # the warm row is in generation 0's population
    keys = [g["best_key"] for g in gens]
    assert all(b <= a + 1e-12 for a, b in zip(keys, keys[1:]))      # never worse afterwards
    assert out["best_key"] <= warm_key + 1e-9


def test_warm_start_off_by_default_and_hash_stands():
    assert EAConfig().seeding.warm_start == ""
    assert EAConfig().hash() == EAConfig().with_overrides({"seeding.warm_start": ""}).hash()
    assert EAConfig().hash() != EAConfig().with_overrides({"seeding.warm_start": "x.sol.json.gz"}).hash()


def test_warm_start_list_injects_every_row(tmp_path):
    p = toy.knapsack(30)
    x = _greedy_knapsack(p)
    y = x.copy()
    y[np.flatnonzero(y)[0]] = 0.0                                   # a second, worse feasible point
    path = tmp_path / "warm_list.sol.json.gz"
    with gzip.open(path, "wt") as f:
        json.dump([{p.names[j]: float(v[j]) for j in np.flatnonzero(v)} for v in (x, y)], f)
    tr = Trace(tmp_path, "ea")
    eng = prepared(p, cfg_for(**{"seeding.warm_start": str(path), "log_every": 1}), seed=5, trace=tr)
    run_checked(eng, 1)
    eng.finish()
    tr.close()
    warm = [e for e in read_events(tmp_path / "ea.events.jsonl") if e["kind"] == "warm_start"]
    assert len(warm) == 1 and warm[0]["rows"] == 2 and eng.c["warm_rows"] == 2
