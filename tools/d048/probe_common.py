"""Shared helpers of the two D-048 search-phase CPU probes (polish_probe.py, submip_probe.py)."""
from __future__ import annotations

import gzip
import json

import numpy as np

from itrea.analysis.check_solutions import check_vector


def load_rows(path):
    """The warm file: a JSON list of {var name: value} rows (non-zeros) or a single dict."""
    d = json.load(gzip.open(path, "rt"))
    return [d] if isinstance(d, dict) else d


def row_to_x(M, row):
    """Model-order vector of a row; integers are ROUNDED here, before anything is fixed (spec)."""
    x = np.zeros(M.n)
    for name, v in row.items():
        j = M.index.get(name)
        if j is not None:
            x[j] = float(v)
    x[M.isint] = np.rint(x[M.isint])
    return x


def violations(M, x):
    """Largest absolute row and bound violation of x."""
    ax = M.A @ x
    rv = np.maximum(np.where(np.isfinite(M.rl), M.rl - ax, 0.0), np.where(np.isfinite(M.ru), ax - M.ru, 0.0))
    bv = np.maximum(np.where(np.isfinite(M.lb), M.lb - x, 0.0), np.where(np.isfinite(M.ub), x - M.ub, 0.0))
    return float(max(0.0, rv.max())), float(max(0.0, bv.max()))


def best_checked_row(M, rows):
    """The best row by objective that PASSES the checker (1e-6) after rounding the integers. A raw best-by-objective
    row can be infeasible: bts4-cta's row 0 (762,291.6) violates 28 rows by up to 4e-3; row 1 (762,985.98) is the
    incumbent the spec means. Returns (index, x, check dict, list of (index, c.x, ok) for the rows examined)."""
    cand = []
    for k, r in enumerate(rows):
        x = row_to_x(M, r)
        cand.append((M.sense * (float(M.c @ x) + M.offset), k, x))
    cand.sort(key=lambda t: t[0])
    seen = []
    for o, k, x in cand:
        ck = check_vector(M, x, None)
        seen.append((k, o, bool(ck["ok"])))
        if ck["ok"]:
            return k, x, ck, seen
    return None, None, None, seen
