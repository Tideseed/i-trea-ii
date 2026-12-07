"""D-041 slice 5: write the SET-callback probe's --sol JSON {names, x, obj} for an instance from a run's sparse
<role>.sol.json.gz (name -> value, nonzeros only): every model variable (HiGHS parse), zeros filled, objective recomputed,
and the vector checked with D-037's checker (must be feasible, or the "inject" probe would test nothing).
    PYTHONPATH=src python tools/d041_probe_sol.py <sol.json.gz> <instance.mps.gz> <out.json>
"""
from __future__ import annotations

import gzip
import json
import sys

import numpy as np

from itrea.analysis.check_solutions import check_vector, read_model


def main(argv=None) -> int:
    sol, inst, out = (argv or sys.argv[1:])[:3]
    m = read_model(inst, "highs")
    d = json.load(gzip.open(sol))
    x = np.array([float(d.get(nm, 0.0)) for nm in m.names])
    obj = float(m.c @ x + m.offset)
    v = check_vector(m, x, obj)
    if not v.get("ok"):
        print(f"refused: the vector fails the check: {v.get('reason')}")
        return 2
    json.dump(dict(names=list(m.names), x=x.tolist(), obj=obj), open(out, "w"))
    print(f"{len(m.names)} variables, obj {obj}, checked ok -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
