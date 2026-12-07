"""Targeted D-037 check of one run set's incumbents, with progress output (the run-level checker gives none).

Same verdict function as `itrea.analysis.check_solutions.check_incumbents` (`check_named` -> `check_vector`, reader by
producer, tol = TOL); differences: incumbents are checked one at a time from the sparse npz (no full materialisation),
a progress line every 200 rows, and a per-row wall time column. Output columns match what `tools/d042_s3c.py` reads.

    PYTHONPATH=src python tools/d042_fastcheck.py traces/raw/d042-s3c datasets/d042_s3c_fastchecked.parquet
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from itrea.analysis import check_solutions as C


def main(argv=None) -> int:
    root, out = (argv or sys.argv[1:])[:2]
    cache, rows, n = C.ModelCache(), [], 0
    t_start = time.time()
    for d in C.find_run_dirs([root]):
        rj = json.loads((d / "run.json").read_text())
        inst = C.run_instance(d, rj)
        for npz in sorted(d.glob("*.incumbents.npz")):
            role = npz.name[: -len(".incumbents.npz")]
            summ = C._read_json(d / f"{role}.summary.json")
            prod = C.producer_of(role, summ, rj.get("arm") or summ.get("arm"))
            model = cache.get(inst, C.reader_for(prod))
            z = np.load(npz, allow_pickle=False)
            names = [str(s) for s in z["names"]]
            nm = C.NameMap(model, names)
            ptr, idx, val = z["ptr"], z["idx"], z["val"]
            tt, oo = z["t"], z["obj"]
            for k in range(len(oo)):
                x = np.zeros(len(names))
                a, b = int(ptr[k]), int(ptr[k + 1])
                x[idx[a:b]] = val[a:b]
                t0 = time.time()
                r = C.check_named(model, names, x, float(oo[k]), C.TOL, nm)
                r.setdefault("obj_reported", float(oo[k]))
                rows.append(dict(r, run_id=rj.get("run_id") or d.name, role=role, k=k, t=float(tt[k]),
                                 checked=True, sense=model.sense, wall_s=round(time.time() - t0, 3)))
                n += 1
                if n % 200 == 0:
                    print(f"{n} checked, {time.time() - t_start:.0f} s, last {d.name[:40]} {role} k={k} "
                          f"wall {rows[-1]['wall_s']} s ok={rows[-1].get('ok')}", flush=True)
    df = pd.DataFrame(rows)
    df.to_parquet(out, index=False)
    print(f"{len(df)} incumbents, {int((~df.ok.astype(bool)).sum())} failed, {time.time() - t_start:.0f} s -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
