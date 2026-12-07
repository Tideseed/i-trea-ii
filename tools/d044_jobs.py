"""D-044 (Fable 5.2 review, 2026-11-30): write jobs/d044-a.jsonl and jobs/d044-b.jsonl.

Step A (speed, measurement only): A5 (I-TREA II alone on the GPU, no exchange) frozen-v2 x {nag, fastxgemm, cdma} x
seed 3002 x 120 s. Step B (relay precondition): A5 + `seeding.warm_start` (cuOpt alone's best CHECKED incumbent at
t <= 120 s of the same seed's d042-s1b run, clipped; datasets/d044_warm/<name>__s<seed>.sol.json.gz) x {frozen-v2,
frozen-v2-shallow} x {fastxgemm, nag, cdma, snake, pb-grow22} x seeds {3002, 3003} x 180 s. Split dev, harness itx1,
cuOpt 26.10 (unused by A5). Priority = list order.
"""
from __future__ import annotations

import sys

from itrea import paths
from itrea.experiments import make_jobs as mj

INST = "data/miplib-collection/inst/{}.mps.gz"
A_NAMES = ("nag", "fastxgemm-n3r23s5t6", "cdma")
B_NAMES = ("fastxgemm-n3r23s5t6", "nag", "cdma", "neos-4335793-snake", "pb-grow22")
CONFIGS = (("configs/frozen-v2.yaml", "d044"), ("configs/frozen-v2-shallow.yaml", "d044s"))


def main() -> int:
    a = [mj.job(INST.format(n), "d044-a", "A5", 3002, 120.0, name=n, config="configs/frozen-v2.yaml",
                stratum="d044", split="dev", block=f"{n}__s3002__d044-a", variant="d044", harness="itx1",
                cuopt="26.10", priority=k) for k, n in enumerate(A_NAMES)]
    b, k = [], 0
    for seed in (3002, 3003):
        for n in B_NAMES:
            for cfg, var in CONFIGS:
                b.append(mj.job(INST.format(n), "d044-b", "A5", seed, 180.0, name=n, config=cfg,
                                overrides={"seeding.warm_start": f"datasets/d044_warm/{n}__s{seed}.sol.json.gz"},
                                stratum="d044", split="dev", block=f"{n}__{var}__s{seed}__d044-b", variant=var,
                                harness="itx1", cuopt="26.10", priority=k))
                k += 1
    # D-044 addendum (Fable 5.2, 2026-12-01): SCIP rider (A3 = SCIP <-> EA, EA warm-started; the EA's first post hands
    # the warm row to SCIP) and lever (a) (A5 warm, cutoff row off: configs/frozen-v2-nocut.yaml), 180 s each
    c, k = [], 0
    for seed in (3002, 3003):
        for n in ("nag", "neos-4335793-snake", "pb-grow22"):
            c.append(mj.job(INST.format(n), "d044-c", "A3", seed, 180.0, name=n, config="configs/frozen-v2.yaml",
                            overrides={"seeding.warm_start": f"datasets/d044_warm/{n}__s{seed}.sol.json.gz"},
                            stratum="d044", split="dev", block=f"{n}__a3__s{seed}__d044-c", variant="d044", harness="itx1",
                            cuopt="26.10", priority=k))
            k += 1
        for n in B_NAMES:
            c.append(mj.job(INST.format(n), "d044-c", "A5", seed, 180.0, name=n, config="configs/frozen-v2-nocut.yaml",
                            overrides={"seeding.warm_start": f"datasets/d044_warm/{n}__s{seed}.sol.json.gz"},
                            stratum="d044", split="dev", block=f"{n}__nocut__s{seed}__d044-c", variant="d044n",
                            harness="itx1", cuopt="26.10", priority=k))
            k += 1
    mj.write_jobs(c, paths.ROOT / "jobs" / "d044-c.jsonl")
    mj.write_jobs(a, paths.ROOT / "jobs" / "d044-a.jsonl")
    mj.write_jobs(b, paths.ROOT / "jobs" / "d044-b.jsonl")
    print(f"{len(a)} + {len(b)} jobs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
