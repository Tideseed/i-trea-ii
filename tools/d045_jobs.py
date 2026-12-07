"""D-045 F1 + F5 (Berk 2026-12-01 "yes"): A5 + warm start with ALL distinct checked cuOpt incumbents at t <= 120 s of the
same seed's d042-s1b run (datasets/d045_warm) x configs/frozen-v2-f1.yaml (Rank 1 = ceil(y*P), twins kept) x the five
D-044 instances x seeds {3002, 3003} x 180 s -> jobs/d045-a.jsonl."""
from __future__ import annotations

import sys

from itrea import paths
from itrea.experiments import make_jobs as mj

NAMES = ("fastxgemm-n3r23s5t6", "nag", "cdma", "neos-4335793-snake", "pb-grow22")


def main() -> int:
    jobs, k = [], 0
    for seed in (3002, 3003):
        for n in NAMES:
            jobs.append(mj.job(f"data/miplib-collection/inst/{n}.mps.gz", "d045-a", "A5", seed, 180.0, name=n,
                               config="configs/frozen-v2-f1.yaml",
                               overrides={"seeding.warm_start": f"datasets/d045_warm/{n}__s{seed}.sol.json.gz"},
                               stratum="d045", split="dev", block=f"{n}__s{seed}__d045-a", variant="d045f1",
                               harness="itx1", cuopt="26.10", priority=k))
            k += 1
    mj.write_jobs(jobs, paths.ROOT / "jobs" / "d045-a.jsonl")
    print(len(jobs), "jobs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
