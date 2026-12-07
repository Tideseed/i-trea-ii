"""D-042 stage 1a: write jobs/d042-s1a.jsonl — cuOpt alone (A6F, 5 threads on F), itx1, 120 s, seed 3001, cuOpt 26.10,
split dev, set d042-s1a, on 20 MIPLIB hard / open instances drawn in D-042 § Today (default_rng(20261125), one per group)
and 4 PGLib-UC FERC cases. Priority = list order."""
from __future__ import annotations

import sys

from itrea import paths
from itrea.experiments import make_jobs as mj

MIPLIB = ("polygonpack5-15", "fastxgemm-n3r23s5t6", "ns2124243", "nag", "xmas10-2", "gmut-76-50", "sct1",
          "milo-v12-6-r1-75-1", "cdma", "ger50-17-trans-pop-3t", "pb-grow22", "gasprod1-1",
          "bppc6-02", "tbfp-bigm", "neos-3209462-rhin", "gmut-75-50", "neos-4335793-snake", "adult-regularized",
          "amaze22012-07-04i", "neos-3237086-abava")
UC = ("ferc__2015-09-01_hw", "ferc__2015-06-01_lw", "ferc__2015-01-01_hw", "ferc__2015-11-02_lw")
SET, SEED, T = "d042-s1a", 3001, 120.0


def main() -> int:
    src = [(n, f"data/miplib-collection/inst/{n}.mps.gz") for n in MIPLIB] + [(n, f"data/pglib_uc/mps/{n}.mps.gz") for n in UC]
    jobs = [mj.job(p, SET, "A6F", SEED, T, name=n, stratum="d042", split="dev", block=f"{n}__s{SEED}__{SET}",
                   variant="d042", harness="itx1", cuopt="26.10", priority=k) for k, (n, p) in enumerate(src)]
    mj.write_jobs(jobs, paths.ROOT / "jobs" / f"{SET}.jsonl")
    print(f"{len(jobs)} jobs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
