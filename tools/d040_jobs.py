"""D-040: write jobs/d040-a6.jsonl — cuOpt alone (A6, A725 cores 1-3, 3 threads) on three stage-1 instances, itx1, 600 s,
seed 2000, cuOpt 26.10, split dev, set d040-a6. Instance paths are taken from jobs/itx-t1-stage1.jsonl."""
from __future__ import annotations

import json
import sys

from itrea import paths
from itrea.experiments import make_jobs as mj

NAMES = ("supportcase19", "neos-3216931-puriri", "dws008-01")


def main() -> int:
    src = {j["name"]: j["instance"] for j in map(json.loads, (paths.ROOT / "jobs" / "itx-t1-stage1.jsonl").read_text().splitlines()) if j}
    jobs = [mj.job(src[n], "d040-a6", "A6", 2000, 600.0, name=n, stratum="d040", split="dev",
                   block=f"{n}__s2000__d040-a6", variant="d040", harness="itx1", cuopt="26.10", priority=k)
            for k, n in enumerate(NAMES)]
    mj.write_jobs(jobs, paths.ROOT / "jobs" / "d040-a6.jsonl")
    print(f"{len(jobs)} jobs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
