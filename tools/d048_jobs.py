"""D-048 S6 screen (Fable 5.2): A5 + config + existing warm file, 180 s, six instances (fastxgemm-n3r23s5t6 s3002,
hgms30 s3002, stockholm s3003, minutedispatchstrategy s3002, bts4-cta s3002, nag s3002). Arms: base twice (noise band),
R1 (lp_decode_gate none), R2 (row_scan_cap 4096) -> jobs/d048-s6.jsonl."""
from __future__ import annotations

from itrea import paths
from itrea.experiments import make_jobs as mj

S6 = (("fastxgemm-n3r23s5t6", 3002, "datasets/d045_warm"), ("hgms30", 3002, "datasets/d047_warm"),
      ("stockholm", 3003, "datasets/d047_warm"), ("minutedispatchstrategy", 3002, "datasets/d047_warm"),
      ("bts4-cta", 3002, "datasets/d047_warm"), ("nag", 3002, "datasets/d045_warm"))
ARMS = (("base", "configs/frozen-v2-f1.yaml"), ("base2", "configs/frozen-v2-f1.yaml"),
        ("r1", "configs/frozen-v2-f1-r1.yaml"), ("r2", "configs/frozen-v2-f1-r2.yaml"))

jobs, k = [], 0
for arm, cfg in ARMS:
    for n, s, wd in S6:
        jobs.append(mj.job(f"data/miplib-collection/inst/{n}.mps.gz", "d048-s6", "A5", s, 180.0, name=n, config=cfg,
                           overrides={"seeding.warm_start": f"{wd}/{n}__s{s}.sol.json.gz"}, stratum="d048", split="dev",
                           block=f"{n}__{arm}__s{s}__d048-s6", variant=f"d048{arm}", harness="itx1", cuopt="26.10",
                           priority=k))
        k += 1
mj.write_jobs(jobs, paths.ROOT / "jobs" / "d048-s6.jsonl")
print(len(jobs), "jobs")
