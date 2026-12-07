# D-049 Profile screen — instances shaped like fastxgemm and hgms30 (draft, 2026-12-05)

**Status:** development, decided by Claude under Berk's 12-05 go-ahead ("you may continue until monday"); option 2 beside
D-048 phase B. Same stages and rule as D-047 (stage 1 hard + stalled at 120 s; stage 2 cuOpt alone 300 s vs I-TREA II
180 s warm-started at t ≤ 120 s, 2 seeds; win > 1 % vs same-seed cuOpt alone; PASS ≥ 3 instances from ≥ 3 groups at both
seeds), with the current D-048 baseline `configs/frozen-v2-f1-b3-r5-cold.yaml` and the warm cap of 256 rows.
**Selection (fixed, `datasets/d049_selected.json`):** MIPLIB 2017 hard / open on disk, never run here, continuous ≥ 20 ×
integers, ≤ 3,000 integers, ≤ 1.5 M nonzeros (the profile of fastxgemm and hgms30): neos-4321076-ruwer, snp-06-004-052,
snp-10-004-052 (supply network planning), neos-2978205-isar, germany50-UUM (network design), neos-3372571-onahau, van,
neos-4290317-perth, neos-1420546, supportcase35, neos-848198 (11). Tools `tools/d049.py`, `tools/d049_cap256.py`.

## Result (2026-12-05, chain itrea-chain-1205c, 16:25–17:23; added 19:3x)
**FAIL** by the record's rule. Stage 1 (11 × cuOpt alone 120 s): kept 1, neos-4321076-ruwer (gap 0.156); moving: the
snp pair (gaps 0.85 / 0.76); easy 7; few incumbents: supportcase35. Stage 2 on ruwer: cuOpt alone 300 s 2,219.2 /
2,233.2 vs I-TREA II 2,448.6 / 2,271.0 — no win at either seed. Beside: the snp pair is the only far-from-best family
found; the stall rule drops it at 120 s. Numbers: Development log, "D-049 profile screen".
