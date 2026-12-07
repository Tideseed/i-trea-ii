# D-046 Confirm and separate the fastxgemm effect (draft, 2026-12-01)

**Status:** decided by Fable 5.2 under Berk's delegation ("yes", 2026-12-01 evening); development. Full reasoning: D-045
§ "Next step (Fable 5.2, 2026-12-01 evening)". Analysis scripts copied to `tools/d045n/`.

## Runs (`tools/d046.py`; chain `logs/chain-1202a.sh`, 2026-12-02 07:30)
- Phase 1 (`jobs/d046-1.jsonl`, 8): cuOpt alone A6F 300 s on fastxgemm-n3r23s5t6 seeds 3004 / 3005 and on the siblings
  fastxgemm-n3r21s3t6, fastxgemm-n3r22s4t6 at seeds 3002 / 3003; F1-only arm (A5 + frozen-v2-f1, one-row warm start from
  `datasets/d044_warm`) on n3r23s5t6 seeds 3002 / 3003, 180 s.
- Between: check phase 1 (`tools/d042_fastcheck.py`), build `datasets/d046_warm` (all distinct checked cuOpt incumbents at
  t ≤ 120 s of each phase-1 A6F run).
- Phase 2 (`jobs/d046-2.jsonl`, 6): A5 + frozen-v2-f1 + those warm files, 180 s, same (instance, seed) pairs.

## Rule (fixed before the runs)
- Comparator: cuOpt alone's best checked value at 300 s for the same (instance, seed) — for n3r23s5t6 new seeds the D-044
  comparator stays the bar where stricter (42,084); win = > 1 % better. A sibling counts only if hard for cuOpt and
  stalled in its own phase-1 run (gap ≥ 10 % to the best known: n3r21s3t6 2,147, n3r22s4t6 1,150; little change 120 → 300 s).
- **PASS:** n3r23s5t6 wins at both new seeds AND at least one sibling wins at both seeds → gates a wider screen only.
  **CONFIRMED-NARROW:** only n3r23s5t6 wins at both. **FAIL:** n3r23s5t6 loses at either new seed → the relay line closes.
- Mechanism: warm rows loaded, Rank 1 = 26 by generation 10, at least one material better child (> 1e-6 relative).
- F1-only arm: reported beside (separates F1 from F5 on n3r23s5t6), not part of the PASS.

**Result (2026-12-02 10:4x): PASS** — 6 / 6 wins (Development log § "D-046"). Next: the wider screen this gates.

## Result (added 2026-12-07)
**PASS: 8 of 8 pairs, 21–71 % below cuOpt alone's stalled value (development).** Numbers and dates: [[Development log]] § "D-046 …". Search line closed by [[D-051 Search line stops — checkpoint 2026-12-07]].
