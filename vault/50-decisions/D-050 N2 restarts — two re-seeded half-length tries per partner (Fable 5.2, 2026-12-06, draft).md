# D-050 N2 restarts — a partner's sub-MIP runs as two re-seeded half-length tries (Fable 5.2, 2026-12-06, development)

**Status:** decided by Fable 5.2 under Berk's delegation, after Berk chose option 1 ("strengthen the EA's partners",
2026-12-06: "1"); supersedes D-048 phase C's kill for this line only; open to a superseding decision on evidence.

**Change (one).** `repair.submip_n2_slices`, late default 1; the arm uses 2. Inside the worker, an N2 request runs try 1
for T/2; if it returns no point, try 2 runs T/2 with seed + 500,000 (new padding block, new HiGHS seed), same partner
and share. Try 2 is skipped when try 1 proved Infeasible on an unpadded F. N2's budget stays T (N1, N3, N4 lose
nothing). The Planner carries the field, so arm 3 runs the same policy (`submip_only.py --n2-slices 2`).

**Why.** nag's failures are the solver's tail, not the partner: every run drew an n_diff 84–85 partner; of 7 distinct
solves, 1 gave 1,200 within 10 s and 2 within 20 s. CPU probe (F = a known 1,200 point's difference set padded to 701
free, 9 seeds): 4 solve in 4–9 s, none more by 20 s, two at 27 / 41 s. A longer T is closed by the clock (good
partners are born at 85–126 s). Ranking by V or n_diff has no signal on snake; difference-seeded padding covered less
than random padding in a proxy probe.

**Runs (one window, 12 × 180 s, A5, base `frozen-v2-f1-b3-r5-cold-smip`).** nag new arm s3002/s3003 × offsets 3, 4, 5
(6); nag control (slices 1) s3002-o3, s3003-o3 (2, read with 2026-12-05's 3 of 6); fastxgemm new arm s3002-o0,
s3003-o0, control s3002-o0 (3); snake new arm s3002-o0 (1). CPU outside the window: arm 3 with slices 2 on nag,
offsets 1–6.

**Sample first.** Toy tests; arm 3 on nag offsets 1–2; in the window nag s3002-o3 alone first, its `submip` events read
(try list present, worker alive) before the other 11.

**Mechanism measure.** Per try on partners with n_diff ≤ 150: status, seconds, point; points from try 2;
`partner_info` gains the difference indices (CPU replay).

**Rules (before the runs).**
- **Keep:** point rate per try ≥ 30 % over ≥ 10 tries, ≥ 2 points from try 2, nag ≤ 1,247 in ≥ 4 of 6 new-arm cells
  through EA-operator partners, arm 3 ≤ 1 of 6, fastxgemm ≤ 23,090 with generations ≥ 0.8 × its control, snake ≤ 58.
- **Kill:** rate < 20 %, or no try-2 point, or nag ≤ 2 of 6, or arm 3 ≥ 2 of 6 (then it is an LNS gain).
- **Between:** replay the logged partners on CPU, 20 seeds each, and decide on that rate.
- A keep is a development reading, not a statement of the aim.

**Predictions.** nag cells 2 of 6 at the engine's rate, 4–5 at the probe's; keep 35 %, kill 35 %.

**Notes.** o0 at both seeds is one 19.1 s solve that halving loses (known cost). N4 costs 40–60 s per nag run for 0
points and instant "Infeasible" replies cost a generation tick (8–10 s) — both would help arm 3 equally; out of scope.

## Result (2026-12-06 21:0x, Claude Code)
Window: nag ≤ 1,247 in 3 of 6 (between); per-try rate 48 % overall, 3 try-2 points, arm 3 0 of 6, fastxgemm 9,084 /
22,087 (gens ok), snake 44. Between-step replay of the logged nag partners: 18.9 % per 10 s try (34 / 180) → **KILL**
by this record's thresholds (< 20 %). The EA-made partner is reproducible per seed and the only route to 1,200; its
yield is the solver's, not the feed's. Numbers: Development log, "D-050 N2 restarts — window".
- **Share grid (21:0x):** no share reaches 40 % per try (best 25 %, at the 0.506 the runs used) → the partner-feed
  line stops (Fable 5.2's rule, written before the grid). EA share on nag: real (arm 2 6 of 12 cells via EA partners,
  arm 3 0 of 12; cuOpt partners proven empty) but about a coin flip per run. An LNS-beside-cuOpt line is Berk's call.
