# D-045 Three-rank implementation review (Fable 5.2, 2026-12-01, draft)

**Status:** draft review, read-only (no runs, no GPU, no code or config edits). Reviewer: Claude Code (Anthropic Claude
Fable 5.2). Development (D-010); aim D-043. Nothing here is a result about I-TREA II's performance: every number is a
count read from existing traces, and every "expected" is a prediction to be tested.

Berk, 2026-12-01 (verbatim): "I-TREA-II sounds like sabotaged. It shall have three populations. Infeasible but better
than the best feasible solution, feasible good solutions that are protected and other discardable solutions" → "have
fable 5.2 review the three-rank implementation".

## Verdict

1. **The observation is confirmed, with three corrections.** On nag, neos-4335793-snake, pb-grow22 and
   fastxgemm-n3r23s5t6, Rank 1 = 1 (2 at most) and one feasible member in almost every logged generation, in A5
   (d044-b) and in A9 (d042-s3b). Rank 0 = 25 except on fastxgemm (12–25). Rank 2 ≈ 200–230 holds on snake, nag and
   fastxgemm only: it is 0 on pb-grow22 (population 26 of 256) and 2–4 on cdma with deep repair. cdma with shallow
   repair is the exception for Rank 1: feasible children are plentiful there and Rank 1 = 26.
2. **No sabotage in the sense of a later regression.** Every rule that produces this is in the first commit
   (`f2450ec`, 2026-10-06) and is documented (D-004, the 2026-10-05 design critique, `ranks.py` docstring). The code
   does what the design notes say.
3. **But the design, as configured, cannot produce the three populations Berk states on hard instances.** What runs
   is: one protected point (Rank 1), 25 far-infeasible points (Rank 0), and a Rank 2 that is replaced completely every
   generation. Rank 1 is "the best y % of the feasible *present in one generation*" (the 2026-10-05 brief, read
   literally), not "a population of protected good feasible solutions" (the 2026-12-01 statement). With ≤ 10 feasible
   candidates in a generation that is exactly one member.
4. **The cutoff row is one of four causes, and not sufficient alone.** Removing it (d044-c) will not fill Rank 1 on
   nag or snake; the Rank 1 size rule and the twin rule bind independently. Predictions for d044-c are in § 5.

## 1. Does the code implement the three populations as stated?

| Berk 2026-12-01 | code / frozen-v2 | source | match |
|---|---|---|---|
| infeasible but better than the best feasible | Rank 0: infeasible, key < inc − 1e-9·max(1, \|inc\|), at most ⌊0.1·P⌋ = 25; no limit on violation; over quota → Pareto (key, V) + nearest thinning | brief 2026-10-05, D-004, `f2450ec` | yes in definition; contents are far from feasible (§ 3) |
| feasible good solutions that are protected | Rank 1 = best ⌈y · min(#feasible candidates, P)⌉, `elite_basis: feasible`; equal-key twins excluded (`rank1_twins: drop`) | brief ("Best y% of feasible"), D-004 (mapping table: Rank 1 and twins rows), `f2450ec`; D-016 (2026-10-09) kept it | **no**: 1 member until ≥ 11 distinct-key feasible candidates (the member + 10 others) exist in one generation |
| other discardable solutions | Rank 2, `rank2_replacement: generational`: only this generation's new candidates; the old Rank 2 dies. Over-quota infeasible-better candidates are eliminated, not Rank 2 | design critique 2026-10-05 (D-004 mapping table, Rank 2 row), `f2450ec` | partly: on pb-grow22 Rank 2 is empty (population = 26 of 256) |

Where the population was lost: in part I (the thesis, as `ranks.py` and D-004 describe it) Rank 1 was the feasible
non-dominated *front* of a multi-objective problem — a set. With one objective that front is a single point, and the
brief's "best y % of the feasible" replaced it. The deviation is therefore from Berk's 2026-12-01 statement, not from
the 2026-10-05 brief, which the code follows to the letter.

Deviations that matter, each with its origin:

- **D1 — Rank 1 size is relative to the feasible count of one candidate set.** `ranks.py`: `basis = min(F.size, P)`,
  `n1 = max(1, ceil(y·basis), n_keep)`. 1–10 feasible → 1 slot. A feasible child that is not the best enters Rank 2,
  and one generation later it is an old Rank 2 member and dies (generational). So feasible solutions never accumulate:
  Rank 1 = 1 is a fixed point unless ≥ 11 feasible candidates arrive in the same generation. Origin: the brief's
  wording, D-004, `f2450ec`. D-016's size-only arm (`elite_basis: population`, "tp1") was not adopted on 2026-10-09
  (−0.000 [−0.044, +0.049]) — on the development set, in A3, with the cutoff on; it says nothing about these instances.
- **D2 — twins leave Rank 1** (`rank1_twins: drop`, D-004 row 22, `f2450ec`). Identical vectors are already removed
  by the duplicate hash, so this rule removes *different* solutions with an equal objective. On plateau instances
  that is all the feasible material there is (snake, § 2). (D-004 row "Rank 1 twins".)
- **D3 — cutoff row armed for every repair** (`repair.objective_mode: cutoff_row`, the `RepairCfg` default since
  `f2450ec`; `frozen-v2.yaml` does not set it and inherits it). It is armed for immigrants too (`_admit` → `_repair`).
  The config check `repair_clock.enabled needs … objective_mode cutoff_row` (D-012, `7ed755c`, 2026-10-06) locks it in:
  frozen-v2 enables the clock, so the cutoff cannot be changed without also turning the clock off (as
  `frozen-v2-nocut.yaml` had to, together with the depth: three variables at once).
- **D4 — over-quota Rank 0 candidates are eliminated** (critique; the brief's "maximum x %"). With D3 almost every
  child is an infeasible-better candidate, so most of each generation's repair work is discarded (§ 2, § 3).
- **D5 — the frontier does not feed back** (`frontier.reinject: 0.0`): the one archive of distinct feasible
  solutions is write-only. It holds 1–13 rows in these runs.

Not deviations from the documents: the tournament order (Rank 1 < Rank 0 < Rank 2), the feasibility phase, the
float64 re-check, and the rule that an injected solver / cuOpt row is not the EA's own find (that rule only affects
credit counters, the repair-clock phase and back-off; an injected row is a normal Rank 1 candidate).

## 2. Is "Rank 1 = 1" explained by the cutoff row alone? No.

Counts from `ea.genealogy.npz`, `ea.summary.json` and `rclock.calls` (d044-b: A5 + warm start, 180 s; "s" = shallow
repair; d042-s3b: A9, 300 s). "Feasible entrants" = feasible, non-duplicate candidates that entered the population
(a feasible child always survives its first generation, so this is close to all feasible children produced).

| run (seed 3002 unless noted) | repairs | FJ finished feasible | feasible entrants | of them not better than inc | equal-key twins of inc | generations with ≥ 11 new feasible entrants | Rank 1 (median) |
|---|---|---|---|---|---|---|---|
| snake A5 shallow | 366,997 | 0 | 164 | 163 | 163 | 0 of 1,205 | 1 |
| snake A5 shallow s3003 | 362,106 | 0 | 149 | 148 | 148 | 0 | 1 |
| nag A5 shallow | 28,854 | 0 | 37 | 28 | 21 | 0 of 107 | 1 |
| nag A5 shallow s3003 | 28,066 | 0 | 73 | 51 | 16 | 0 | 1 |
| fastxgemm A5 | 3,847 | 23 | 33 | 25 | 0 | 1 of 15 | 2 |
| pb-grow22 A5 shallow | 409,663 | 127 (all before the cutoff, all the same vector) | 1 | 0 | 0 | 0 of 843 | 1 |
| cdma A5 shallow | 100,080 | 0 | 38,756 | 38,717 | 2 | most (s3003: 222 of 300) | 26 |
| snake A9 | 197,231 | 0 | 85 (49 from cuOpt) | 36 | 35 | 0 of 632 | 1 |

Causes, ranked by how much of "Rank 1 = 1" each explains:

1. **D1 + generational Rank 2 (size rule).** Feasible-but-not-better solutions *do* arrive under the cutoff (feasible
   on the real rows, stalled on the cutoff row): 0.1–2 per generation on snake, nag and fastxgemm. None is kept,
   because fewer than 11 arrive together. In A9 on snake cuOpt delivered 49 (s3003: 54) successive incumbents; Rank 1
   held one of them at any time and the others died one generation after being superseded. Where ≥ 11 arrive per
   generation (cdma shallow) Rank 1 fills to 26 with the same code. Binding cause per instance: snake = size rule
   and twin rule; nag and fastxgemm = size rule; pb-grow22 = no feasible supply at all (cause 3); cdma deep = supply.
2. **D2 (twin rule).** On snake 311 of 313 feasible entrants (two seeds, shallow) have exactly the incumbent's key:
   distinct solutions on an objective plateau. They are barred from Rank 1 whatever its size. On nag 16–21 per run.
3. **D3 (cutoff row) — supply.** It decides how many feasible children exist at all. pb-grow22's initial repair (no
   cutoff yet) ended feasible on 127 of 256 lanes, but all 127 are one vector — the trivial solution with value 0,
   which is also the warm start (1 feasible entrant, the rest removed as duplicates). With the cutoff armed: 0 of
   ≈ 409,000 lanes and 0 feasible entrants. So without the cutoff FJ reaches the trivial point there, not a population.
   fastxgemm: 10 of 256 unarmed (3.9 %), 13 of 3,584 armed children (0.4 %). But on nag, snake and cdma FJ does
   not reach feasibility **without** the cutoff either: from-scratch A5 runs (d044-a, no incumbent, cutoff never armed)
   ended feasible on 0 of 10,784 lanes (nag) and 0 of 3,690 (cdma); snake's unarmed initial repair 0 of 358; xmas10-2
   0 of ≈ 518,000. There the only feasible children are near neighbours of a feasible parent.
4. **Rank 1 is starved as a parent because it is one member.** Share of children with a Rank 1 parent: 1.2–2.8 %.
   Share of those children that are feasible: 4–32 % (snake 4–5 %, nag 7–9 %, fastxgemm 14–32 %), against 0.07–0.8 % with
   a Rank 0 parent and 0.01–0.5 % for Rank 2 × Rank 2. (Survivor-only denominators: eliminated over-quota children are
   not in the genealogy, so all three rates are biased upwards; the order of magnitude between them is not in doubt.)
   About half or more of the feasible children (45–91 % per run) come from the 2 % of matings that involve the single protected member.
   They are not only single mutations: 15–64 % are mutation-only, the rest crossover children, and all were moved by
   repair. How far they lie from the incumbent is not in the traces (no distance is logged for non-Rank-1 members).

Not causes: the ratchet (it only ever keeps members), survival order, `rank1_mode` (default `top`; `clearing` with
cuOpt's k = 10 for ≥ 1,000 integers would *reject* near-incumbent neighbours), stagnation immigrants (they replace
Rank 2 only), and the solver / cuOpt-row rule (credit only). Side finding on nag: the EA's 8–21 "own incumbents" per
shallow run each gain ≈ 1.2e-9 relative (1,260 → 1,259.99999; total 9e-9 to 3e-8): a child just under
`imp_tol` but above the cutoff side counts as an improvement, replaces the Rank 1 member and resets the stagnation
counter. It is tolerance noise, not search progress.

## 3. Does Rank 0 work as designed?

- **Definition: yes.** "Better" = key below the incumbent (population's best feasible or the solver's) by `imp_tol`.
  The quota is always full (25) because D3 turns most children into candidates: 57–118 candidates per generation on
  snake and nag, 281 on pb-grow22 (every child and every immigrant), of which about 30–256 are eliminated over quota.
- **Contents: far from feasible.** No rule limits violation, and nearest-thinning over the (key, V) front keeps the
  extremes. Rank 0 parents' V (l2-scaled): median 11.7 on snake (keys −180 to 66 against an incumbent of 67), 9.4 on
  nag (keys 0 to 1,260 against 1,260), 3.2 on pb-grow22 (keys −490,100 to −1 against 0). The bound rule
  (`rank0_bound_demote`) needs a solver bound: A5 has none, and in the last gen event of the two A9 runs checked (snake, nag) it demoted 0.
- **Repair: Rank 0 members are never repaired again.** Only new children and immigrants pass through `_repair`. A
  Rank 0 member turns feasible only through a child; that happens for 0.07–0.8 % of the children it parents. LP decode
  is the one path that works on existing infeasible members (nag shallow: 373 solved, 3 entered, 0 incumbents).
- **It does contribute where gains are real.** Children that set a new incumbent and had a Rank 0 parent: fastxgemm
  A5 2 of 6, 5 of 14, 4 of 13, 1 of 14; fastxgemm A9 5 of 23, 8 of 24; cdma shallow 4 of 38, 6 of 81 (Rank 1 parent:
  3, 8, 9, 11; 13, 18; 37, 73). That is roughly Rank 0's share of all matings (15–33 %), so no enrichment is visible,
  but Rank 0 × Rank 1 matings do produce incumbents. snake and pb-grow22: no own incumbent at all; nag: only the
  1e-9 steps of § 2.
- **Side effect: the population collapses.** pb-grow22: population = 26 (25 + 1), Rank 2 = 0, shortfall 230 every
  generation; 193,823 immigrant lanes were repaired (47 % of all repair work) and 0 admitted, because the armed
  cutoff makes each one an over-quota candidate. cdma shallow: 17,136 immigrants repaired, 0 admitted.

So Rank 0 exists, is selected as documented and takes part in incumbent-making matings on fastxgemm and cdma. Its
conversion per child is low, it is filled by the cutoff row rather than by search, and what it keeps are the (key, V)
extremes.

## 4. Fixes, ranked by expected effect on filling Rank 1 with distinct good feasible solutions

None edits `configs/frozen-v2.yaml` (registered under prereg-v2; hash `835c7c5a249c`). Config-only fixes go into new
development files and get their own hashes. A code fix that adds a field must put it in `_LATE_DEFAULTS` with the
current behaviour as default, so every recorded hash stays; changing an existing default would change frozen-v2's
hash and is not proposed.

| # | fix | kind | what it changes | one-line test | frozen-v2 hash |
|---|---|---|---|---|---|
| F1 | Rank 1 as a population, two arms so each is one variable: **F1a** `ranks.elite_basis: population`; **F1b** F1a + `ranks.rank1_twins: keep` (new development configs = frozen-v2 + these). It supersedes D-016's "tp1" reading and needs its own decision record before any run | config | Rank 1 = up to ⌈y·P⌉ = 26 best feasible with distinct vectors (F1b: plateau solutions included); the ratchet keeps each until 26 better ones exist. Works with the cutoff and the clock on. Removes causes 1, 4 and (F1b) 2. It is the **container**; it adds no new material by itself | unit: 3 distinct feasible candidates with equal key, P = 256 → n1 = 3 under F1b (today 1). Run: snake and nag shallow, at the last gen event `n1 ≥ 10` **and** `r1_dmed` ≥ cuOpt's k (10 integer variables at ≥ 1,000 integers) — n1 alone would pass on 26 near-copies of the incumbent | unchanged (new files) |
| F2 | Cutoff for a share of the lanes only: a third strategy gene `strategy.cutoff: [true, false]`; the host splits the batch and calls FJ twice, toggling `set_cutoff` (no kernel edit). With it, relax the config check so the repair clock reads gains from the evaluated key | code, late default | half the children are repaired to plain feasibility (feasible-not-better supply), half keep the push below the incumbent; the self-adaptive strategy shifts the share. Addresses cause 3 without three variables at once | fastxgemm warm: distinct (non-duplicate) feasible entrants per generation ≥ 3× the armed-only run's; `rclock` still logs gains. pb-grow22 is not a test: unarmed FJ returns the one trivial vector there | unchanged if late default |
| F3 | Do not arm the cutoff for immigrants (`_admit`), or stop repairing immigrants that can only be dropped | code, small | ends the 47 % (pb-grow22) and 17 % (cdma) of repair lanes spent on immigrants that are never admitted; Rank 2 holds real rejects again | pb-grow22: `immigrants_admitted > 0`, population = P | unchanged if late default |
| F4 | `ranks.rank0_select: violation` (exists) | config | Rank 0 keeps the 25 least-violated infeasible-better points instead of the (key, V) extremes | median V of Rank 0 parents falls ≥ 10×; feasible share of Rank-0-parent children exceeds Rank 2 × Rank 2's by ≥ 5× | unchanged (new file) |
| F5 | Feed distinct feasible material in: warm start / injection of all of cuOpt's distinct checked incumbents (D-044 lever b; snake A9: 49–54 arrived), and `frontier.reinject > 0` | config / small code | the **source** of distinct good solutions for F1's container on instances where the EA's own repair yields none (snake, nag, pb-grow22). Useless before F1: today Rank 1 keeps one of them and the rest die in one generation | Rank 1 holds ≥ 10 cuOpt-origin rows 5 generations after injection | unchanged |
| F6 | `ranks.imp_tol: 1e-6` in the development config | config | stops the 1e-9 "improvements" on nag from counting as incumbents and resetting stagnation | nag shallow: own incumbents with relative gain < 1e-6 = 0 | unchanged (new file) |

Order: F1a, then F1b (config only, no GPU code), with F5's cuOpt rows as the first source to test the container
with; F2 + F3 next (they need the cold-cache test because the repair path changes); F4 and F6 after. Each needs its
decision record with mechanism check and outcome rule before the runs (one variable per change). `rank1_mode: clearing` is not proposed first: with `rank1_min_diff: 0`
its k = 10 rejects the near-incumbent neighbours that are the only material on snake and nag; with k = 1 it equals F1.

## 5. Predictions for d044-c (written before its results are read)

`frozen-v2-nocut` changes three things at once (cutoff off, clock off, depth 2,000 / 100), so it cannot isolate the
cutoff. Expected, from the counts above:

- **snake, nag:** feasible entrants per generation rise (children of the Rank 1 parent stay feasible more often) but
  stay below 11, and on snake they are equal-key twins → **Rank 1 stays 1** (2 at most). If so, the size and twin
  rules are confirmed as the binding causes there.
- **pb-grow22:** many lanes end feasible (50 % did unarmed), but at the one trivial vector: they are removed as
  duplicates, so `feas_share` stays near 1 / pop and **Rank 1 stays 1**. The population should no longer collapse to
  26, because children are no longer pushed below the incumbent.
- **fastxgemm:** about 10 feasible per generation → Rank 1 = 1–2. **cdma:** unchanged (already fills when shallow).
- A d044-c reading of "no cutoff did not help" would therefore not test Berk's three populations: F1 is the missing
  variable.

## Sources read

`AGENTS.md`; `vault/00-index/Home.md`, `Home — long form.md`, `Research question and spec.md`;
`vault/10-design/I-TREA II algorithm.md`; D-004, D-012, D-016, D-044 (with addendum); `src/itrea/ea/ranks.py`,
`engine.py` (`_step`, `_repair`, `_survive`, `_after_survival`, `_refresh_cutoff`, `_stagnation`, `_admit`,
`_update_incumbent`), `selection.py`, `elite.py`, `ls_fj_gpu.py` (`set_cutoff`, module docstring; the kernel's
handling of a cutoff-only violation is read from the docstring and the traces, not from the kernel source),
`ls_fj_cpu.py` (`cutoff_side`), `config.py` (`RankCfg`, `RepairCfg`, checks, `hash`); traces `traces/raw/d044-a`,
`d044-b` (20 runs), `d042-s3b` (12 runs). D-007 and D-013 were read only as summarised in `AGENTS.md` (claim and
aim; neither defines the ranks). The thesis itself was not opened. d044-c: one finished run was read by the summary
script (the SCIP rider `nag__A3@d044__s3002`, frozen-v2 with the cutoff on; its counts are not used above); no nocut
run was read and nothing there was touched. This file is untracked (not committed).

## Test of F1 + F5 (Berk 2026-12-01: "yes"; rule fixed before the runs)
- Config `configs/frozen-v2-f1.yaml` (hash 03a13941a88c): frozen-v2 + `ranks.elite_basis: population`,
  `ranks.rank1_twins: keep` (cutoff row and clock unchanged). F5: `seeding.warm_start` now takes a list; files
  `datasets/d045_warm/<name>__s<seed>.sol.json.gz` = all distinct checked cuOpt-alone incumbents at t ≤ 120 s of the same
  seed's d042-s1b run (fastxgemm 150 / 130, nag 11 / 12, cdma 3 / 4, snake 108 / 107, pb-grow22 1 / 1).
- Runs: A5 × 5 instances × {3002, 3003} × 180 s (`jobs/d045-a.jsonl`, 10 runs).
- **Mechanism (read first):** Rank 1 ≥ 10 in some generation on snake and nag at both seeds; else the container did not
  work and the outcome is not read as a test of the three populations.
- **Outcome:** D-044's bar and rule (comparators `datasets/d044_warm/comparators.json`; win = > 1 % better, pb-grow22 ≤
  −4,495; PASS = the same ≥ 3 of 5 win at both seeds with ≥ 2 outside cdma). Also reported: Rank 1 size, distinct Rank 1
  members, feasible count per generation.

**Result (2026-12-01 14:5x):** mechanism passed; 1 of 5 at both seeds (fastxgemm 23,084 / 33,084 vs 42,084) → KILL by D-044's rule. Development log § "D-045 F1 + F5".

## Next step (Fable 5.2, 2026-12-01 evening)

Read-only (no runs, no GPU, no code or config edits). Reviewer: Claude Code (Anthropic Claude Fable 5.2), under Berk's
delegation. Sources: the 10 runs of `traces/raw/d045-a` (`ea.events.jsonl`: `best`, `gen`, `rclock.calls`;
`ea.genealogy.npz`; `ea.summary.json`), `datasets/d045_a_checked.parquet`, the two deep fastxgemm runs of d044-b, the
cuOpt-alone streams of d042-s1a / s1b. Definitions: "lane" = one repaired child (`rclock.calls`, site `children`;
unbiased, every child is in it); "better" = evaluated feasible and below the incumbent of its generation by more
than `imp_tol` (1e-9 relative); "material" = by more than 1e-6 relative; "twin" = feasible, within 1e-6 relative of
the incumbent, not better. Feasible-child counts come from the genealogy (survivors only; a feasible child always
enters, so they are close to complete; infeasible counts are not). Seeds in the order 3002 / 3003. The analysis
scripts are in `/tmp/d045n/` (an.py, an2.py, an3.py), outside the repository and uncommitted.

### 1. Why fastxgemm moves and the other four do not

**The number that separates them: children that are feasible and better than the incumbent.**

| instance | generations | child lanes | better children (material) | feasible children | of them twins | Rank 1 at the end: median distance to its best, integer variables |
|---|---|---|---|---|---|---|
| fastxgemm-n3r23s5t6 | 41 / 31 | 10,496 / 7,680 | 627 (142) / 864 (74) | 983 / 1,011 | 107 / 76 | 0 / 6 of 414 |
| nag | 20 / 21 | 5,120 / 5,120 | 0 / 0 | 18 / 18 | 1 / 1 | 597 / 612 of 1,385 |
| neos-4335793-snake | 499 / 456 | 127,744 / 116,736 | 0 / 0 | 4,914 / 8,699 | 4,908 / 8,699 | 2 / 5 of 28,338 |
| cdma | 11 / 13 | 2,816 / 3,072 | 0 / 0 | 404 / 550 | 377 / 495 | 16 / 3 of 4,235 |
| pb-grow22 | 184 / 184 | 47,104 / 47,104 | 0 / 0 | 0 / 0 | — | — (Rank 1 = 1) |

On the four: **0 better children in 354,816 child lanes and 0 in about 130,000 immigrant lanes** (eight runs). No
rule about ranks, quotas or survival can act on a zero supply of improving points.

**fastxgemm — what made the incumbents.** 414 binaries, 19,980 continuous variables.
- LP decode on feasible Rank 1 members (binaries fixed, HiGHS re-solves the continuous part): 8 incumbents worth
  14,985 of the 23,027 gained at s3002 (65 %), 2 worth 4,012 of 14,000 at s3003 (29 %). In d044-b (Rank 1 = 1) it
  solved 39 / 42 LPs with 2 / 1 optimal and gained 0.26 in total; here 66 / 72 solved, 37 / 33 optimal.
- Children: 33 / 28 incumbent events, 8,042 / 9,988 of the gain, in steps of one objective unit of 1,000. Material
  child incumbents by parent ranks: s3002 Rank 2 × Rank 2 6, Rank 1 × Rank 2 6, Rank 1 × Rank 1 1, Rank 0 × Rank 2 1;
  s3003 Rank 1 × Rank 2 6, Rank 1 × Rank 1 4, Rank 2 × Rank 2 3. Rank 0 took part in 1 of 27. All better children:
  Rank 1 × Rank 1 151 / 164 (of 454 / 368 surviving children, 45–49 % of them feasible), Rank 1 × Rank 2 340 / 351, Rank 2 ×
  Rank 2 118 / 248, any Rank 0 parent 18 / 101.
- Agreement crossover is the operator that changed: feasible children carrying it 1 of 1,759 and 0 of 2,081 in d044-b,
  510 of 5,123 and 510 of 3,596 here (two feasible parents now exist to agree).
- The pedigree of the last material incumbent includes 99 of the 150 warm rows (s3002) and 60 of 130 (s3003). That
  shows what generation 0 was made of, not that the rows were needed: d044-b's pedigrees are as wide (83 / 114
  generation-0 rows). F1 and F5 were changed together; the one-row arm below separates them.
- It is not mainly "more generations": in generations 1–5, at the same repair depth as d044-b (level "none", 10 s
  per generation), the gain was 9 / 6 units; d044-b gained 2 / 5 units in its whole run (14 / 19 generations). The
  repair clock then left "none" (s3002: level 128 from generation 7, 1.3 s per generation), which added the generations.
- Repair can finish here: 194 / 90 child lanes ended FJ-feasible below the armed cutoff (1.8 % / 1.2 %); on the other
  four, 0 in every run. That, and a large continuous part for LP decode, is what the instance has and the others lack.
- Cost: generation 0 (the initial repair) took 34 s of the 180 s at both seeds. s3003 made its last material gain at
  108.6 s; s3002 at 164.9 s.

**The other four, each for its own reason.**
- **snake — a plateau.** 99.9 % / 100 % of the feasible children have exactly the incumbent's value (67 / 71). Rank 1
  started as cuOpt's 26 best rows (median distance 306 / 1,630 integer variables, values up to 37 % / 35 % above the
  best) and by generation 50–80 / 30–50 was 26 twins of the incumbent at 2–5 variables. Rank 0 does lead near: over the run 78 / 106
  kept infeasible points (cumulative, not held at once) are at or below the win value (≤ 60) with scaled violation
  < 0.01 (none below 7e-4), and
  3,179 / 3,961 children had such a parent; 421 / 454 of them were feasible, 0 better. LP decode: 956 / 964 solved,
  0 entered. The cutoff does not block feasible children here; the neighbourhood (4 mutated genes + FJ) does not
  leave the plateau.
- **nag — no usable feasible supply, and 20 generations.** 18 feasible children per run, all with a Rank 1 parent,
  17 of 18 worse than the incumbent by a median of 349 % / 284 %. Rank 1 reached 26 only at generation 17 / 18 of 20
  (cumulative feasible rows by birth: 11 / 12 at generation 0, 17 at generation 10) and is cuOpt's rows plus those poor children (worst member 5.6× / 5.1× the incumbent). The repair
  clock stayed at "none" for the whole run (8.4 s per generation): it only moves on gains. No near-feasible better
  point exists (violation < 0.01: 0).
- **cdma — twins and 11–13 generations.** 93 % / 90 % of the feasible children are twins; the population never fills
  (143 of 256; 1,824 / 1,778 immigrants repaired and dropped); Rank 1 full from generation 4 / 3 (cumulative feasible rows ≥ 26). What moved cdma
  before was generation count (d044-b shallow, s3003: −4.41e15 → −5.12e15 in 323 generations, Rank 1 already 26),
  not Rank 1.
- **pb-grow22 — the cutoff blocks everything, and nothing finishes.** One feasible vector (the trivial 0); every lane
  must end below 0 and none of 94,208 does; population 26; 42,549 immigrants per run repaired and dropped. Over the run Rank 0
  held 34 / 46 points (cumulative) at or below the win value (−4,495) with scaled violation < 0.01 (smallest 7.6e-4 /
  3.5e-4), down to −24,100; the 24 / 15 points below 1e-4 all have value −1. Surviving children of a better parent
  with violation < 0.01: 18 / 13; with violation < 1: 740 / 673; feasible: 0.
- On all four the median FJ lane ran 1,013–1,191 steps with `stall_steps` 1,000: the search stalls almost where it
  starts. Hypothesis, not tested: FJ changes one variable per step, and these points need a coordinated move of
  several variables.

### 2. The next step: confirm and separate the effect where it can act; no new change on the four

**Why not F2, F3, F4, F6 or a longer budget on the same five.** Each changes what is kept or how lanes are spent;
none creates a better feasible point. Evidence per fix: F2 (cutoff on a share of lanes) adds feasible-not-better
children, which snake and cdma already have by the thousand / hundred with 0 better, and unarmed FJ reaches no
feasible point on nag or cdma and one vector on pb-grow22 (§ 2 of this review). F3 refills pb-grow22 and cdma with
infeasible immigrants. F4 (Rank 0 by violation) keeps more near-feasible points: on snake they already parent
3,000–4,000 children per run with 0 better, and on pb-grow22 the least-violated ones have value −1. F6 is
bookkeeping. Budget: s3003 of fastxgemm had stalled for 71 s; snake ran 456–499 generations. **Prediction, written
before any run: any of them on the same 5 × 2 ends 1 of 5 again (fastxgemm), a KILL by D-044's rule.** I do not
propose spending a window on a predicted KILL.

**What that closes.** D-044's addendum set three levers and the rule "if (a)–(c) fail, the relay is closed": (a) no
cutoff failed (d044-c); (b) all of cuOpt's rows + the Rank 1 container is this test; (c) children as k-variable
mutations of feasible members **was never run as its own one-variable test**. I read it as answered at the configured
mutation size only (4 genes; children 2–5 variables from a Rank 1 parent): snake 13,613 feasible children near Rank 1,
0 better; cdma 954, 0 better; nag 36, 17 of 18 per run far worse; pb-grow22 none. So, **as a stated deviation from
that addendum (a reading in place of run (c), and fastxgemm kept open although the rule speaks of the relay as a
whole), under Berk's delegation: the relay is closed on nag, snake, cdma and pb-grow22 with the present repair (FJ),
and stays open on fastxgemm.** Berk can ask for run (c) with a larger k instead; I predict no win from it. Stated
limit: on nag the full Rank 1 existed for the last 2–3 generations (on cdma for 8–9 of 11–12); I do not ask for runs
on that, because d044-b's shallow runs (106 and 323 generations) produced no material
better child on nag (only the 1e-9 steps of § 2) and cdma's gain there did not need Rank 1. Moving these four probably needs a different repair (the hypothesis above), which is a new
design, not a next step.

**The step (D-046, to be written as its own record before the runs): targeted runs where the change can act
(D-024), algorithm unchanged.** Variable: the instance and seed, plus one separating arm. Config: `configs/frozen-v2-f1.yaml`
(03a13941a88c) + warm start with all distinct checked cuOpt incumbents at t ≤ 120 s, exactly as d045-a; no code
change. New work on CPU: a jobs file and the warm files (built as `datasets/d045_warm` was).

Run list (14 runs, 54 min of run time, about 60 min with start-up and checks; one pool, the usual window rules):
1. cuOpt alone, A6F@d042, 300 s: fastxgemm-n3r23s5t6 × seeds {3004, 3005}; fastxgemm-n3r21s3t6 and
   fastxgemm-n3r22s4t6 × seeds {3002, 3003} (both files are on disk; no download) — 6 runs, 30 min. They give the
   control in the same window, the warm rows (t ≤ 120 s) and the comparators.
2. A5@d045f1, 180 s, warm-started from the same seed's run of block 1 — 6 runs, 18 min.
3. Separating arm (F1 without F5): A5 + frozen-v2-f1 + D-044's one-row warm start
   (`datasets/d044_warm/fastxgemm-n3r23s5t6__s<seed>.sol.json.gz`), seeds {3002, 3003} — 2 runs, 6 min.

Rules, fixed now:
- **Comparator and win: D-044's, unchanged.** Comparator = cuOpt alone's best checked value over every A6F seed run
  on the instance, any budget (n3r23s5t6: the smaller of 42,084 and the two new seeds' values). Win = the EA's best
  checked value at 180 s is more than 1 % better. Every incumbent checked with `tools/d042_fastcheck.py`.
- **Precondition for a sibling (read before its outcome), at both seeds:** hard for cuOpt and stalled. Hard = D-042
  stage 1a's class G (gap ≥ 10 % at 120 s); no best-known value for the siblings is on disk, so cuOpt's own bound
  stands in for it: cuOpt ran to the time limit and its reported gap at 300 s is ≥ 10 %. Stalled = no checked
  improvement of more than 1 % after t = 120 s. An instance that fails either leaves the count and is reported as
  "not hard for cuOpt" (as fastxgemm-n2r6s0t2 would be: cuOpt reaches its optimum, 230).
- **Mechanism check per EA run (read first):** one `warm_start` event with the file's row count; generation 0's
  best_key = the best warm value; Rank 1 = 26 by generation 10; at least one better child that is material; the final
  checked best never worse than the warm value. A run with no material better child counts as a loss and is
  recorded as "repair supply absent".
- **PASS (a hint that gates widening, never a success claim, D-024):** n3r23s5t6 wins at both new seeds **and** at
  least one stalled sibling wins at both of its seeds. **CONFIRMED-NARROW:** n3r23s5t6 wins at both new seeds, no
  sibling does → a one-instance development finding, four seeds. **FAIL:** n3r23s5t6 loses at either new seed → the
  d045-a reading is not robust and the relay line closes entirely.
- **Separating arm (reported, not part of PASS).** Stated deviation from "the control is re-run in the same window":
  its control is d045-a's two runs from today's earlier window, single runs; a same-seed repeat was cut to stay
  within the hour and is on § 3's list. The band is therefore coarse on purpose. F5 counts as needed if the one-row arm keeps less than half of
  d045-a's gain at both seeds (best above 34,598 at s3002 and above 40,084 at s3003); as not needed if it keeps at
  least half at both; otherwise undecided.
- Predictions: n3r23s5t6 wins at both new seeds (I put it near 80 %); at least one sibling passes and wins (near
  50 %; unknown whether cuOpt stalls on them); the one-row arm keeps less than half.
- After a PASS (it gates widening only): screen the cuOpt-stalled pool with a 20 s precondition (share of FJ lanes
  that end feasible in generation 0, share of continuous variables), under its own record; a relay build needs a
  further record after that screen. After CONFIRMED-NARROW or FAIL: no widening and no relay build; the result is
  recorded and the question goes back to Berk.
- Not in this step, named so it is not lost: `ranks.imp_tol: 1e-6` (F6) as the first change inside the class. After
  its last material gain s3003 logged 15 "incumbents" worth 5e-4 in total; each resets the stagnation counter
  (`stagnation_events` = 0 in a run stalled for 71 s) and each raised the worst row violation by 3.3e-8.

### 3. Does the fastxgemm result stand?

**Yes, as a development finding on one instance at two seeds; it is real, checked and large. It is not yet a result
about the aim.**
- Checked: 73 of 73 incumbents pass the fast checker. The values to cite are the last material incumbents,
  **23,084.0 at 164.9 s (s3002) and 33,084.0 at 108.6 s (s3003)**, with worst row violation 0 and 2e-16. The later
  1e-9 steps move the checked worst row violation to 1.6e-7 and 5.0e-7 (tolerance 1e-6): still feasible, but
  drifting by 2.3e-8 / 3.3e-8 per step, so a longer run needs F6 first.
- Size against the control's spread: cuOpt alone ends at 42,084 / 46,111 / 47,084 (seeds 3001–3003) and made its
  last improvement at 2.3 s, 64.5 s and 1.7 s; nothing in the remaining 118–298 s of its run. The EA ends 9,000–19,000 below the
  best of them; the control's range is 5,000. The sign is safe at these two seeds. The size is not: the two seeds
  differ by 10,000 and s3003 stalled.
- Total time is equal (120 s of cuOpt + 180 s of EA against 300 s of cuOpt).
- Limits to state with it: two seeds; one instance of five (the one where A9 had already won, by 4–8 % against the same seed's cuOpt run); two
  variables changed together; the control is cuOpt on footprint F only (D-043 also names the whole machine); the
  best known value is 174, so 23,084 is still a 99 % gap (cuOpt given a 27,087 start stayed at 27,087, D-042 stage 2);
  no SCIP-alone run exists on this instance in `runs.parquet`.
- To confirm: the step above (two more seeds, the one-row arm, the siblings); then one whole-machine cuOpt control
  (A6m, 300 s) and one 900 s cuOpt-alone run on n3r23s5t6, and a same-seed repeat of s3002 for the run-to-run spread.

### Corrections to this review
- My § 4 test for F1 required Rank 1 ≥ 10 **and** a median distance of at least 10 integer variables. The
  registered mechanism check kept only the first. By the full test the container worked on nag (597 / 612) and
  failed on snake (2 / 5): there `rank1_twins: keep` let incumbent twins displace cuOpt's rows. The d045-a
  "mechanism passed" line should carry that.
- § 3 said Rank 0 members are never repaired again and convert through children only; the counts above add that on
  snake and pb-grow22 Rank 0 does reach within one small violation of winning values and no child closes it.
- "Filled Rank 1 did not move the best solution" (Development log) is tested on snake only, and there with twins;
  on nag the full Rank 1 existed for the last 2–3 generations (cdma: 8–9 of 11–12).
