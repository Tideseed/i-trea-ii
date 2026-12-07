# D-038 Part A with five cuOpt-weak instances — D-036 kept as registered, look 1 = the first 27 (2026-11-17, Berk)

**Status:** **decided by Berk 2026-11-17 ("go with 1, look 1 = 27"), before any part-A run; binding since the tag `prereg-v2` (2026-11-17), with
[[D-036 prereg-v2 — targets verbatim, sets and hashes, a two-look confirmatory test that starts with the smallest significant set]]
and [[D-037 One checker rule for every arm — 1e-6 everywhere, cuOpt's rejected incumbents counted, a 1e-5 sensitivity beside]].**
Open to a superseding decision on evidence.

## What happened
The W_cuOpt labelling run (2026-11-16, A6F seed 902, 300 s, 32 / 32 completed; journal 2026-11-16) labelled **5** of the
32 test instances of `pool-v1` cuOpt-weak (thor50dday, nursesched-medium-hint03, mad, rail02, academictimetablesmall) and
18 SCIP-weak. D-036 § 3 needs ≥ 8 per side at look 1; with fewer it says look 1 "holds them all" and the cuOpt side
"cannot grow". At n = 5 the exact one-sided Wilcoxon signed-rank test has a smallest p of 1/32 = 0.031 > 0.025, so the
cuOpt-side co-primary endpoint can never be *supported*, and the joint "v1 passes" verdict of D-036 § 2 is unreachable.

## Decision
1. **D-036 stands as registered.** No test, threshold, seed or population changes after the labels were seen. The joint
   verdict is still read and reported; it is stated in advance, here, that it cannot be "pass".
2. **The SCIP-side component claim (D-036 § 2) is the readable confirmatory result of part A.** The cuOpt side is read by
   the registered rule at n = 5 and reported with that limit stated (descriptive: point estimate, interval, per-instance d).
3. **Look 1 = the first 27 instances of the run order:** "them all" in D-036 § 3 is read as all the W_cuOpt instances,
   so look 1 is the shortest prefix that holds ≥ 8 W_SCIP and all 5 W_cuOpt (the last at run order 27). Look 1 holds 15
   W_SCIP. Code: `hardset.look1_prefix`; column `look1` in `datasets/hard_pool.csv`.
4. The enlargement rule of D-036 § 3 applies unchanged (look 2 = the remaining 5 of the 32, if its condition holds).

## Why
Changing the cuOpt-side test or the population after seeing which instances are cuOpt-weak would make the confirmatory
test depend on the labels; the SCIP-side component claim was registered precisely so that a SCIP-side result stays
readable when the cuOpt side is not.
