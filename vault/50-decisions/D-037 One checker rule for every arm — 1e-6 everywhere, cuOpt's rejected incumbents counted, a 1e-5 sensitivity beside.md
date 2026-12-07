# D-037 One checker rule for every arm — 1e-6 everywhere, cuOpt's rejected incumbents counted, a 1e-5 sensitivity beside (2026-11-12, draft by the program coordinator, Claude Code (Anthropic Claude Fable 5.1))

**Status:** **binding since the tag `prereg-v2` (2026-11-17); drafted and committed 2026-11-13; its four tests pass (`tests/test_d037_checker_rule.py`); the glass4 re-reading
and the two report columns are owed; in force at the prereg-v2 tag.** Closes #36 ("one checker rule for every arm", due before prereg-v2) by writing
down the rule the code already applies, what it does to each arm, and the two readings reported beside it. It changes
no tolerance; a tolerance change would be a new decision for Berk. Enters prereg-v2 with
[[D-036 prereg-v2 — targets verbatim, sets and hashes, a two-look confirmatory test that starts with the smallest significant set]].
Tests for the rule: owed (Sonnet subagent; § "Tests owed").

## The rule (as `src/itrea/analysis/check_solutions.py` implements it today; one rule, every arm, every process)
1. Every stored incumbent of every process (SCIP, the EA, cuOpt, the lp_decode worker) is re-checked against the
   model as parsed by a **different** MPS reader than the one that produced it (`PRODUCER_READER`).
2. **Tolerance 1e-6 for every arm:** bounds and integrality absolute; rows relative to max(1, |side|) (MIPLIB-checker
   style); the recomputed objective must agree with the reported one to 1e-6 relative to max(1, |reported|), else the
   incumbent fails. Rows are decided in float64 with a rigorous error bound and re-computed exactly where the float
   verdict could be wrong; bounds, integrality and the objective exactly.
3. **P(T) is built only from incumbents that pass**, with the recomputed objective; a failed incumbent is *absent* from
   the trajectory of the arm that produced it, whichever arm that is. A run with any failed incumbent is flagged
   (`n_inc_failed`); the check is an error, not a log line.
4. **Better than the reference:** a passing incumbent that beats z* (MIPLIB's `.solu` value, or the frozen reference)
   gets gap 0 (γ floored at 0 in `metrics.primal_integral` and in the GAMS port) and the flag `beats_ref`, as D-002 §4
   registers ("beats reference" event, checked exactly). GAMS's own script raises on such an incumbent; our `.trc`
   export writes it as it is and says so.

## What the rule does to each arm (facts from the record; #36's four cases)
| case | what happened | under the rule |
|---|---|---|
| neos-933966 (M4, cuOpt alone) | 3 cuOpt incumbents with integrality off by 4.8–6.5e-6 | **rejected**; cuOpt counted them (its integrality tolerance is 1e-5), we do not; the arm's trajectory loses them |
| neos-4338804-snowy (M4, cuOpt alone) | 1 cuOpt incumbent with a bound off by 8.3e-6 | **rejected**, same reason |
| mas74 (M4, cuOpt alone) | a cuOpt incumbent 11,801.18516, below MIPLIB's proven optimum 11,801.18572 | **accepted** (feasible within 1e-6; MIPLIB's "proven" is under solver tolerances), γ = 0, `beats_ref` |
| glass4 (development, 8 of 57 runs, all EA arms) | 60 checked incumbents (33 EA-role, 27 SCIP records of EA posts) beat z* by GAMS's rounded test; 62 strictly below; worst row violation ≤ 4.5e-7 relative; cuOpt 26.10 rejected the lowest when offered it | **accepted**, γ = 0, `beats_ref`; the effect on glass4's development readings is **owed** (below) |

cuOpt's MIP tolerances as run here: integrality 1e-5, absolute 1e-6, relative 0 (D-034 § Environment). SCIP's default
feasibility tolerance is 1e-6 (its own rule, relative to max(|activity|, |side|, 1), is reported as a diagnostic
column). So the rule is **stricter than cuOpt on integrality and equal to SCIP's order of magnitude**; it is applied to
cuOpt's incumbents inside A9 exactly as to cuOpt alone (A6F), so the asymmetry cannot favour the coupling: an incumbent
cuOpt streams into A9 that fails the check is absent from A9's trajectory too (SCIP re-checks what it receives under its
own tolerance; a vector SCIP then holds is stored and checked again as SCIP's).

## Why 1e-6 for every arm and not cuOpt's 1e-5
- One tolerance for every arm is the pre-registered principle (D-002 §4 "Integrity"; optopt's rule, paid for there).
  Loosening integrality to 1e-5 for everyone would admit vectors that SCIP and MIPLIB's checker do not count as
  feasible, and would change every P already published for development; tightening cuOpt alone would be a per-arm rule.
- The cases are few and recorded: 4 rejected cuOpt incumbents in 30 M4 runs. In the C1 and D-034 run sets
  (`runs.parquet`, sets `c1r-ysync-ld0*`, 28,437 checked incumbents, read 2026-11-12): **1 failed incumbent**
  (A6F, neos-2746589-doon, set `c1r-ysync-ld0-s23`, D-031's seeds 2–3) and 0 objective mismatches; 0 of 19,624 in
  D-034's 136 runs on 26.10. (VALID 136 / 136 is run validity, not this count.)
- The risk that remains is **against cuOpt alone** (its trajectory loses a point it would itself count). It is bounded
  by reporting, not by a looser rule (next section).

## Reported beside, never decisive (added to `itrea itx-report` / `itrea prereg` output; code owed)
1. **Sensitivity at integrality 1e-5** (bounds and rows unchanged at 1e-6): every comparison recomputed with the
   incumbents that pass at 1e-5 added back; printed as one extra column per aggregate. If a verdict differs between the
   two columns, the record says so; the 1e-6 column decides.
2. **`beats_ref` per arm and instance** (count, first time, lowest value), and a **best-of-study reference reading**:
   every comparison recomputed with z* replaced by the best checked value over all arms and seeds of that instance
   (D-002 §4's registered sensitivity). glass4 and mas74 are the known cases.
3. **Failed-incumbent counts per arm** (`n_inc_failed`, `n_obj_mismatch`) in every run table and in the validity line
   of each reading; a decision instance with a failed incumbent on a decision arm is named in the reading.

## Owed before prereg-v2's tag
- **glass4's development readings** (D-016/D-017, C1's hint and guard, D-032): recompute with the best-of-study
  reference and state the change in `vault/30-results/Development log.md`. Expected small (the beats are ≤ 4.5e-7
  relative, γ = 0 either way for those seconds), but "has not been computed" (log of 2026-10-11) must become a number.
- **Tests — written 2026-11-13, 4 pass** (`tests/test_d037_checker_rule.py`): (a) the same vector under every producer
  role's reader (`PRODUCER_READER`: cuopt, ea, scip, highs) gets one verdict and the same recomputed objective; (b) an
  integrality violation of 5e-6 fails at the rule and passes when the check runs at 1e-5; (c) a `beats_ref` incumbent
  gives γ = 0 under z* and the recomputed gap under a best-of-study reference below it; (d) `TOL`, `OBJ_TOL` and
  `CHECKER_VERSION` (the constant's real name; this record said `CHECK_VERSION`) are pinned. **Code owed:** `check_vector`
  has one `tol` for bounds, integrality and rows, so the sensitivity column "integrality 1e-5, bounds and rows at 1e-6"
  needs a per-component tolerance before it can be reported; test (b) uses a case where only integrality is near.
- **2026-11-13 evening — per-component tolerance done:** `check_vector` / `check_named` take `int_tol` (default = `tol`, so the rule's verdicts are unchanged and `CHECKER_VERSION` is not bumped); test (b2) shows integrality relaxed to 1e-5 alone while a 5e-6 bound violation still fails. The glass4 re-reading is still owed.
- Issue #36: this record linked; closed at the tag.

## Not decided here
- Any change to `TOL`, `OBJ_TOL` or the reference rule (Berk's).
- Whether MIPLIB's `.solu` optima that solver tolerances undercut (mas74, glass4) should be replaced by best-of-study
  values as the *primary* reference: no — D-002 §4 registers `.solu` as primary and best-of-study as the sensitivity;
  changing that is a pre-registration change.
