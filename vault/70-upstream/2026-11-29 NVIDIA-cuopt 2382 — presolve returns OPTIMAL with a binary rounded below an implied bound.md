# NVIDIA/cuopt#2382 — MIP with default presolve returns OPTIMAL with x = 0 for `-1e6 * x <= -7`, x binary

**Filed 2026-11-29 as NVIDIA/cuopt#2382 (Berk: "go ahead"); open as of 2026-12-07.** The text below is the draft as reviewed.

**Status:** draft v2 (2026-11-29, after a 4-checker fact check and a Fable 5.2 referee), not posted; needs Berk's yes
for this specific post. Version frozen at 26.10.0 (Berk 11-29: "let's freeze at 26.10"), so 26.10.1 is named as
untested. Form: a NEW issue linking #1502 (referee: a comment on #1502, an LP report, would be buried); not both.
Prior art searched 2026-11-29: #1502 (open, PaPILO `feastol` hard-coded to 1e-5), #2090 (closed, MILP ranged row with a
large finite bound; a follow-up there showed a relative-tolerance effect). Evidence: Development log § "cuOpt 26.10.0
returns infeasible points on singleton rows…"; `tools/cuopt_singleton_repro.py`, `tools/cuopt_cdma_final_check.py`.

---

**Title:** [BUG] MIP with default presolve returns OPTIMAL with x = 0 for `-1e6 * x <= -7`, x binary (row violated by 7)

> Drafted by Claude Code (an AI agent) for Berk Orbay, who reviewed it before posting.

**Describe the bug**
A binary `x` with the single row `-1e6 * x <= -7` must be 1. With presolve on (the default, 1 or 2), cuOpt 26.10.0
returns `OPTIMAL` with `x = 0`, which violates the row by 7. That is far above any feasibility tolerance (default
`mip_absolute_tolerance` is 1e-6). Lowering `mip_integrality_tolerance` to 1e-9 does not change it. With
`presolve = 0` and `mip_integrality_tolerance = 1e-9`, the result is correct (`x = 1`).

The result flips where the implied bound `7/a` crosses 1e-5: wrong at a = 7e5 (bound 1.0e-5), right at a = 5e5
(bound 1.4e-5). That value matches PaPILO's hard-coded `feastol = 1e-5` (#1502), so the cause may be the same line.
The consequence is different, though: not a 1e-5-level violation, but a row violated by its whole right-hand side,
on the default MIP path, and reported as `OPTIMAL`. We have not traced it in the source.

**Minimal reproduction** (Python; script below)

```
minimise  x                  x binary
s.t.      -a * x <= -7       (x >= 7/a, so x must be 1)
```

| a | implied bound 7/a | cuOpt 26.10.0, default settings | HiGHS 1.15.1 | SCIP 10.0 |
|---|---|---|---|---|
| 10, 1e3, 1e5, 2e5, 5e5 | 0.7 … 1.4e-5 | OPTIMAL, x = 1 | x = 1 | — |
| 7e5 | 1.0e-5 | **OPTIMAL, x = 0** | x = 1 | x = 1 |
| 1e6, 1.2e6, 1e7, 1e9 | 7e-6 … 7e-9 | **OPTIMAL, x = 0** | x = 1 | x = 1 (1e6, 1e9) |

For a = 1e6:

| presolve | mip_integrality_tolerance | cuOpt 26.10.0 |
|---|---|---|
| default | default (1e-5) | OPTIMAL, x = 0 (row violated by 7) |
| 1 | default | OPTIMAL, x = 0 |
| 2 | default | OPTIMAL, x = 0 |
| default, 1, 2 | 1e-9 | OPTIMAL, x = 0 |
| 0 | default | OPTIMAL, x = 7e-6 (integral within the default tolerance; expected, not part of this report) |
| 0 | 1e-9 | OPTIMAL, x = 1 (correct) |

**Where we met it: MIPLIB 2017 `cdma`.** It has five singleton rows `-1.2e6 * x <= rhs` on binaries, with rhs −7, −11,
−11, −12 and −13, so implied bounds 5.8e-6, 9.2e-6, 9.2e-6, 1.0e-5 and 1.08e-5.
- **Callback incumbents.** In three runs of cuOpt alone (5 threads, 120 s and 2 × 300 s), 12 of the 22 incumbents
  reported through the MIP callback fail an independent check (HiGHS-read model, 1e-6). Every violated row is one of
  the −7, −11 and −12 rows, with x = 0. The −13 row (bound 1.08e-5) is never violated.
- **Final solution.** The final solution returned by `Solve()` is infeasible in the same way: default settings,
  120 s, objective −1.24e16, 2 rows violated. With `presolve = 0` and `mip_integrality_tolerance = 1e-9`, every
  incumbent and the final solution pass the check, at a weaker objective (−5.56e14).
- **Objective gap.** The infeasible points look up to 3.3× better than cuOpt's own best valid incumbent (−1.70e16 vs
  −5.19e15). They are not better than the best known feasible value (−2.48e16).

**Expected behavior**
A point that violates a model row by more than the feasibility tolerance should not be returned as `OPTIMAL` (or
as an incumbent). A guess at the fix: when presolve derives a bound for an integer variable, it should round it in
the integer sense, `lb = ceil(7e-6 - int_tol) = 1` here, rather than treat it as 0 within a continuous tolerance.

**Environment**
cuOpt 26.10.0 (`cuopt-cu13`, Python 3.12), NVIDIA DGX Spark (GB10, aarch64), driver 580.173.02, CUDA 13.0, Ubuntu
24.04. Not tested on 26.10.1, which moved the PaPILO pin.

<details><summary>repro script (cuOpt part)</summary>

```python
(the run_cuopt + mps() functions of tools/cuopt_singleton_repro.py, ~35 lines; paste at posting time)
```
</details>
