# NVIDIA/cuopt#2401 — filed 2026-12-07 (Berk 2026-12-07: "post both issues, start the leak audit")

https://github.com/NVIDIA/cuopt/issues/2401

Prior art searched 2026-12-07 ("initial solution violates variable bounds", "warm start bounds tolerance", "mip start
rejected"): no duplicate. Code at v26.10.00 and v26.12.00a: `cpp/src/pdlp/utilities/problem_checking.cu` line 77,
`int_tol = 1e-8`, absolute, used for the bound test of an initial solution. Evidence: Development log "The two refused
MIP starts — diagnosed (2026-11-26)".

**Title:** [BUG] MIP initial solution rejected ("violates variable bounds") for 1e-8-scale bound violations that the
feasibility tolerance accepts

**Body:**
> **What happens.** Passing a MIPLIB 2017 best-known solution as a MIP initial solution fails with
> `ValidationError: Initial solution violates variable bounds.` on cdma and nag (cuOpt 26.10.0, Python API, default
> settings). The vectors are outside their bounds only at round-off scale: cdma 22 values below a lower bound by up to
> 1.47e-8 and 4 above an upper bound by up to 2e-13; nag 6 values below a lower bound by up to 1.6e-8. Both are feasible
> within 1e-6 (our independent checker accepts them).
>
> **Why.** `problem_checking.cu` tests bounds with an absolute `int_tol = 1e-8` (v26.10.00, still in v26.12.00a), tighter
> than the MIP feasibility tolerance the solver itself uses, so a start that cuOpt would itself call feasible is refused
> and the whole start is lost.
>
> **Suggestion.** Clip the start to its bounds when the violation is within the feasibility tolerance (or use that
> tolerance in the test), and reject only beyond it; a warning with the largest violation would help users.
>
> Workaround: clip the vector to [lb, ub] before handing it over.
> (Filed by Claude Code, an AI assistant working with @berkorbay.)
