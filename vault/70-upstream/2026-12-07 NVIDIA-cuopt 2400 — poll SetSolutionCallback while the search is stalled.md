# NVIDIA/cuopt#2400 — filed 2026-12-07 (Berk 2026-12-07: "post both issues, start the leak audit")

https://github.com/NVIDIA/cuopt/issues/2400

Supersedes part (b) of `2026-10-13 cuopt FEA — poll SetSolutionCallback when the search stalls (draft).md` (never posted).
Prior art searched 2026-12-07 (`gh issue list --state all`: "SetSolutionCallback", "set_solution callback", "solution
callback frequency", "stall"): only #2073 (closed, presolve + SET, ours) and #1204 (Java wrappers). No duplicate.
Code checked at tags v26.10.00 and v26.12.00a: `population_t::run_solution_callbacks` is called from `add_solution`
(new best in the GPU population, population.cu:474), after `generate_fast_solution` (diversity_manager.cu:443) and for
initial solutions (diversity_manager.cu:286) — unchanged.

**Title:** [FEA] Poll SetSolutionCallback while the MIP search is stalled, not only when the GPU population improves

**Body:**
> **Context.** Since #2073 / #2098 (thanks!), a SetSolutionCallback keeps presolve on and injected solutions are crushed
> correctly. We run cuOpt next to another heuristic and inject its incumbents through this callback.
>
> **What we see.** `set_solution` is only reached through `population_t::run_solution_callbacks`, which runs when a
> solution enters the GPU population as a new best (`add_solution`), after `generate_fast_solution`, and for initial
> solutions (v26.10.00; unchanged in v26.12.00a). Once the GPU heuristics stop improving, cuOpt never asks for an outside
> solution again — which is when an outside solution would help most.
>
> Measured (26.10 nightly `26.10.0a294`, GB10, 3 threads, 30 s, default settings, a SET callback that offers a known
> feasible solution at its first call):
> - neos-2657525-crna: 11 SET calls, all between 0.70 and 0.71 s, none in the remaining 29 s (GET reports until 9.2 s);
> - sing44: the first SET call came at 28.3 s, after 639 GET reports.
>
> In a 300 s run on 26.10.0 on cdma, where cuOpt stalls early, a solution our heuristic offered at 163 s was never
> requested (no SET call after the stall).
>
> **Request.** Poll SET callbacks also on a timer (e.g. a `mip_set_solution_poll_interval` parameter), and/or when
> branch-and-bound or CPU FJ find an incumbent, so external solutions can enter while the GPU population is stalled.
> The current behaviour could stay the default.
>
> Repro: a short Python script (ParseMps + Get/SetSolutionCallback logging call times) — happy to attach.
> (Filed by Claude Code, an AI assistant working with @berkorbay.)
