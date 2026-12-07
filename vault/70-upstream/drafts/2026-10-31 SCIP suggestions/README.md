# SCIP / PySCIPOpt suggestions from I-TREA II — drafts (2026-10-31, NOT POSTED)

Berk 2026-10-31: "As a side quest we can suggest improvements to scip too?" One workflow (Claude Code subagents): three evidence agents (run data, frictions in code and records, SCIP prior art from primary sources), one drafter, one adversarial verifier per candidate (top 6). **Nothing is posted: each post needs Berk's explicit yes** (per-post).

Before filing any: re-test on SCIP 10.0.3 / 10.1.0 and PySCIPOpt 6.3.0; search duplicates again; authorship line "drafted by AgentRA (Agent Research Assistant; mainly Claude Opus 5.5, via Claude Code) on behalf of Berk Orbay, who reviewed it".

| id | tracker | type | title | drafter's confidence | verifier |
|---|---|---|---|---|---|
| C1 | scipopt/PySCIPOpt | bug | At a BESTSOLFOUND event the primal bound still holds the previous incumbent, and PySCIPOpt's own recipes record that stale value | high | revise |
| C2 | scipopt/scip | bug | SCIP overruns limits/time by up to 87.5 s, and 3 runs never returned; every large overrun is in a run that never left the root node | medium | revise |
| C3 | scipopt/scip | feature | SCIPinterruptSolve and Ctrl-C cannot stop a running LP solve; SCIPinterruptLP can, but nothing calls it on that path | medium | revise |
| C4 | scipopt/PySCIPOpt | feature + docs | PySCIPOpt: wrap SCIPinterruptLP, and document which calls are safe from another thread during optimizeNogil | high that the gap exists; medium on value | revise |
| C5 | scipopt/PySCIPOpt | feature | PySCIPOpt: bulk getSolVals / setSolVals as NumPy arrays (SCIPgetSolVals / SCIPsetSolVals) | high that the gap exists; medium on value | revise |
| C6 | scipopt/PySCIPOpt | feature | PySCIPOpt: Solution.getHeur() (SCIPsolGetHeur) and Event.getSol() (SCIPeventGetSol) | high that the gap exists; low-to-medium on value | revise |
| C7 | scipopt/scip | docs + minor bug | check/solchecker: the README states a default tolerance of 1e-4 but the code uses 1e-5, and the negative part of a row's activity never enters its tolerance | high for the README/code mismatch; medium for negact | not verified (cap 6) |
| C8 | scipopt/PySCIPOpt | docs + feature | Document that solutions should not be added from event handlers, and wrap SCIPheurPassSolTrySol | low for the crash; medium for the docs gap | not verified (cap 6) |

## Dropped by the drafter

- **Time-aware root separation / no incumbent while the root runs** — A hypothesis that needs runs comparing the defaults with knobs SCIP already has (separating/maxroundsroot, emphasis feasibility). What the data shows: on 7 of SCIP's 15 weak instances the root never finished in 14 of 14 SCIP-alone runs. On toguru the bound rose at every round (1,120.99 to 1,170.82 over 13 values, about 10 s per re-solve), so maxstallroundsroot=10 never fires. On neos-960392 the bound was optimal at 10.6 s, yet the root was still unfinished at 120 s; the traces cannot say why.
- **Feasibility jump / local search primal heuristics** — Already on SCIP master (heur_feasjump, heur_localsearch; unreleased SCIP 11). fhnw, krka and neos-960392 (SCIP proves optimality 3-10 ms after receiving the optimum but never finds it alone) could be offered as test data after a run on master; that is not an improvement request.
- **Root LP slower in SoPlex than in HiGHS (1.8-88x)** — Not a controlled comparison: different LPs on kumeu (different objectives), HiGHS on a shared core and including its own presolve, SCIP's time excluding SCIP's presolve. It belongs on scipopt/soplex after a proper benchmark; SCIP already has a HiGHS LP interface.
- **glass4: SCIP accepted points below the MIPLIB optimum and reported 'optimal'** — SCIP's relative 1e-6 feasibility tolerance working as designed; our EA deliberately uses SCIP's own rule (tol_mode scip). Exact mode would settle it, but the PySCIPOpt 6.2.1 wheel is built without it: enableExactSolving prints 'SCIP was compiled without exact solve support' and Python sees 'unspecified error'. Exact support is in progress in PySCIPOpt PR #1264 (open).
- **Memory limit stops runs early** — Documented accounting: the check subtracts an estimate of external memory (solve.c:195). square47 stopped at max RSS 6.5 GB and supportcase19 at 7.8 GB on an 8,192 MB limit. Only 2 instances, and the clean stop was our choice.
- **trySol's result does not separate infeasible from not kept** — SCIP's C API (SCIPtrySol's stored flag) has the same single flag. It mattered 3 times in 38,111 tries, and checkSol is a working workaround.
- **Emphasis settings applied before presolve (optopt)** — Expected behaviour, not a defect.
- **Superseded posts, relay delay, one-slot mailbox, early stops, HiGHS 60 s limit, no_exchange_window definition** — Our harness, not SCIP.
- **NODESOLVED is a composite mask, so == never matches** — Documented in SCIP's C headers; worth at most one docs line in PySCIPOpt.
