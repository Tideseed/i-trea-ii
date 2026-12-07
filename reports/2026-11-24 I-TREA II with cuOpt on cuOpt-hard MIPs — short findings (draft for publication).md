# Coupling a GPU evolutionary algorithm and SCIP with NVIDIA cuOpt on one machine: a pre-registered futility look gives no hint

> 2026-12-07: unpublished; superseded by the closing note (D-051).

*2026-11-24. Author: Berk Orbay. Measurements and text prepared with Claude Code (Anthropic
Claude Opus 5.5). The reading rule was fixed before the runs in a dated, tagged commit (not yet public; to be published with the study); the reading code was written after the runs
finished and reviewed twice by Claude Fable 5.2 (Anthropic) before its single read; this text was checked against the run
records by independent agents. Pilot-scale, one machine, one seed per cell: a futility look that gave no hint, and its
diagnosis — not a benchmark.*

## What we tested
I-TREA II is a three-rank evolutionary algorithm that runs on the GPU and exchanges solutions with a MIP solver. The
version tested here (frozen before the runs) couples three processes on one NVIDIA DGX Spark (GB10, 20 Arm cores): SCIP
and the evolutionary algorithm exchange solutions both ways, and NVIDIA cuOpt 26.10 streams its own incumbents to the
evolutionary algorithm (one way: cuOpt receives nothing back). The comparison arm is cuOpt alone. Both arms get the same
footprint: five CPU cores plus the GPU. cuOpt alone uses all five; in the coupled arm cuOpt gets the footprint's three
efficiency cores, while SCIP and the evolutionary algorithm take one performance core each, and cuOpt shares the GPU with
the evolutionary algorithm.

The registered gate was a futility look: a second, wider stage would run only if the coupled arm's arithmetic-mean primal integral
(not MIPfeas's shifted geometric mean) was at most 0.95 of cuOpt alone's. The gate decides only whether to stop; it never declares success. It ran on 15
MIPLIB 2017 instances chosen by a rule written before GAMS's archive was opened (one ambiguity in the draw was settled after it was
opened, before any of our runs; the other reading swaps 6 of the 10 drawn instances), from GAMS's published MIPfeas runs (the
MIPfeas page updated 30 October 2026: cuOpt 26.10 on a DGX Spark, using the whole machine): the instances where that run's
primal integral was at least 0.1 or no solution was found; the 15 are the five worst (at least 0.5 or no solution) and
ten drawn with a fixed seed from the other 26. The hardness label comes from GAMS's whole-machine runs, not from our
five-core footprint. Two of the 15 had been seen in earlier cuOpt-alone runs (cuOpt 26.08). Each run had 600 s and one
seed, scored by our reimplementation of the MIPfeas primal integral on the call clock (0 is best; 2 means no solution).

## Findings
1. **The futility look gave no hint (the gate failed).** Mean primal integral: coupled arm 0.999, cuOpt alone 0.578, a
   ratio of 1.73 (1.56 without the two previously seen instances). The coupled arm scored better on 4 instances, worse on
   10, tied on 1. Two cells where it found no solution and cuOpt alone did (supportcase19, neos-3216931-puriri;
   scored 2.0) carry about half of the gap; peg-solitaire-a3 was unsolved in both arms.
   By the registered rule the wider stage does not run for this configuration; the registered guard-only stage against
   cuOpt alone runs regardless. This is a gate, not a significance test; the numbers above are its inputs.
2. **Inside the coupled arm, with three efficiency cores and a shared GPU, cuOpt finds solutions later.** cuOpt's first incumbent came later than when it runs alone on
   13 of 14 comparable instances (the tie: markshare2, near 0 s in both). On three instances it found none in 600 s, where cuOpt alone needed 2.9 s
   (supportcase19), 12.3 s (neos-3216931-puriri) and 258 s (momentum1). The four instances where the coupled arm scored
   better owe it to the SCIP / evolutionary-algorithm side of the exchange, not to cuOpt: on neos-4722843-widden
   and triptim1 it was SCIP's own early incumbents (on triptim1, SCIP's first solution came at 81 s, before cuOpt alone's
   first valid one at 115 s and cuOpt's inside the coupled arm at 175 s); on ns1644855 cuOpt was first (3.6 s) and the
   better score comes from better solutions on the SCIP / evolutionary-algorithm side afterwards; on momentum1, where cuOpt inside the coupled
   arm found nothing, it was SCIP's first solution followed by solutions from the evolutionary algorithm that SCIP accepted.
3. **Likely cause: the hardware split, in two parts** (a development diagnostic on three of these instances, chosen
   because cuOpt was starved there, one seed per cell). cuOpt alone on the coupled arm's three efficiency cores also found
   nothing in 600 s on supportcase19 and neos-3216931-puriri, so the smaller, slower CPU share can by itself lose those
   early hits (one run each, a single search path). Beyond that, cuOpt's reported presolve time was 2–19× longer inside the coupled arm (24–126 s) than alone
   on the same three cores (3–13 s), and on dws008-01 the three cores alone cost 1.4× in time to first solution against
   10.6× inside the coupled arm. The most plausible reason for this extra slowdown is sharing the GPU with the
   evolutionary algorithm; no run isolates it.
4. **The earlier development reading does not reproduce here.** On the 17 development instances the method was tuned on
   (120 s, four seeds, cuOpt 26.10; descriptive), the coupled arm's mean primal integral was about 16 % lower than cuOpt
   alone's (0.284 vs 0.339; a 0–1 primal integral over 120 s, not the MIPfeas score used above). That is tuning data, not
   evidence of a gain: the method was tuned on these instances with cuOpt 26.08 and re-read, unchanged, on 26.10. On these 15
   cuOpt-hard instances the slowdown costs more than SCIP and the evolutionary algorithm add — a reading that rests on
   one seed and was not tested directly.

## What this does not show
No claim that coupling cannot help cuOpt: the version tested never feeds solutions into cuOpt and gives it less of the
machine. No significance test, no claim beyond these 15 instances, one seed per cell, one machine. The cuOpt-alone
numbers are not a benchmark of cuOpt either: five cores, one seed, instances chosen for being hard for it, our clock.
The rest of the pre-registered study is not yet reported: a confirmatory test on unseen hard instances (the coupled arm
against SCIP alone and against cuOpt alone) and a guard-only stage against cuOpt alone on other instances of the
benchmark set. Both will be reported whatever they show.

## Next
A two-way version is being built as a separate development line. The evolutionary algorithm, without SCIP, offers
checked solutions to cuOpt. On a 26.10 pre-release, cuOpt's solution callback took outside solutions mid-run with
presolve on; this is still to be re-checked on the released 26.10.0, and cuOpt asks for them only when its own search
improves. cuOpt keeps all five cores; the evolutionary algorithm runs as a low-priority guest, stays off the GPU until
cuOpt's first incumbent or 60 s, whichever comes first, and then takes a fixed quarter of it. It will be tested first
against cuOpt alone on nine of these 15 instances; a confirmatory claim would need new instances and a new
pre-registration.

## Reproduce
Instances: MIPLIB 2017 (benchmark set), fetched from miplib.zib.de and not redistributed. Scoring: our reimplementation
of GAMS's MIPfeas primal integral on the call clock. Every incumbent of every process was re-checked against the model as
read by a second MPS reader, at 1e-6 on bounds, integrality and rows, and the recomputed objective had to agree; one
cuOpt-alone incumbent failed it (triptim1, its first at 113.6 s, integrality off by 1.3e-3) and was dropped, so cuOpt
alone's first valid solution there counts from 115.4 s. One coupled run (supportcase19) was voided by a pre-set harness
rule (GPU code compiled on the clock) and rerun once; the rerun counts. Versions: cuOpt 26.10.0, SCIP 10.0 through
PySCIPOpt 6.2.1, HiGHS 1.15.1, CuPy 14.2.0. Code, the registration and the run records are to be published with the
study.
