# What we learned: an evolutionary algorithm beside a GPU MIP solver

*Berk Orbay — December 2026. A plain-language summary of I-TREA II, written when the project was paused (decision
D-051). The full record — every decision, run and failure — is in this repository (`vault/`).*

## The idea
I-TREA II is an evolutionary algorithm that runs on the GPU next to a MIP solver. It keeps three populations:
infeasible solutions that are better than the best feasible one, protected good feasible solutions, and the rest. The
infeasible-but-better population is the unusual part: it keeps "almost solutions" that point at better regions the
solver may never visit. The target was NVIDIA cuOpt, a GPU MIP solver, on the hardest problems we could find, and the
question was narrow: **does I-TREA II help cuOpt where cuOpt struggles?**

## The short answer
**Not reliably, not yet.** Taken over all the hard instances we tried, cuOpt without I-TREA II loses nothing
noticeable. But several results are worth keeping, and a few point at where the idea could still work.

## What worked, and what looks promising
- **A clear win on one hard family.** On the fastxgemm instances (MIPLIB 2017), cuOpt finds a solution and then stops
  improving. Started from cuOpt's solutions, I-TREA II lowered that stalled value by **21–71 % in 8 of 8 runs** (three
  instances, several seeds). Our best single run reached 9,084 where cuOpt alone stayed at about 46,000.
- **The "infeasible but better" population found something nothing else did.** On the instance nag, a better solution
  (1,200 instead of 1,260) was reached **only** from partners the algorithm built from that population — in 7 of 14
  runs, against 0 of 12 without it; the same searches built from cuOpt's own solutions were proven empty there. This is
  the three-population idea doing what it was designed to do, even if not yet reliably.
- **Near-best values where cuOpt stalled.** On hgms30 (one seed), I-TREA II ended within 0.3 % of the best known value
  while cuOpt alone stopped 38 % away. On snake, our best run reached 44 against cuOpt alone's 67–71.
- **The hybrid helps cuOpt.** Adding small exact searches on cuOpt's solutions (fix most integer variables, solve the
  rest with HiGHS for 20 s) beat cuOpt alone on 4 of 8 hard instances at two seeds.
- **Useful by-products.** An independent solution checker caught cuOpt returning infeasible solutions on one instance
  (reported as NVIDIA/cuopt#2382); we also filed a request to let outside solutions in while cuOpt is stalled (#2400)
  and a start-solution tolerance bug (#2401), and contributed to a public solver benchmark.

## The catch
The same small exact searches, run on cuOpt's solutions **without** the evolutionary algorithm, did as well or better
on most instances — fastxgemm included. That technique is standard (RINS, local branching). So most of the gain over
cuOpt is available without I-TREA II, and its own contribution is clear on one instance (nag), in about half the runs.

## A moving target
Our early, encouraging results (October 2026) were measured against cuOpt 26.08; later work ran on cuOpt 26.10, and
that is when the gains faded. That release was different: from August 2026 the cuOpt team used Hiverge's platform, in
which AI agents propose, test and evolve algorithm code, and three resulting changes to cuOpt's CPU feasibility-jump
heuristic went into 26.10 (NVIDIA/cuopt #1738, #1953, #2049; an 8.45× better primal integral on the MIPfeas benchmark
than a year earlier, per [Hiverge, 10 Dec 2026](https://hiverge.ai/blog/pushing-the-limits-of-nvidia-cuopt-performance-with-hiverge)).
That is the job I-TREA II was built to help with. We did not compare the two versions side by side, so this is a likely
explanation, not a measured one. Evolution applied to the solver's code outpaced our evolution applied to its solutions.

## Where it could still work
- **Make the "infeasible but better" partners reliable.** On nag they are the only route to the better value; what
  limits them is speed (good partners appear after ~90–125 s of a 180 s run) and the chance of turning a partner into
  a solution (~20 % per 10 s try). A faster algorithm that breeds those partners in seconds would change the picture.
- **Problems where diversity matters more than one strong search** — many near-equal optima, soft constraints, or
  scheduling-like structure — rather than the instances a modern MIP solver is tuned for.
- **Re-test against newer releases** (26.08 vs 26.10 vs 26.12) to see how much room the solver leaves.

## What we take away
- Measure against the simple alternative, not only the solver.
- Check every solution independently; several early "wins" disappeared once we did.
- Screen small and kill early; most routes died in one small, pre-registered screen.
- Speed is not quality: ten times more generations found nothing new.
- Pin the solver version you compare against, and re-check when it moves.

*Experiments run and this text drafted with Claude Code (Anthropic Claude Opus 5.5); reviewed by the author.*
*Details: the closing note `vault/30-results/2026-12-07 Closing note — what helped a stalled cuOpt and what did not.md`
and decision D-051.*
