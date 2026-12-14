> 2026-12-14: not published as a blog (Berk 2026-12-13); its text, with the positives highlighted, became WHAT-WE-LEARNED.md (Berk 2026-12-14).

# We tried to help a GPU MIP solver with an evolutionary algorithm. Here is what worked, and what did not.

*Berk Orbay*

For a few months we built I-TREA II, an evolutionary algorithm that runs on the GPU next to a MIP solver. The idea:
keep three populations — infeasible solutions that are better than the best feasible one, protected good feasible
solutions, and the rest — and let them feed the solver new starting points. Our target was NVIDIA cuOpt, a GPU MIP
solver, on the hardest problems we could find. The question we set ourselves was narrow: **does I-TREA II help cuOpt
on problems where cuOpt struggles?**

The short answer: **not reliably.** We are writing it up anyway because the path there taught us a few useful things.

## Where cuOpt struggles
We screened MIPLIB 2017 and energy-system models for instances where cuOpt finds a solution but then stops improving.
Of 23 instances read in the first screen, 14 were hard for cuOpt, and on several it found its final value within two
minutes and kept it until five. Two later screens (24 more instances) found only one new case.

## What we tried
- **Two-way exchange while cuOpt runs.** cuOpt only asks for outside solutions when its own search improves — so once
  it stalls, it never asks again. Our better solutions sat unused. (We have suggested a polling option: [NVIDIA/cuopt#2400](https://github.com/NVIDIA/cuopt/issues/2400).)
- **Hand cuOpt a better start after it stalls.** cuOpt keeps a good start but rarely builds on it: 1 of 6.
- **Run the evolutionary algorithm after cuOpt, from all of cuOpt's solutions.** On one family (fastxgemm) it lowered
  cuOpt's stalled value by 21–71 % in 8 of 8 runs. Elsewhere, nothing.
- **Make it faster.** We sped the algorithm up 1.3–13× in generations per second. Best values did not move.
- **Add small exact searches** (fix most integer variables at a good solution, solve the rest with HiGHS for 20 s).
  This helped on 4 of 8 hard instances at two seeds.

## The catch
The same small exact searches, run on cuOpt's solutions **without** the evolutionary algorithm, did as well or better
on most instances. That technique is standard (RINS, local branching). Only on one instance (nag) did the algorithm's
own solutions open a better value that nothing else reached — in about half the runs.

Put plainly: **take I-TREA II away and cuOpt loses nothing noticeable.** On most hard instances it made no difference at all, and where it did help (the fastxgemm family), a standard add-on gets the same or more.

So our good news is mostly someone else's good news: **if cuOpt stalls, a short neighbourhood search around its best
solutions often helps.** That is practical advice, not a new method.

## A moving target
Our early, encouraging results were measured against cuOpt 26.08. Everything later ran on cuOpt 26.10 — and that is
when our gains faded. We now know why that release was different: from August 2026 the cuOpt team used Hiverge's
platform, in which AI agents propose, test and evolve algorithm code, and three resulting changes to cuOpt's CPU
feasibility-jump heuristic went into 26.10 (a new local-search move, more diverse starting points, and a SAT-style
start for hard binary problems; NVIDIA/cuopt #1738, #1953, #2049). They report an 8.45× better primal integral on the
MIPfeas benchmark than a year earlier ([Hiverge, 10 Dec 2026](https://hiverge.ai/blog/pushing-the-limits-of-nvidia-cuopt-performance-with-hiverge)).
That is exactly the job I-TREA II was built to help with: finding and improving feasible solutions quickly. We did not
compare 26.08 and 26.10 side by side, so this is a likely explanation rather than a measured one. The irony is not lost
on us: evolution applied to the solver's code beat our evolution applied to its solutions.

## What we take away
- **Measure against the simple alternative, not only the solver.** Beating a stalled solver is easy; beating the obvious
  add-on is the real test. We added that control late.
- **Check every solution independently.** cuOpt returned solutions that violated constraints on one instance; we
  reported it (cuOpt issue #2382). Several early "wins" disappeared once we checked.
- **Screen small, kill early.** Most of our routes died in one small, pre-registered screen. That saved weeks.
- **Speed is not quality.** Ten times more generations found nothing new.
- **Pin the version you compare against, and re-check when it moves.** A solver release can change the question.

Everything — decisions, runs, failures — is recorded in the project repository.

*Written with help from Claude Code (Anthropic), which ran the experiments and drafted this post.*
