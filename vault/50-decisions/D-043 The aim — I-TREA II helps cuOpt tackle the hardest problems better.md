# D-043 The aim — I-TREA II helps cuOpt tackle the hardest problems better (2026-11-25, Berk)

**Status:** decided by Berk, open to a superseding decision on evidence. Narrows D-007 and D-013 for all new work.

## Decision
Berk, 2026-11-25, verbatim: *"once again our aim is to show 'i-trea-ii helps cuopt tackle hardest problems better' not
'i-trea-ii is better'"*. Earlier the same day: *"our original claim was I-TREA II helps tackle hard problems with cuopt"*,
*"we know scip is much worse than cuopt"*, *"we don't consider scip a good solver especially compared to cuopt. so large
improvements are not that significant as good news"*, *"you don't need 162 experiments to conclude something is not working"*.

1. **The claim** is about cuOpt: cuOpt with I-TREA II against cuOpt alone (same footprint, and cuOpt alone on the
   whole machine), on the **hardest** instances, i.e. where cuOpt alone struggles.
2. **What counts as help:** a feasible solution where cuOpt alone finds none; a first feasible solution much earlier;
   a clearly better primal integral or final gap, larger than cuOpt alone's own run-to-run spread.
3. **Out of scope as good news:** I-TREA II alone; any result against SCIP alone (A9 vs A0). Report them, if at all,
   as context, never as a headline.
4. **Method:** screen with small seeded samples and short budgets, reject early what does not show promise; know
   cuOpt alone's noise (replicates) before trusting a difference.

## Consequences
- Every result note, report and message to Berk leads with the comparison against cuOpt alone.
- The registered part-A SCIP-side test stays reported as registered (D-036), but it is not evidence for this aim.
- Screening design: D-042 (draft, Fable 5.2 review, 2026-11-25).
