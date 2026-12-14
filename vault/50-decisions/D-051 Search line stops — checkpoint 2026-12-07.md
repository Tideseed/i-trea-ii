# D-051 Search line stops — checkpoint 2026-12-07 (Berk Orbay, 2026-12-07; recorded by Claude Code)

**Status:** decided by Berk; **project closed 2026-12-07** (Berk: "Yes, close it out. Our findings are valuable, we may make a blog post and add some issues if worth it (and not mentioned before)."); open to a superseding decision on evidence.

## Decision
The search for a configuration in which I-TREA II helps cuOpt on hard instances stops here. No new runs, seeds or
re-reads. Reporting follows the roadmap Fable 5.2 drew the same day (closing note, status surfaces, record backfill;
anything public or external only on Berk's explicit yes per item).

Berk, 2026-12-07, after asking "Honestly would dragging on bring a breakthrough?" and reading the answer (probably not:
every gain over cuOpt came from the sub-MIP relay, the EA's own share is about a coin flip on one instance):
*"no let's put a checkpoint here. have fable 5.2 draw a roadmap on reporting and get on it"*.

## What is concluded
- **The aim (D-043) — "i-trea-ii helps cuopt tackle hardest problems better" — is not shown reliably.** Development
  results only; descriptive, never confirmatory.
- What helped a stalled cuOpt was a **relay**: cuOpt for 120 s, then 180 s of neighbourhood sub-MIPs (HiGHS, one
  thread) on its incumbents, against cuOpt alone for 300 s. Sub-MIP alone (no EA) did as well as EA + sub-MIP on most
  instances (D-048 phase B).
- The EA's own share is real on one instance only: on nag, partners made by EA operators are the only route to 1,200
  (7 of 14 cells vs 0 of 12 without the EA; cuOpt's partners proven empty), at ~19 % per 10 s sub-MIP try (D-050).
- fastxgemm (D-046, 8 of 8 pairs, 21–71 % below cuOpt alone's stalled value) stays the one family where the EA with
  warm start beats cuOpt alone without a sub-MIP.

## Deviations and owed items, closed as not done
- D-019's v1 and pre-registered part A's later looks were not delivered; this stop supersedes them.
- Owed reads left undone: the oracle re-read on cdma's checked incumbents; the clipped-start re-run (D-042 § 8).
- Pre-existing test failures are left as found (`test_every_configuration_hash_is_pinned`; two `test_itx_strata`
  rederive tests).

## Consequences
- Closing note: `vault/30-results/2026-12-07 Closing note — what helped a stalled cuOpt and what did not.md`.
- The W1 note and the `reports/` drafts stay unpublished (Berk: "we do not publish unless we could make i-trea-ii work").
- Public repository, external notes (cuOpt callback request, start-vector tolerance): Berk's call, item by item.

## Sealed (2026-12-13, Berk)
"so let's seal this checkpoint without a blog post. we might return to it so let's not archive". No blog post (the draft
in `reports/` stays as a record). The repositories stay active, not archived. Resuming means a new decision record that
supersedes this one; the starting points are the closing note, D-048 phase B/C, D-050 and the 2026-12-13 journal entry
(cuOpt 26.10's heuristics). cuOpt issues #2400 and #2401 stay open; replies are passed to Berk.
