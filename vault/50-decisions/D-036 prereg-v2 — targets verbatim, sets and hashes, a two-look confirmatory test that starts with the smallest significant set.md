# D-036 prereg-v2 — targets verbatim, sets and hashes, a two-look confirmatory test that starts with the smallest significant set (2026-11-12, draft by the program coordinator, Claude Code (Anthropic Claude Fable 5.1))

**Status:** **binding since the tag `prereg-v2` (2026-11-17), with [[D-038 Part A with five cuOpt-weak instances — D-036 kept as registered, look 1 = the first 27]]; was a draft committed 2026-11-13.** Written 2026-11-12 22:0x–23:5x CET on Berk's answers of
2026-11-12 ~22:40 ("no idea about item 2, do the minimal statistically significant tests first for 3"). It becomes
prereg-v2 only when Berk has read § "Author items" and the tag `prereg-v2` is set; until then
[[D-002 Pre-registration — hypotheses, arms, analysis]] v3.1 (tag `prereg-v1`) and
[[D-021 Our own external benchmark standard (ITX-1) — equal footprint inside the Spark's thermal envelope]] stand.
Nothing in this record changes a number of [[D-019 v1 — deadline and performance target]]; it fixes which comparisons
decide, in what order the confirmatory instances run, and how two looks keep the registered error rate. One
independent read (GPT-6.1 Sol, reasoning high, cold, 2026-11-12 22:0x) is summarised in § "Independent read".
Issues: #32 (prereg-v2), #1 (pool freeze), #36 → [[D-037 One checker rule for every arm — 1e-6 everywhere, cuOpt's rejected incumbents counted, a 1e-5 sensitivity beside]].

## In one paragraph
v1 = arm A9 on `configs/frozen-v2.yaml` (byte-frozen since C1, D-033; unchanged on cuOpt 26.10, D-034 outcome (a)).
Two results are pre-registered: **part A**, the internal confirmatory test on unseen hard instances (T = 300 s, seeds
1000 / 1001), and **part B**, the external ITX-1 run (D-021, D-024's staging, D-035's sets). D-019's targets enter
verbatim (§ 1). Part A keeps D-019's two weak-set minima **co-primary** as an intersection–union test (both must hold
for "v1 passes"), and in addition pre-registers the **SCIP-side component verdict** as a named, narrower claim that is
reported whatever the joint verdict is (§ 2, decision 2). Part A runs in **two looks**: look 1 on the smallest set that
can reach significance under the registered test on both weak sets, look 2 on the whole registered set of 32 only if
look 1 is inconclusive on any co-primary endpoint; each look at one-sided α = 0.025 per endpoint, so the union bound
keeps the familywise rate at 0.05 (§ 3, decision 3). Before any part-A run: the pool freeze (#1, ≈ 199 screening
runs), the W_cuOpt labelling run, the checker rule (D-037), and the tag.

## 1 Targets — D-019, verbatim (nothing changed)

| | minimum (v1 passes) | target | stretch |
|---|---|---|---|
| unseen hard instances: A9 vs SCIP alone on W_SCIP | mean d > 0, 95 % CI > 0 | mean P −40 %, ≥ 70 % of W_SCIP improved | −55 % |
| unseen hard instances: A9 vs cuOpt alone on W_cuOpt | mean d > 0, 95 % CI > 0 | mean P −25 %, ≥ 60 % of W_cuOpt improved | −40 % |
| guard, all instances | mean d ≥ −0.05 against each solver alone | | |
| MIPfeas protocol (233 instances, 600 s) | A9's geo-mean ≤ our own cuOpt-26.10-alone geo-mean on the same GB10 | mean PI −25 % on the hard part (our cuOpt-alone PI ≥ 0.1 or no solution) and geo-mean −10 % | geo-mean ≤ 0.0274 (SCIPConc-11, published) |

The external row is read under ITX-1 (D-021 R19: the minimum = the ε-floored guard on the 218 ≥ −0.05 + solutions
found by A9 ≥ A6F's; the target = mean `pt_gams` ratio A9 / A6F on H_cu-unseen ≤ 0.75; every literal D-019 reading
printed beside). "95 % CI > 0" is read as the one-sided 97.5 % lower bootstrap bound > 0, which is the same statement.

## 2 Decision 2 — which comparisons decide part A

**Decided here: both weak-set minima stay co-primary (intersection–union: v1 passes part A only if both hold and the
guard holds); the SCIP-side comparison is also pre-registered as a *component verdict* with its own name, reported
whatever the joint verdict is.** The plan of 2026-11-12 recommended "SCIP-side primary, cuOpt-side secondary"; this
record does **not** take that, for the reasons below. Any change to the pass line itself is Berk's (§ "Author items" 1).

**Evidence (development, descriptive, tuned instances, D-031 / D-034):**
- vs SCIP alone on its 15 weak: 14 better / 0 worse, mean P 0.889 → 0.306 (−66 %), d +0.657 [+0.493, +0.803], p 0.0001
  (26.10); 12 / 0, d +0.499 [+0.323, +0.676] on 26.08.
- vs cuOpt alone on the fixed 11: 7 better / 4 worse, d +0.207 [+0.011, +0.412], Wilcoxon p 0.12 (26.10); 7 / 3,
  d +0.249 [+0.078, +0.441], p 0.027 on 26.08. cuOpt 26.10's own weak set among the 17 is 4 instances.
- Power of the registered test (Wilcoxon + bootstrap lower bound; one value per instance; simulation of 2026-11-12,
  script `tools/d036_power.py`; seed 20261112; "dev effect" = the development numbers above and therefore
  optimistic):

  | n (weak instances read) | SCIP side, dev effect (μ 0.66, σ 0.31) | SCIP side, half | SCIP side, quarter | cuOpt side, resampled dev d (12 values = the fixed 11 + glass4) | cuOpt side, normal (μ 0.21, σ 0.37) | null (μ 0, σ 0.35) |
  |---|---|---|---|---|---|---|
  | 6 | 0.90 | 0.39 | 0.13 | 0.09 | 0.13 | 0.02 |
  | 8 | 1.00 | 0.66 | 0.22 | 0.25 | 0.24 | 0.02 |
  | 10 | 1.00 | 0.82 | 0.31 | 0.35 | 0.34 | 0.02 |
  | 12 | 1.00 | 0.89 | 0.35 | 0.40 | 0.37 | 0.02 |
  | 16 | 1.00 | 0.96 | 0.46 | 0.60 | 0.54 | 0.02 |
  | 32 | 1.00 | 1.00 | 0.81 | 0.91 | 0.84 | 0.02 |

  (two-sided α 0.05 = one-sided 0.025; floor: the exact test cannot reject below n = 6 at this level, n = 8 at 0.01.)
  The per-look α of § 3 (one-sided 0.025) is this column.

**Why not "SCIP-side primary" after all.** The independent read (§ "Independent read") made the point that decides it:
the aim (D-013) is to help *both* solvers where each is weak, D-034's default under outcome (a) is "targets unchanged",
and choosing the stronger endpoint as the only decisive one *after* a favourable re-baseline is outcome-informed
selection even when the numbers stay verbatim — the pass definition and the scientific claim would narrow without the
record saying so. The table above says the same thing from the other side: the cuOpt-side endpoint has power ≈ 0.25 at
n = 8 and ≈ 0.85–0.9 only at n = 32 under the (optimistic) development effect, so a joint design will often end "not
established" on that side — a **false fail of the joint claim, not evidence of no benefit**. Both facts are stated
rather than hidden: the joint claim keeps its registered meaning, and the SCIP-side component claim is registered now
so that a SCIP-side pass with an inconclusive cuOpt side is a pre-specified, narrower result, not a rescue.

**Wording that enters prereg-v2 (verbatim):**
- "Part A's pass requires both superiority minima (A9 vs SCIP alone on W_SCIP; A9 vs cuOpt alone on W_cuOpt) and the
  all-instance guard against each solver alone. Failure of either superiority component means the joint claim is not
  established; it does not establish absence of benefit. Each component's estimate, interval, improved / worse counts
  and worst case are published whatever the verdict."
- "The SCIP-side component (A9 vs SCIP alone on W_SCIP) is also a pre-registered component claim, read by the same
  rule. A SCIP-side pass with an inconclusive or failed cuOpt side is reported as 'the coupling lifts SCIP's weak
  cases; the joint claim is not established' — never as a v1 pass. It isolates neither the EA's own contribution
  (cuOpt's incumbents are in the loop) nor a compute-matched effect (A9 uses 5 cores + the GPU, A0 one core)."
- "The cuOpt-side component is reported with D-019's target and stretch beside its minimum; an interval that overlaps
  zero is 'inconclusive', never a secondary pass."

## 3 Decision 3 — the confirmatory set: smallest significant set first, enlarge once by a fixed rule

**Registered population and freeze (D-002 §2, unchanged):** 32 test instances by the quota rule (MIPLIB
optimisation-hard 16, feasibility-hard 4, PGLib-UC 6, ML4CO item placement 6; every k-th by mean screening P(300) over
seeds 900 and 901; family split; the 17 development / class-probe instances excluded; P-degenerate instances kept out of
the P-scored strata), written to `datasets/hard_pool.csv` and tagged `pool-v1` **before** this record is tagged. The
freeze needs screening stage 2: 22 / 4 / 9 of the MIPLIB / PGLib / ML4CO candidates have a seed-901 run today
(`runs.parquet`, set `screen2`); ≈ 199 runs are owed (#1). D-010 §4's proposal of 16 is withdrawn by this design: the
first look is smaller than 16, the enlargement goes to the registered 32.

**Weak-set labels (before look 1, after the freeze):**
- W_SCIP ⊂ the 32: screening P(300) ≥ 0.5 on seeds 900 / 901 (mean), as D-013 / D-019.
- W_cuOpt ⊂ the 32: an A6F run on seed **902**, T = 300 s, on all 32 (D-021 § part A: no cuOpt screening exists;
  labelling on the evaluation seeds would bias the comparison). P(300) ≥ 0.5 = weak. ≈ 2.7 h of GPU runs.
- Both label sets are written into `datasets/hard_pool.csv` and hashed before look 1.

**Run order and the two looks.**
- The 32 are put in one seeded random order (`numpy.default_rng(20261112)`, strata interleaved as D-002 §6), fixed in
  the pool file.
- **Look 1 = the shortest prefix of that order that holds ≥ 8 W_SCIP instances and ≥ 8 W_cuOpt instances** (both
  endpoints must be readable at the same look). Expected 12–16 instances; the exact prefix is printed at the freeze. If
  the 32 hold fewer than 8 W_cuOpt instances, look 1 holds them all and the shortfall is printed (the cuOpt side is then
  read at its full n at look 1 and cannot grow).
- Every look-1 instance runs **× seeds 1000, 1001 × {A9, A0, A6F}** (A9 and A6F back to back on footprint F, AB/BA by
  hash, never split across windows; A0 in its own CPU blocks). The guard reads every look-1 instance.
- **Reading rule per endpoint at look 1:** one-sided Wilcoxon signed-rank on d_i (zero_method `wilcox`, exact) p ≤
  0.025 **and** the one-sided 97.5 % percentile-bootstrap lower bound of mean d_i > 0 (10,000 resamples over instances)
  = *supported*; whole 95 % interval below +0.05 = *negative*; whole interval below 0 = *arm worse*; otherwise
  *inconclusive* (D-002 §6's words). Guard: point estimate ≥ −0.05 against each solver alone over the look's instances.
- **Enlargement rule (fixed now):** look 2 runs **if and only if** at least one co-primary endpoint is *inconclusive* at
  look 1 and neither is *negative* or *arm worse*. Look 2 = the remaining instances of the 32, same seeds and arms;
  every endpoint is then read on **all 32** (look-1 instances included, no re-run) at the same one-sided 0.025 and
  97.5 % bound. There is no third look. Every verdict — the joint one and the SCIP-side component — is the **final look's** reading: if look 2 runs for one endpoint, the other endpoint's look-1 reading is superseded by its all-32 reading, never kept beside it. If both endpoints are *supported* at look 1, or either is *negative* / *arm
  worse*, the registered test is over; the remaining instances may still run for the guard and the descriptive readings
  (box time allowing), labelled "after the decision".
- **Error rate:** two looks at one-sided 0.025 each; the union bound gives ≤ 0.05 per endpoint over both looks whatever
  the dependence; the intersection–union structure needs no split across the two endpoints. A pass at look 2 is
  reported as "supported at look 2 (α 0.025 after an inconclusive look 1)". D-021 R21's "no interim looks" is amended
  for part A to exactly this one registered enlargement; part B keeps D-024's single futility-only look.
- **Why 8 and not the floor 6:** the exact test can reject at n = 6 only if all six d_i are positive; at n = 8 the
  SCIP-side power is 1.00 / 0.66 / 0.22 at the full / half / quarter development effect and the null rate 0.02, and 8
  is also the smallest n at which one loss leaves the test decidable (§ 2's table). The cuOpt side at n = 8 has power
  ≈ 0.25 at the development effect: look 1 can establish it only on a large effect, which is what "smallest
  significant set first" means; look 2 (n up to the W_cuOpt count among the 32, ≈ 0.85–0.9 at that effect) is the
  honest second chance.
- Seeds: two (D-002's 1000 / 1001). One seed would halve the GPU hours and add within-instance noise the simulation
  did not model; not taken.

**Box hours (GPU run hours → window-hours at the measured 0.55–0.81 efficiency; 8 s overhead per run; A0 on 4 CPU
lanes; daytime windows only, servers stopped):**

| step | runs | GPU run h | window-h | kind |
|---|---|---|---|---|
| pool freeze: screening stage 2 (#1) | ≈ 199 × 300 s on 6 lanes, 86 °C start gate | 0 | ≈ 4–5 | CPU window |
| W_cuOpt labels: A6F seed 902 on the 32 | 32 × 300 s | 2.7 | 3.5–5 | GPU |
| **look 1** (≈ 14 instances × 2 seeds × {A9, A6F}) | 56 GPU runs | ≈ 4.8 | ≈ 6–9 | GPU (1 window) |
| look 1 A0 | 28 × 300 s | 0 | ≈ 0.6 (+ in the CPU window) | CPU |
| **look 2** (≈ 18 instances × 2 seeds × {A9, A6F}) | 72 GPU runs | ≈ 6.2 | ≈ 8–11 | GPU (1–2 windows) |
| look 2 A0 | 36 × 300 s | 0 | ≈ 0.8 | CPU |
| **total, decided at look 1 / after look 2** | | 7.5 / 13.7 | **≈ 15–20 / 23–31** | |

For comparison the plan of 2026-11-12 budgeted ≈ 15 window-hours for 16 × 2 seeds and ≈ 30 for 32.

## 4 What else prereg-v2 fixes (pointers; each already decided or proposed where named)
- **Frozen configuration:** `configs/frozen-v2.yaml`, EA hash `835c7c5a249c`, A9 run hash under ext `f345de0ab936`;
  byte-identical since 2026-10-16 (D-033); unchanged on 26.10 (D-034). `frozen-e2` of D-002 = this file (AGENTS.md
  "Terms"). cuOpt **26.10** in `~/venvs/itrea-cuopt2610`-style separate environment; jobs carry `cuopt: "26.10"`.
- **Part B sets:** `datasets/mipfeas_strata.csv`, sha256
  `04b421521d12966054961216c2cf4eaa567e3216209c85ac335c576ced08dab8` (D-035): H_cu 33 / **31 decision**, W_SCIP 74 /
  62 unseen, W-only 40, E 144 decision, E-sample 40, panel 15 (p05 5 + p01 10, no-draw reading of the shortfall, D-035
  addendum), tiers T1 31 / T2 80 / T3 119, exposed 37 (4 in the 31). Berk 2026-11-03: "Keep the rule, n = 31".
- **Part B power proxy at n = 31 (D-035, printed as required):** bootstrap SE of the ratio of mean P between two GAMS
  cuOpt runs, P(95 % upper bound < 1) at a true ratio 0.75 — proxy 26.04 vs 26.08: rel. SE 0.054, ≈ 1.00; proxy
  B200 vs GB10 (both 26.10): rel. SE 0.124, **≈ 0.64**. "Point ratio ≤ 0.75 at a true −25 %" stays about one half at
  any n (D-021 R22). W_SCIP-unseen n = 62: 80 %-power detectable mean d ≈ 0.14 at σ ≈ 0.40.
- **Part B staging** (D-024, Berk's "Yes, stage it"): stage 1 = the 15-instance panel (D-035) + the 5 H_cu-unseen
  no-solution instances × {A9, A6F} at seed 2000 under `itx1`, A0 beside; hint = ratio of means ≤ 0.95, futility-only;
  guard-only stage runs whatever the hint says; A0 on the 71 (map16715-04's A0 owed first, D-035 addendum).
- **Part A harness (D-021 § part A, proposed [Berk] there, confirmed at the tag):** A6F as "cuOpt alone"; the same
  harness settings as part B (R13–R15, R23–R29: cuOpt MIP gaps 0, RMM 24 GB, the void causes of D-002 §6 + D-021);
  R12's stop **not** applied (secondaries need whole trajectories); live A2F control **not run** in look 1 (box time),
  optional after look 2.
- **Sealing and exposure (D-021 R33 + D-035 disclosure):** no A9 outcome on an unseen instance has been run or read;
  the 32 may overlap part B's sets (both unseen; stated, not avoided); confirmatory instances that are in R33's exposed
  list (A6F outcomes exposed by the 26.08 calibration / memory probe) are reported with and without; the SCIP lab's
  26 SCIP-alone runs of 2026-10-31 are listed with their overlap and count as **not seen** (SCIP alone, no I-TREA arm,
  no design choice); the A0 runs already done on H_cu ∪ W_SCIP stand (R33: validity only, SCIP harness hash unchanged).
- **Checker:** D-037's one rule (1e-6 for every arm) is in force for every part-A and part-B run; its sensitivity
  column is reported beside.
- **Reporting:** D-002 §4's secondaries, D-021 R34–R36, counts "n of N" when incomplete; development numbers never
  pooled with confirmatory ones; every aggregate names set, look, seeds, clock.
- **Metric floor:** part A keeps D-002's d_i floor 10⁻³ unless Berk takes D-021's proposed ε = 0.2 at T = 300 (§ Author
  items 3) — a floor change changes d and is not taken here.

## 5 Prerequisites before the tag, in order
1. #1 pool freeze (screening stage 2 ≈ 199 runs, CPU window; `itrea pool-freeze`; `hardset.py` reads the two exclusion
   lists — checked 2026-10-10 that it did not yet; **re-checked 2026-11-13: still not — `hardset.select` must read
   `datasets/dev_set.csv` + `classprobe_set.csv` and write the `default_rng(20261112)` run order of § 3; code owed, in a
   worktree, after the screening pool has ended**). Stage 2 started 2026-11-13 (CPU window; progress in the journal).
2. D-037 settled (one checker rule) and its tests passing.
3. map16715-04's A0 run (part B) — **done 2026-11-12** (journal 2026-11-12: SCIP alone reached z* = −111 at 309.8 s;
   enters `runs.parquet` at the next `itrea build-runs`).
4. `tools/paper_tables.py --check` — **passes since 764a85a (re-run 2026-11-13: rc 0, every table `ok`)**; the ca
   provisional-reference drift (≤ 4e-4 on one instance) is printed by the check, not a deviation.
5. The W_cuOpt labelling run (A6F seed 902 on the 32) and the pool file's hash.
6. Berk's answers to § Author items; then `git tag prereg-v2` on the commit that holds this record, D-037, the pool file
   and the strata file.

## Independent read (GPT-6.1 Sol, reasoning high, one shot, 2026-11-12 22:0x; input = an anonymised evidence pack
with the targets, the development numbers, D-035's proxy table and the three options; output 9 KB)
- **Recommended A: both weak-set minima co-primary as an intersection–union test**, against the plan's B. Reasons taken
  into this record: the aim is "help both"; D-034's favourable-gate default was "targets unchanged"; making only the
  stronger endpoint decisive after a favourable re-baseline is outcome-informed selection even with the numbers
  verbatim ("the pass definition and the scientific claim are narrowed"); a point-estimate guard is not a
  non-inferiority demonstration; B's pass would not isolate the EA's contribution nor a compute-matched effect.
- It allowed B only "as an explicitly amended, narrower claim" with a disclosure sentence — taken here as the
  pre-registered SCIP-side *component* claim (§ 2 wording), not as the pass line.
- Two looks: register overall α 0.05 with 0.025 per look per endpoint, one-sided signed-rank p ≤ 0.025 and the
  one-sided 97.5 % bootstrap lower bound > 0, both endpoints judged at the same look; the union bound covers the
  dependence; no split across endpoints — taken verbatim (§ 3).
- Its warnings kept as rules: instances, not seeds, are the units; both-at-P = 1 instances are zero effects under the
  formula (D-002 §6 excludes them from the P comparison and reports them under time to first feasible — the D-002 rule
  stands and the count is printed); "the smallest sample permitting significance is not a power calculation" (hence
  § 2's table); the external proxies cannot stand in for part A's power (they are printed for part B only).
- Not taken: nothing. Rounds used: 1 of 2.

## Author items (Berk; nothing below is decided here; none blocks the prerequisites of § 5)
**Answered 2026-11-15 (Berk: "ok", to: freeze the dry-run pool as `pool-v1`, run the W_cuOpt labelling in a daytime
window, keep the drafted defaults):** item 2 = **8** weak instances per side; item 3 = D-021's two part-A changes
**accepted** (ε = 0.2 floor on d at T = 300; live A2F control); item 4 = **pool freeze and W_cuOpt labelling first**, then
part B stage 1, then look 1. Item 1 was answered 2026-11-13.
1. **Pass line for part A — answered 2026-11-13 ~10:20 (Berk: "Let's keep the progress"; decision 1 = keep both minima
   co-primary as drafted).** § 2 stands as the pass line; the SCIP-side component claim stays registered beside it.
2. Look-1 size: 8 weak instances per side (power table § 2). Alternatives: 10 (≈ +2 window-hours) or the floor 6.
3. D-021's proposed part-A changes (ε = 0.2 floor on d at T = 300; live A2F control): confirm or decline at the tag.
4. Box order to 11-30 under decision 1 (v1 holds the box): the pool-freeze CPU window and the W_cuOpt labelling can go
   first (≈ 8–10 window-hours together) or after part B's stage 1 (≈ 15 window-hours). Default here: pool freeze first
   (it is CPU-only and unblocks the tag), then part B stage 1, then look 1.
