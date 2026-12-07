import io
p="vault/50-decisions/D-048 EA improvement roadmap — speed and search (Fable 5.2, 2026-12-03, draft).md"
s=open(p,encoding="utf-8").read()
def rep(a,b):
    global s
    assert s.count(a)==1, (s.count(a), a[:60])
    s=s.replace(a,b)
def line_starting(prefix):
    i=s.index(prefix); j=s.index("\n",i); return s[i:j]
# S3: drop pb-grow22 as lane-count evidence
rep(" pb-grow22: 103 s against 68 s. So the GPU", " So the GPU")
# Q2 meaning of r1_dmed
rep("the 26 protected members are identical in their integer part and differ in continuous\nvalues (cuOpt's successive incumbents).",
    "`r1_dmed` is the median share of integer variables in which a member differs from the best one\n(`elite.elite_spread`), so the 26 protected members are identical to the best in every integer variable on bts4-cta and\nin all but at most 4 of 547 on hgms30; they differ in continuous values (cuOpt's successive incumbents).")
# S6 keep rule
rep("The baseline arm is run\nonce in the first window; an adopted item becomes the next baseline. **Keep rule, the same for every item:** its own\nmechanism check passes, and no instance ends more than 1 % worse than the baseline's checked value, and fastxgemm\nand hgms30 still beat their D-046 / D-047 comparators. A speed item with no better value is still kept (it buys\ngenerations for the next item); a search item needs a better checked value on ≥ 1 instance and none worse.",
    "The baseline arm is run\n**twice** in the first window (36 min): the same-seed spread was never measured (D-045 lists it as outstanding) and\nfastxgemm's two seeds differ by about 30 %. Band per instance = max(1 %, the spread of the two baseline runs). An\nadopted item becomes the next baseline. **Keep rule, the same for every item:** the item is judged on its own\nmechanism measure (named in its row: a time, a count or a rate, not the final value), and it is kept if that measure\npasses and no instance ends worse than the baseline by more than its band. A better checked value at one seed is\nreported beside and decides nothing.")
# Step P edits
rep("- **Calls:** `FJGpu.run(X, horizon=1024, cap_s=10)` so every lane does the same steps and seconds per step compare.\n  Baseline (k = 256, armed, `row_scan_cap` 0, 128 threads, default budget), then one variable at a time: k = 32,\n  128, 1,024; not armed; `row_scan_cap` 1,024 and 4,096; threads 32 and 256; `mem_budget_bytes` 4 GiB = 10 calls ×\n  4 instances, each ≤ 10 s. Read `last_profile` (per-launch steps and seconds), `chunk`, `launches`.",
    "- **Calls:** `FJGpu.run(X, horizon=1024, cap_s=10)`. The reading is **seconds per lane step from `last_profile`**\n  (per-launch cumulative steps and seconds), never seconds per call: the cap cuts armed bts4-cta near 890 steps.\n  Every call of the sweep runs in **one chunk** (`mem_budget_bytes` large enough for its k: hgms30 needs 6.8 MB per\n  lane, 7 GB at k = 1,024; at the default budget k = 256 is 2 chunks and k = 1,024 is 7, which would make the lane\n  sweep unreadable). Baseline (k = 256, armed, `row_scan_cap` 0, 128 threads, one chunk), then one variable at a\n  time: k = 32, 128, 1,024; not armed; `row_scan_cap` 1,024 and 4,096; threads 32 and 256; the default 1 GiB budget\n  (chunked, for R5) = 10 calls × 4 instances, each ≤ 10 s. Also read `chunk`, `launches`.\n- **Memory:** `MemoryMax` does not charge GPU memory on GB10 (AGENTS.md), so the tool sets the CuPy pool limit\n  itself (12 GB, the EA's) and the lease is claimed with `--mem 14`; the scope's cap covers the host side only.")
rep("--threads 32,128,256 --mem-gb 1,4 --horizon 1024", "--threads 32,128,256 --one-chunk --also-default-budget --pool-gb 12 --horizon 1024")
rep("| `chunk` < k on hgms30, and 4 GiB halves the call | R5 |", "| `chunk` < k on hgms30 at the default budget, and one chunk is ≥ 1.5× faster per lane step | R5 |")
# R1 row
old=line_starting("| **R1** |")
rep(old, "| **R1** | LP decode starts at t0: new config = baseline + `repair.lp_decode_gate: none` (the value exists) | Q1: gate at 65.7 s / 66.0 s; hgms30's whole gain waits for it | measured from the end of generation 0 (hgms30 11.1 s, fastxgemm 34.9 s; R13 shortens that, not R1): first LP-decode incumbent within 20 s of it on hgms30 (was 69 s after) and within 25 s on fastxgemm (was 52 s after) | S6; mechanism measure = that delay, with `gate_open` at t ≤ 1 s; priming solve time and the root LP's wall time reported (they share cores 1–3) | 1 h, config only | the root LP and the decode worker contend on the three A725 cores (R2 of D-026 was that); if priming exceeds 20 s, R1b | B |")
# R3a row
old=line_starting("| **R3a** |")
rep(old, "| **R3a** | `_after_survival`: skip the shortfall fill while it cannot work — after 3 consecutive fills with 0 admitted, no fill for the next 10 generations, then one trial fill (`seeding.shortfall_backoff`, late default off). Repairing them with the cutoff disarmed is not proposed: it still pays the call, and D-045 \"Next step\" predicts it only refills with infeasible rows | S3: pb-grow22 106 s and cdma 75 s for 0 admitted | pb-grow22 and cdma: immigrant seconds −80 %, generations ×1.6–2.5 | unit test on a toy whose immigrants are all dropped; mechanism measure = seconds in the `immigrants` phase; S6 + pb-grow22 and cdma as two extra runs (6 min) | 0.5 day | the population stays below P on those instances (it does today as well: 26 and 143 of 256) | B |")
# R4 row
old=line_starting("| **R4** |")
rep(old, "| **R4** | repair clock without evidence of gains: after `min_gens` post-feasible generations with zero material gain at every level, jump once to the first ladder level below the median steps of the lanes that stopped by themselves (2^9 at today's ≈ 1,000), then one level down per further `min_gens` gain-free generations to the floor 2^7 (the level the clock chose where gains exist: fastxgemm, stockholm); \"none\" is probed as today (`repair_clock.no_gain: stay \\| descend`, late default `stay`). One level at a time from \"none\" would not work: levels 2^16–2^10 cut nothing when lanes stop near 1,000 steps, and bts4-cta, cdma, nag and hgms30 run only 10–27 generations | S2: 93–100 % stall at ≈ 1,000 steps; `_choose` needs gains | lane steps per generation ÷2 from generation 6 and ÷8 from generation 16; generations ×2–4 on nag, hgms30, cdma within 180 s (more once R3 removes the second call) | unit tests on `RepairClock` with synthetic call records (CPU); S6; mechanism measure = median lane steps and generations | 1 day | on instances whose only gains come late in a lane, shallow lanes lose them: the probe at \"none\" is the guard, and P's \"last decrease\" counter says how often that is | B |")
# R3b: note horizon
# order line
rep("P → R1 → R2 → R3a → R4 → R5 (the first five after the profile; all configuration or host-side)", "P → R1 → R2 → R3a → R4 → R5 (the first five after the profile; all configuration or host-side; R1 does not depend on P and can share its window)")
# predictions
rep("- R1 is the largest single gain for the aim: hgms30 unchanged in value (it is already within 0.3 % of the best\n  known) but 60 s earlier; fastxgemm lower than 23,084 at s3002.",
    "- R1 is the largest single gain for the aim: hgms30 unchanged in value (it is already within 0.3 % of the best\n  known) but about 50 s earlier; fastxgemm's LP decode starts about 30 s earlier. Whether fastxgemm ends lower is\n  inside the seed spread and is not predicted.")
rep("- R2 + R3 + R4 + R5 together: bts4-cta 10 → ≥ 100 generations, hgms30 27 → ≥ 80, nag 20 → ≥ 80.", "- R2 + R3 + R4 + R5 together: bts4-cta 10 → ≥ 60 generations, hgms30 27 → ≥ 80, nag 20 → ≥ 60.")
# Rule 1
rep("1. **Class A changes are bit-identical.** On the toy runs (`itrea.benchmarks.toy`, CPU backend, fixed seed, fixed\n   `max_gens`) `ea.genealogy.npz` and the incumbent log are byte-equal before and after;",
    "1. **Class A changes are bit-identical.** The reference exists: `tests/_engine_reference.py` (three toys, 12\n   generations, compared column by column against `tests/fixtures/engine_reference_disabled.npz`; `t_first`, the wall\n   clock, is not compared) passes unchanged, and so does a second deterministic toy run of the changed path itself\n   (repair clock off, `continuous: auto`, the LP point delivered at t0, fixed `max_gens`: the clock and the LP-decode\n   replies are timing-driven and cannot be compared byte for byte), on every non-time column;")
# quota
rep("15 min (P) + 18 min\n   (baseline) + 5 × 18 min ≈ 2 h", "15 min (P) + 36 min\n   (baseline twice) + 5 × 18 min + 6 min (R3a's two extra runs) ≈ 2.5 h")
rep("`tests/test_fj_gpu.py` (test names and the throughput test);", "`tests/test_fj_gpu.py` (test names and the throughput test), `tests/_engine_reference.py` (head), `elite.elite_spread`;")
open(p,"w",encoding="utf-8").write(s)
print("ok")
