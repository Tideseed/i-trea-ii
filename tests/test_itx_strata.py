"""D-021's instance sets (`itrea.analysis.itx_strata`, `tools/derive_mipfeas_strata.py`): the rules on synthetic
inputs, the committed `datasets/mipfeas_strata.csv` (since D-035 on GAMS's October column: its counts against D-035, the
26.08 columns beside against D-021, its sha256, a round trip) and — where the screening's run table and GAMS's two
archives are on disk — a re-derivation byte for byte."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from itrea import paths
from itrea.analysis import itx_strata as S
from itrea.benchmarks.references import SoluEntry

STRATA_SHA256 = "04b421521d12966054961216c2cf4eaa567e3216209c85ac335c576ced08dab8"   # 2026-11-03, D-035
# (the October column; the 26.08 file of 2026-10-12 was c0221d429f33, whose sets the `_2608` columns keep)


# the synthetic development and does-not-fit names the tests pass to derive(): never in a decision pool
_NOT_DECIDING = {1, 2, 50, 3, 4}                    # i001, i002, i050 (dev), i003, i004 (does_not_fit)


def _synthetic(n=233, seed=1, small_p05=False, p05_decide=None):
    """233 fake instances: GAMS cuOpt P spread over [0, 2], screening P(300), two without a screening run, five
    development instances, one =best= reference; a 26.08 table (September's column) beside. `small_p05`: only 4
    instances with P >= 0.5 (D-035's panel shortfall). `p05_decide`: exactly that many instances with P >= 0.5 among
    the ones that can decide (not i001 / i002 / i050 / i003 / i004)."""
    rs = np.random.default_rng(seed)
    names = [f"i{k:03d}" for k in range(n)]
    pc = np.round(rs.choice([0.001, 0.01, 0.05, 0.08, 0.2, 0.3, 0.6, 2.0], size=n), 6) + rs.random(n) * 1e-4
    pc = np.minimum(pc, 2.0)
    if small_p05:
        hi = np.flatnonzero(pc >= 0.5)
        pc[hi[4:]] = 0.3 + rs.random(len(hi) - 4) * 1e-4
    if p05_decide is not None:
        hi = [k for k in np.flatnonzero(pc >= 0.5) if k not in _NOT_DECIDING]
        assert len(hi) >= p05_decide
        drop = hi[p05_decide:]
        pc[drop] = 0.3 + rs.random(len(drop)) * 1e-4
    pi = pd.DataFrame({"cuopt": pc, "scip": rs.random(n)}, index=pd.Index(names, name="mps_name"))
    pi8 = pd.DataFrame({"cuopt-gb10": np.round(rs.choice([0.01, 0.2, 2.0], size=n), 6)},
                       index=pd.Index(names, name="mps_name"))
    pw = rs.random(n)
    p300 = {nm: float(p) for nm, p in zip(names, pw) if nm not in ("i007", "i100")}
    fallback = {"i007": 0.9, "i100": 0.1}
    solu = {nm: SoluEntry(nm, "best_known" if nm == "i100" else "opt", 1.0) for nm in names}
    return names, ["i001", "i002", "i050", "x_not_in_233"], pi, {nm: 1.0 for nm in names}, p300, fallback, solu, pi8


def test_rules_on_synthetic_inputs():
    names, dev, pi, z, p300, fb, solu, pi8 = _synthetic()
    df = S.derive(names, dev, pi, z, p300, fb, solu, does_not_fit=("i003", "i004"), exposed=("i001", "i005", "zz"),
                  pi_2608=pi8)
    r = df.set_index("name")
    assert list(df.columns) == list(S.COLUMNS) and list(df["name"]) == sorted(names)
    assert S.names_where(df, exposed=True) == ["i001", "i005"]                  # R33: a flag, no set changes
    assert S.derive(names, dev, pi, z, p300, fb, solu, does_not_fit=("i003", "i004"), pi_2608=pi8).drop(
        columns="exposed").equals(df.drop(columns="exposed"))
    # D-035: p_cuopt is the October column, the 26.08 one beside (NaN / False without September's table); neither
    # 26.08 column moves any set
    assert (r["p_cuopt"] == pi.loc[r.index, "cuopt"]).all()
    assert (r["p_cuopt_2608"] == pi8.loc[r.index, "cuopt-gb10"]).all()
    assert r["H_cu_2608"].equals(r["p_cuopt_2608"] >= 0.1)
    bare = S.derive(names, dev, pi, z, p300, fb, solu, does_not_fit=("i003", "i004"), exposed=("i001", "i005", "zz"))
    assert bare["p_cuopt_2608"].isna().all() and not bare["H_cu_2608"].any()
    assert bare.drop(columns=["p_cuopt_2608", "H_cu_2608"]).equals(df.drop(columns=["p_cuopt_2608", "H_cu_2608"]))
    assert r["H_cu"].equals(r["p_cuopt"] >= 0.1) and r["H_cu_p05"].equals(r["p_cuopt"] >= 0.5)
    assert r.loc["i007", "w_source"] == "gams-scip10" and r.loc["i007", "W_SCIP"]
    assert r.loc["i100", "w_source"] == "gams-scip10" and not r.loc["i100", "W_SCIP"] and not r.loc["i100", "r12"]
    assert (r["W_only"] == (r["W_SCIP"] & ~r["H_cu"])).all() and (r["E"] == ~(r["W_SCIP"] | r["H_cu"])).all()
    assert set(r.index[r["dev"]]) == {"i001", "i002", "i050"} and (r["unseen"] == ~r["dev"]).all()
    assert (r["decide"] == (r["unseen"] & ~r.index.isin(["i003", "i004"]))).all()
    # the samples: 10 per E quartile among E-decide, 10 + 10 panel among H_cu-decide, all disjoint from the list
    e = r[r["e_sample"]]
    assert len(e) == 40 and (e["E"] & e["decide"]).all() and sorted(e["e_quartile"].value_counts()) == [10] * 4
    pan = r[r["panel"]]
    assert len(pan) == 20 and (pan["H_cu"] & pan["decide"]).all() and (pan["t4"] & pan["t5"]).all()
    assert (pan.loc[pan["panel_group"] == "p05", "p_cuopt"] >= 0.5).all() and \
        pan.loc[pan["panel_group"] == "p01", "p_cuopt"].between(0.1, 0.5, inclusive="left").all()
    # quartiles: stable sort by P over E-decide, array_split in 4 -> each quartile's P range below the next one's
    qs = [r.loc[(r["e_quartile"] == q), "p_cuopt"] for q in range(1, 5)]
    assert all(qs[k].max() <= qs[k + 1].min() for k in range(3))
    # tiers
    t = r["tier"]
    assert (t[r["does_not_fit"]] == "").all() and (t[r["dev"] & ~r["does_not_fit"]] == "T3").all()
    assert (t[r["H_cu"] & r["decide"]] == "T1").all()
    assert set(r.index[t == "T2"]) == set(r.index[r["decide"] & (r["W_only"] | r["e_sample"])])
    assert (t != "").sum() == 233 - 2
    # deterministic: the same inputs give the same table; another seed another sample
    assert S.derive(names, dev, pi, z, p300, fb, solu, does_not_fit=("i003", "i004"),
                    exposed=("i001", "i005"), pi_2608=pi8).equals(df)
    other = S.derive(names, dev, pi, z, p300, fb, solu, does_not_fit=("i003", "i004"), seed=7)
    assert set(other.loc[other["e_sample"], "name"]) != set(e.index)
    with pytest.raises(ValueError, match="no screening run"):
        S.derive(names, dev, pi, z, p300, {}, solu)
    with pytest.raises(ValueError, match="233"):
        S.derive(names[:-1], dev, pi, z, p300, fb, solu)


def _replay_stream(r: pd.DataFrame, names, p05_draws: bool):
    """The panel D-021 R4 / D-035 draw, replayed on one default_rng(STRATA_SEED) stream from a derived table `r`
    (indexed by name): the E-sample's 4 quartile draws, then p05's 10 (only if `p05_draws`), then p01's 10."""
    rng = np.random.default_rng(S.STRATA_SEED)
    pool = sorted([n for n in names if r.loc[n, "E"] and r.loc[n, "decide"]], key=lambda n: r.loc[n, "p_cuopt"])
    for part in np.array_split(np.array(pool, dtype=object), 4):
        rng.choice(part, 10, replace=False)
    h = sorted([n for n in names if r.loc[n, "H_cu"] and r.loc[n, "decide"]], key=lambda n: r.loc[n, "p_cuopt"])
    p05 = np.array([n for n in h if r.loc[n, "p_cuopt"] >= 0.5], dtype=object)
    p01 = np.array([n for n in h if 0.1 <= r.loc[n, "p_cuopt"] < 0.5], dtype=object)
    got05 = set(rng.choice(p05, 10, replace=False).tolist()) if p05_draws else set(p05.tolist())
    return got05, set(rng.choice(p01, 10, replace=False).tolist())


def test_panel_draw_order_p05_then_p01_on_one_stream():
    """D-021 R4: the E-sample first, then p05's 10, then p01's 10, all from one default_rng(20261012) stream — pinned
    on a fixture where both groups draw (p05 and p01 both larger than 10), so swapping the groups' order fails."""
    names, dev, pi, z, p300, fb, solu, pi8 = _synthetic()
    df = S.derive(names, dev, pi, z, p300, fb, solu, does_not_fit=("i003", "i004"), pi_2608=pi8)
    r = df.set_index("name")
    pools = r[r["H_cu"] & r["decide"]]
    assert (pools["p_cuopt"] >= 0.5).sum() > 10 and pools["p_cuopt"].between(0.1, 0.5, inclusive="left").sum() > 10
    want05, want01 = _replay_stream(r, list(pi.index), p05_draws=True)
    assert set(r.index[r["panel_group"] == "p05"]) == want05 and set(r.index[r["panel_group"] == "p01"]) == want01
    # the other order (p01 first) gives another panel on this fixture, so the assertion above discriminates
    rng = np.random.default_rng(S.STRATA_SEED)
    pool = sorted([n for n in pi.index if r.loc[n, "E"] and r.loc[n, "decide"]], key=lambda n: r.loc[n, "p_cuopt"])
    for part in np.array_split(np.array(pool, dtype=object), 4):
        rng.choice(part, 10, replace=False)
    h = sorted(pools.index, key=lambda n: r.loc[n, "p_cuopt"])
    swapped01 = set(rng.choice(np.array([n for n in h if 0.1 <= r.loc[n, "p_cuopt"] < 0.5], dtype=object), 10,
                               replace=False).tolist())
    assert swapped01 != want01


def test_panel_group_of_exactly_ten_draws():
    """D-035's shortfall rule applies to FEWER than 10: a group of exactly 10 still draws (rng.choice(group, 10), all
    10 taken but the stream advanced), so the next group's draw is the one after it."""
    names, dev, pi, z, p300, fb, solu, pi8 = _synthetic(p05_decide=10)
    df = S.derive(names, dev, pi, z, p300, fb, solu, does_not_fit=("i003", "i004"), pi_2608=pi8)
    r = df.set_index("name")
    p05_pool = set(r.index[r["H_cu"] & r["decide"] & (r["p_cuopt"] >= 0.5)])
    assert len(p05_pool) == 10 and set(r.index[r["panel_group"] == "p05"]) == p05_pool
    with_draw = _replay_stream(r, list(pi.index), p05_draws=True)[1]
    without_draw = _replay_stream(r, list(pi.index), p05_draws=False)[1]
    assert with_draw != without_draw                                    # the fixture tells the two readings apart
    assert set(r.index[r["panel_group"] == "p01"]) == with_draw


def test_panel_shortfall_takes_all_without_a_draw():
    """D-035 § Addendum 2026-11-03 (the panel shortfall reading): a panel group with fewer than 10 takes all of them
    with no draw (no generator call), the other group draws its 10 from the same stream; the E-sample is drawn first
    and so is unchanged."""
    names, dev, pi, z, p300, fb, solu, pi8 = _synthetic(small_p05=True)
    df = S.derive(names, dev, pi, z, p300, fb, solu, does_not_fit=("i003", "i004"), pi_2608=pi8)
    r = df.set_index("name")
    p05_pool = set(r.index[r["H_cu"] & r["decide"] & (r["p_cuopt"] >= 0.5)])
    assert 0 < len(p05_pool) < 10
    assert set(r.index[r["panel_group"] == "p05"]) == p05_pool and (r["panel_group"] == "p01").sum() == 10
    c = S.counts(df)
    assert (c["panel p05"], c["panel p01"], c["panel"]) == (len(p05_pool), 10, len(p05_pool) + 10)
    # the p01 draw is the stream's next one after the E-sample, as when p05 draws (a group that draws consumes the
    # stream; one that takes all does not)
    rng = np.random.default_rng(S.STRATA_SEED)
    pool = sorted([n for n in pi.index if r.loc[n, "E"] and r.loc[n, "decide"]], key=lambda n: r.loc[n, "p_cuopt"])
    for part in np.array_split(np.array(pool, dtype=object), 4):
        rng.choice(part, 10, replace=False)
    h = sorted([n for n in pi.index if r.loc[n, "H_cu"] and r.loc[n, "decide"]], key=lambda n: r.loc[n, "p_cuopt"])
    p01 = np.array([n for n in h if 0.1 <= r.loc[n, "p_cuopt"] < 0.5], dtype=object)
    assert set(rng.choice(p01, 10, replace=False).tolist()) == set(r.index[r["panel_group"] == "p01"])


def test_write_read_round_trip(tmp_path):
    names, dev, pi, z, p300, fb, solu, pi8 = _synthetic()
    bare = S.derive(names, dev, pi, z, p300, fb, solu)                            # no 26.08 table: NaN round trip
    S.write_strata(bare, tmp_path / "bare.csv")
    assert S.read_strata(tmp_path / "bare.csv")["p_cuopt_2608"].isna().all()
    df = S.derive(names, dev, pi, z, p300, fb, solu, pi_2608=pi8)
    sha = S.write_strata(df, tmp_path / "s.csv")
    assert sha == S.file_sha256(tmp_path / "s.csv") and sha == S.write_strata(df, tmp_path / "t.csv")
    back = S.read_strata(tmp_path / "s.csv")
    for c in S.BOOL_COLUMNS:
        assert back[c].tolist() == df[c].tolist()
    assert np.allclose(back["p_cuopt"], df["p_cuopt"], rtol=0, atol=0)          # %.17g: exact
    assert np.allclose(back["p_cuopt_2608"], df["p_cuopt_2608"], rtol=0, atol=0)
    assert back["tier"].tolist() == df["tier"].tolist()


def test_committed_strata_file():
    """datasets/mipfeas_strata.csv (D-035, committed 2026-11-03): its sha256, D-035's counts, the tiers (T1 31, T2
    40 + 40, T3 104 + 15), the panel 5 + 10 (p05 short by 5, all taken), the 26.08 columns beside equal to D-021's sets
    (H_cu 75 / 64 decide) and how they overlap, the does-not-fit list off every tier, R12 on every instance but
    supportcase22."""
    p = paths.DATASETS / "mipfeas_strata.csv"
    assert S.file_sha256(p) == STRATA_SHA256
    df = S.read_strata(p)
    c = S.counts(df)
    for k, v in S.D035_COUNTS.items():
        assert c[k] == v, k
    assert (c["T1"], c["T2"], c["T3"], c["panel p05"], c["panel p01"]) == (31, 80, 119, 5, 10)
    h8 = df["H_cu_2608"]
    assert int(h8.sum()) == S.D021_COUNTS["H_cu"] and int((h8 & df["unseen"]).sum()) == S.D021_COUNTS["H_cu unseen"]
    assert c["H_cu_2608 unseen after the list"] == S.D021_COUNTS["H_cu unseen after the list"] == 64
    assert (c["H_cu decide, also in H_cu_2608"], c["H_cu decide, new since 26.08"],
            c["H_cu_2608 decide, left H_cu"]) == (30, 1, 34)
    assert S.names_where(df, decide=True, H_cu=True, H_cu_2608=False) == ["map16715-04"]
    assert S.names_where(df, decide=True, H_cu=True, panel=False, H_cu_p05=True) == []     # p05: all 5 in the panel
    assert S.names_where(df, does_not_fit=True) == sorted(S.DOES_NOT_FIT)
    assert set(df.loc[df["does_not_fit"], "tier"]) == {""}
    assert S.names_where(df, r12=False) == ["supportcase22"]
    assert sorted(df.loc[df["w_source"] == "gams-scip10", "name"]) == ["satellites2-40", "supportcase22"]
    # D-035's "printed beside" (D035_COUNTS above holds the counts): no solution only, the 26.08 H_cu (75 / 65 unseen)
    # and its overlap on the 233 (32 / 43 / 1), the scip-lab's 26 (14 in H_cu-unseen, all 26 in W_SCIP-unseen)
    assert (c["H_cu no solution"], c["H_cu no solution, decide"]) == (1, 1)
    assert sorted(df.loc[df["H_cu"] & (df["p_cuopt"] >= S.NO_SOLUTION), "name"]) == ["supportcase19"]
    assert (c["H_cu_2608"], c["H_cu_2608 unseen"]) == (75, 65)
    assert (c["H_cu, also in H_cu_2608"], c["H_cu_2608, left H_cu"], c["H_cu, new since 26.08"]) == (32, 43, 1)
    assert len(S.SCIP_LAB_HELDOUT) == 26 == len(set(S.SCIP_LAB_HELDOUT)) == c["scip-lab held-out"]
    assert (c["scip-lab held-out in H_cu unseen"], c["scip-lab held-out in W_SCIP unseen"]) == (14, 26)
    # R33's exposed instances (unchanged by D-035): the calibration sample (M4) and M3's probe — 37, 34 unseen, 31 in
    # the decision set (now T1 4, T2 12, T3 15), 184 decision instances without them, 27 of H_cu-unseen
    assert S.names_where(df, exposed=True) == list(S.exposed_names())
    assert (c["exposed"], c["exposed unseen"], c["exposed in the decision set"]) == (37, 34, 31)
    assert (c["decide without the exposed"], c["H_cu decide without the exposed"]) == (184, 27)
    ex = df[df["exposed"] & df["decide"]]
    assert ex["tier"].value_counts().to_dict() == {"T3": 15, "T2": 12, "T1": 4}
    assert sorted(ex.loc[ex["panel"], "name"]) == ["neos-3216931-puriri", "square47"]
    assert int(ex["e_sample"].sum()) == 5


def _tool():
    spec = importlib.util.spec_from_file_location("derive_strata", paths.ROOT / "tools" / "derive_mipfeas_strata.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_tool_prints_what_d035_says_is_printed_beside():
    """D-035 § Rules / § Disclosure: the derivation prints the "no solution" instances, the 26.08 H_cu with its overlap,
    the two GAMS-classed W_SCIP rows' class under the October and (given) September SCIP 10 rows, and the scip-lab's
    overlap with H_cu-unseen and W_SCIP-unseen (from the committed table; no archive needed)."""
    df = S.read_strata()
    text = "\n".join(_tool().beside_lines(df, {"satellites2-40": 1.0, "supportcase22": None}))
    assert "no solution only (GAMS's cuOpt found none): 1 — supportcase19; decision set 1" in text
    assert "H_cu at P >= 0.5 or none (H_cu_p05): 6, decision set 5" in text
    assert ("26.08 H_cu (H_cu_2608): 75 / 65 unseen / 64 decision; overlap with the October H_cu on the 233: in both "
            "32, only old 43, only new 1 (map16715-04); on the decision set: in both 30, only old 34, only new 1 "
            "(map16715-04)") in text
    assert ("satellites2-40 P(300) 1.0000 -> in W_SCIP; September's SCIP 10.0.1 row (Intel 285K): P(300) 1.0000 -> W "
            "(beside, not used)") in text
    assert ("supportcase22 P(300) 1.0000 -> in W_SCIP; September's SCIP 10.0.1 row (Intel 285K): trace not on "
            "disk") in text
    assert "in H_cu-unseen 14 of 31" in text and "in W_SCIP-unseen 26 of 62" in text and "in neither 0" in text
    assert "W_SCIP; September" not in "\n".join(_tool().beside_lines(df))       # no September class unless given


def test_kept_2608_strata_file():
    """datasets/mipfeas_strata_2608.csv = D-021's table of 2026-10-12 (the A0 job files were written from it): its
    sha256, D-021's counts and tiers, and it reads with its own p_cuopt / H_cu as the 26.08 columns; the committed D-035
    table's 26.08 columns equal it."""
    df8 = S.read_strata(S.STRATA_CSV_2608)
    assert S.file_sha256(S.STRATA_CSV_2608) == "c0221d429f3368c4181177cbd33b3b3717ddad8946bf712ca5440f6fc4ab35e5"
    c = S.counts(df8)
    for k, v in S.D021_COUNTS.items():
        assert c[k] == v, k
    assert (c["T1"], c["T2"], c["T3"], c["panel p05"], c["panel p01"]) == (64, 57, 109, 10, 10)
    assert df8["H_cu_2608"].equals(df8["H_cu"]) and df8["p_cuopt_2608"].equals(df8["p_cuopt"])
    df = S.read_strata()
    assert df["name"].tolist() == df8["name"].tolist()
    assert df["H_cu_2608"].tolist() == df8["H_cu"].tolist() and df["p_cuopt_2608"].tolist() == df8["p_cuopt"].tolist()
    for col in ("dev", "unseen", "W_SCIP", "does_not_fit", "decide", "exposed", "z_star", "p300_scip"):
        assert df[col].tolist() == df8[col].tolist(), col
    # which column p_cuopt holds is marked on the frame (itx-report names it, and has no 26.10 value for this one)
    assert df8.attrs["cuopt_source"] == S.CUOPT_SOURCE_2608 == "26.08" and df.attrs["cuopt_source"] == "26.10"


def test_gams_values_are_the_published_decimals():
    """GAMS's published P values are read round trip (`mipfeas.read_pi`): the strata file's p_cuopt / p_scip10 equal
    Python's float of each cell of the October archive's `cuopt` / `scip` columns, and p_cuopt_2608 each cell of
    September's `cuopt-gb10` — pandas' default parser missed 173 of 233 by up to 2.2e-16."""
    import csv
    from itrea.analysis.mipfeas import GAMS_DIR, GAMS_DIR_2610, read_pi
    if not (GAMS_DIR / "primalintegral.csv").exists() or not (GAMS_DIR_2610 / "primalintegral.csv").exists():
        pytest.skip("GAMS's archives are not on disk")
    pub8 = {r["mps_name"]: r for r in csv.DictReader(open(GAMS_DIR / "primalintegral.csv"))}
    pub = {r["mps_name"]: r for r in csv.DictReader(open(GAMS_DIR_2610 / "primalintegral.csv"))}
    pi8, pi = read_pi(), read_pi(GAMS_DIR_2610)
    assert all(float(pi8.loc[n, "cuopt-gb10"]) == float(pub8[n]["cuopt-gb10"]) for n in pub8)
    assert all(float(pi.loc[n, "cuopt"]) == float(pub[n]["cuopt"]) for n in pub)
    df = S.read_strata(paths.DATASETS / "mipfeas_strata.csv")
    assert all(p == float(pub[n]["cuopt"]) and q == float(pub[n]["scip"]) and p8 == float(pub8[n]["cuopt-gb10"])
               for n, p, q, p8 in zip(df["name"], df["p_cuopt"], df["p_scip10"], df["p_cuopt_2608"]))


def _archives_or_skip() -> Path:
    from itrea.analysis.mipfeas import GAMS_DIR, GAMS_DIR_2610
    runs = Path(os.environ.get("ITREA_STRATA_RUNS", paths.DATASETS / "runs.parquet"))
    if not runs.exists() or not (GAMS_DIR / "primalintegral.csv").exists() or \
            not (GAMS_DIR_2610 / "primalintegral.csv").exists() or \
            not (paths.DATA / "miplib" / "benchmark-v2.test").exists():
        pytest.skip("the screening's run table or GAMS's archive is not on disk")
    return runs


def test_rederive_equals_the_committed_file(tmp_path, capsys):
    """Skipped unless the screening's run table (ITREA_STRATA_RUNS or datasets/runs.parquet) and GAMS's two archives
    are on disk: the tool re-derives the committed file byte for byte, and prints D-035's "beside" lines — the two
    GAMS-classed rows under September's SCIP 10.0.1 row too (both W there as well)."""
    runs = _archives_or_skip()
    assert _tool().main(["--runs", str(runs), "--check"]) == 0
    out = capsys.readouterr().out
    assert "is identical" in out and S.file_sha256(paths.DATASETS / "mipfeas_strata.csv") in out
    for n in ("satellites2-40", "supportcase22"):
        assert (f"{n} P(300) 1.0000 -> in W_SCIP; September's SCIP 10.0.1 row (Intel 285K): P(300) 1.0000 -> W "
                "(beside, not used)") in out
    assert "no solution only" in out and "only new 1 (map16715-04)" in out and "in H_cu-unseen 14 of 31" in out
    assert "differs from D-035" not in out


def test_current_derive_reproduces_the_2608_table_from_september():
    """derive() as it stands, fed September's inputs (cuOpt 26.08's `cuopt-gb10` column as the cuOpt column, the
    Intel 285K SCIP 10.0.1 trace for the two rows without a screening run), gives D-021's 26.08 table
    (datasets/mipfeas_strata_2608.csv) on every one of its columns: the draw order (E-sample, p05, p01 on one stream,
    both groups drawing there) and the rules are unchanged by D-035. Skipped without the archives."""
    from itrea.analysis.mipfeas import GAMS_DIR, read_pi, read_z
    from itrea.benchmarks import references as R
    from itrea.experiments import make_jobs as MJ
    runs = _archives_or_skip()
    names = MJ.mipfeas_233(paths.DATA)
    pi = read_pi(GAMS_DIR).rename(columns={S.CUOPT_COL_2608: S.CUOPT_COL})
    z = read_z(GAMS_DIR)
    p300 = S.screening_p300(pd.read_parquet(runs), names)
    fb = {n: S.scip10_p300(GAMS_DIR, n, z[n], run=S.SCIP10_RUN_2608) for n in names if n not in p300}
    df = S.derive(names, MJ.development_names(), pi, z, p300, fb, R.read_solu(paths.DATA / "miplib" / "solu.txt"))
    old = S.read_strata(S.STRATA_CSV_2608)
    cols = [c for c in S.COLUMNS if not c.endswith("_2608")]
    got = df[cols].sort_values("name").reset_index(drop=True)
    for c in S.BOOL_COLUMNS:
        if c in cols:
            got[c] = got[c].astype(bool)
    want = old[cols].reset_index(drop=True)
    for c in cols:
        assert got[c].tolist() == want[c].tolist() or \
            (got[c].dtype.kind == "f" and np.array_equal(got[c].to_numpy(float), want[c].to_numpy(float),
                                                         equal_nan=True)), c


def test_a_round_tripped_2608_table_keeps_its_cuopt_source(tmp_path):
    """read_strata on a 26.08 table written back by write_strata (28 columns, p_cuopt == p_cuopt_2608 on every row)
    still says 26.08; the D-035 table says 26.10 (verification 2026-11-03)."""
    old = S.read_strata(S.STRATA_CSV_2608)
    assert old.attrs["cuopt_source"] == "26.08"
    S.write_strata(old, tmp_path / "rt.csv")
    assert S.read_strata(tmp_path / "rt.csv").attrs["cuopt_source"] == "26.08"
    assert S.read_strata().attrs["cuopt_source"] == "26.10"
