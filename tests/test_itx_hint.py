"""D-024 (b) stage-1 hint (itrea.analysis.itx_hint) on synthetic runs (registered=None: the harness / base-hash check
is itx_report's own, tested there)."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from itrea.analysis import itx_hint as H

NAMES = [f"n{k:02d}" for k in range(15)]


def _runs(a9=0.5, a6=0.6, drop=(), status="completed", dup=None, **kw):
    out = []
    for n in NAMES:
        for k, lab in H.ARMS.items():
            if (n, k) in drop:
                continue
            row = dict(set=H.SET, seed=H.SEED, budget=H.BUDGET, arm=lab, instance=n, synthetic=False,
                       run_id=f"{n}__{lab}", status=status if k == "A9" else "completed", block_void=False,
                       gpu_void=False, pre_t0=False, pt_gams=a9 if k == "A9" else a6, run_hash=f"h{k}",
                       prereg_tag="prereg-v2", split="ext", base_hash="b", git_rev="g", n_inc_unchecked=0,
                       incumbents_missing="", inc_count_mismatch=False, n_inc_bad_t=0, n_inc_failed=0,
                       n_obj_mismatch=0)
            row.update(kw)
            out.append(row)
            if dup == (n, k):
                out.append(dict(row, run_id=row["run_id"] + "b"))
    return pd.DataFrame(out)


def rh(runs, skipped=frozenset(), exposed=frozenset()):
    return H.read_hint(runs, NAMES, set(exposed), set(skipped), None)


def test_hint_no_hint_and_boundary():
    r = rh(_runs(0.5, 0.6))
    assert r["verdict"] == "HINT" and r["with_exposed"]["ratio"] == pytest.approx(0.5 / 0.6)
    assert rh(_runs(0.58, 0.6))["verdict"] == "NO HINT"                  # 0.967 > 0.95
    assert rh(_runs(0.47, 0.5))["verdict"] == "HINT"                    # 0.94
    assert rh(_runs(0.48, 0.5))["verdict"] == "NO HINT"                 # 0.96


def test_exposed_and_failed_pairs_reported_beside():
    r = rh(_runs(0.5, 0.6, status="failed"), exposed={"n00", "n01"})
    assert r["with_exposed"]["n"] == 15 and r["without_exposed"]["n"] == 13
    assert r["kept_failed"] == {"A9": 15, "A6F": 0} and r["without_failed_pairs"] is None


def test_incomplete_prints_no_ratio():
    blk = f"n03__s{H.SEED}__{H.SET}"
    r = rh(_runs(drop={("n03", "A9"), ("n03", "A6F")}), skipped={blk})
    assert r["verdict"] == "INCOMPLETE" and "with_exposed" not in r and r["skipped_blocks"] == [blk]
    with pytest.raises(H.NoReading, match="kept arm"):                  # half a skipped block
        rh(_runs(drop={("n03", "A9")}), skipped={blk})
    with pytest.raises(H.NoReading, match="outside stage 1"):
        rh(_runs(), skipped={"zz__s2000__itx-t1"})


def test_duplicate_kept_runs_refused_like_stage_2():
    with pytest.raises(H.NoReading, match="2 valid runs"):              # itx_report.select never picks one
        rh(_runs(dup=("n02", "A9")))


def test_refusals():
    with pytest.raises(H.NoReading, match="no valid run"):
        rh(_runs(drop={("n03", "A9")}))
    with pytest.raises(H.NoReading, match="no valid run"):              # a block-void run is not taken
        rh(_runs(block_void=True))
    with pytest.raises(H.NoReading, match="more than one run_hash"):
        r = _runs()
        r.loc[0, "run_hash"] = "other"
        rh(r)
    with pytest.raises(H.NoReading, match="split"):
        rh(_runs(split="test"))


def test_silent_redraw_detected(tmp_path):
    p = tmp_path / "void.jsonl"
    a9 = H.ARMS["A9"]
    p.write_text("\n".join(json.dumps(d) for d in (
        dict(run_id="x", block="n01__s2000__itx-t1", arm=a9, status_before="void", reason="compiled_on_clock: c"),
        dict(run_id="y", block="n02__s2000__itx-t1", arm=a9, status_before="completed", reason="split block (resume)"),
        dict(run_id="z", block="n03__s2000__itx-t1", arm=a9, status_before="completed", reason="thermal: sibling"),
        dict(run_id="w", block="n04__s2001__itx-t4", arm="A9@other", status_before="completed",
             reason="split block"))) + "\n")
    assert H.silent_redraws(p, NAMES) == ["y: split block (resume)"]     # a thermal requeue is not a redraw
    assert len(H.requeues(p, NAMES)) == 3                                # another set's block is not stage 1


def test_stage1_names_are_the_registered_fifteen():
    assert len(H.stage1_names()) == 15
