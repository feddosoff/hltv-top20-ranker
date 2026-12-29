"""Verification tests for model v2 and non-modification of v1 artifacts."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import model_v2 as m2  # noqa: E402
import optimize_contest_v2 as oc2  # noqa: E402

DATA = ROOT / "data"


def test_v1_backups_exist_and_match() -> None:
    assert (ROOT / "report.md").exists()
    assert (ROOT / "report_v1.md").exists()
    assert (ROOT / "prediction_v1.json").exists()
    assert (ROOT / "report.md").read_bytes() == (ROOT / "report_v1.md").read_bytes()
    assert (DATA / "contest_2026.json").read_bytes() == (ROOT / "prediction_v1.json").read_bytes()


def test_official_tiers_complete() -> None:
    for yr, expected_n in ((2024, 16), (2025, 24), (2026, 24)):
        d = m2.load_json(DATA / f"event_tiers_v2_{yr}.json")
        assert len(d["events"]) == expected_n
        assert all(e["tier"] in ("major", "super_elite", "elite", "big", "medium") for e in d["events"])
        assert all(e["has_event_stats"] for e in d["events"]), f"{yr}: missing event_stats"


def test_evp_rank_and_vp_coverage() -> None:
    for yr in (2024, 2025, 2026):
        aw = m2.load_json(DATA / f"awards_v2_{yr}.json")
        evps = [a for a in aw["awards"] if a["kind"] == "evp"]
        vps = [a for a in aw["awards"] if a["kind"] == "vp"]
        assert len(evps) > 0 and all(a.get("evp_rank") is not None and a["evp_rank"] >= 1 for a in evps)
        assert len(vps) > 50


def test_v2_weights_constraints_and_caps() -> None:
    w_obj = m2.load_weights()
    assert w_obj["train_years"] == [2024, 2025], "2026 must NEVER be in v2 train_years!"
    w = w_obj["weights"]
    for a, b, ratio in m2.ORDER_CONSTRAINTS:
        assert w[a] >= ratio * w[b] - 1e-6, f"violated {a} >= {ratio}*{b}"
    for f, (lo, hi) in zip(m2.FEATURES, m2.feature_bounds()):
        assert lo - 1e-9 <= w[f] <= hi + 1e-9, f"{f}={w[f]} outside [{lo}, {hi}]"
    # Team titles caps strictly respected
    assert w["major_titles"] <= 1.5 + 1e-9
    assert w["elite_titles"] <= 0.8 + 1e-9


def test_v2_prediction_integrity() -> None:
    pred = m2.load_json(ROOT / "prediction_v2.json")
    assert len(pred["slots"]) == 20
    assert len({s["player_id"] for s in pred["slots"]}) == 20
    assert [s["slot"] for s in pred["slots"]] == list(range(1, 21))
    df_p = pd.read_csv(DATA / "prob_matrix_2026_v2.csv")
    P = df_p[[f"p_slot_{k}" for k in range(1, 21)]].to_numpy()
    assert P.sum(axis=1).max() <= 1.0 + 1e-5
    assert np.allclose(P.sum(axis=0), 1.0, atol=1e-4)


def test_v2_beats_v1_oos_both_years() -> None:
    w1 = m2.load_json(DATA / "weights.json")["metrics"]
    w2 = m2.load_weights()["metrics"]
    assert w2["oos_2024"]["contest_points"] > w1["oos_2024_fit2025"]["contest_points"]
    assert w2["oos_2025"]["contest_points"] > w1["oos_2025_fit2024"]["contest_points"]
    assert w2["oos_2024"]["kendall_tau"] > w1["oos_2024_fit2025"]["kendall_tau"]
    assert w2["oos_2025"]["kendall_tau"] > w1["oos_2025_fit2024"]["kendall_tau"]


def main() -> None:
    tests = [
        test_v1_backups_exist_and_match,
        test_official_tiers_complete,
        test_evp_rank_and_vp_coverage,
        test_v2_weights_constraints_and_caps,
        test_v2_prediction_integrity,
        test_v2_beats_v1_oos_both_years,
    ]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"OK   {t.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {t.__name__}: {exc}")
    print(f"итог v2: {len(tests) - failed} из {len(tests)} прошли")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
