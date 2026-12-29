"""Monte Carlo contest optimiser for model v2 (+5 exact, +3 within +-2, 0 otherwise).

Calibrates editorial noise sigma strictly via LOYO on train_years (2024 & 2025).
Never touches v1 files.

Outputs:
  data/contest_2026_v2.json
  data/prob_matrix_2026_v2.csv
  prediction_v2.json (at project root)
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import model_v2 as m2

ROOT = m2.ROOT
DATA = m2.DATA
CONTEST_V2_JSON = DATA / "contest_2026_v2.json"
PROB_V2_CSV = DATA / "prob_matrix_2026_v2.csv"
PREDICTION_V2_JSON = ROOT / "prediction_v2.json"

N_SIM = 10000
SEED = 2026
WEIGHT_SD = 0.175
WEIGHT_FLOOR = 0.05
SIGMA_GRID = [round(float(x), 1) for x in np.arange(0.1, 5.0 + 1e-9, 0.1)]
RANK_CAP = 30
SLOTS = 20


def simulate_ranks(X: np.ndarray, w: np.ndarray, sigma: float,
                   n_sim: int = N_SIM, seed: int = SEED) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n, f = X.shape
    W = np.maximum(WEIGHT_FLOOR, w[None, :] * rng.normal(1.0, WEIGHT_SD, size=(n_sim, f)))
    S = X @ W.T + sigma * rng.normal(size=(n, n_sim))
    order = np.argsort(-S, axis=0)
    ranks = np.empty((n, n_sim), dtype=np.int64)
    values = np.broadcast_to(np.arange(1, n + 1, dtype=np.int64)[:, None], (n, n_sim))
    np.put_along_axis(ranks, order, values, axis=0)
    return ranks


def base_ranks(scores: np.ndarray) -> np.ndarray:
    order = np.argsort(-scores, kind="stable")
    rk = np.empty(len(scores), dtype=np.int64)
    rk[order] = np.arange(1, len(scores) + 1)
    return rk


def calibrate_sigma(weights: dict) -> dict:
    """Choose sigma so simulated mean |rank - base_rank| of actual top-20 matches observed LOYO OOS."""
    train_years = weights["train_years"]
    data, obs = {}, {}
    for yr in train_years:
        yd = m2.build_year(yr, use_actual=True)
        w = m2.weights_vector(weights["weights_loyo"][str(yr)])
        base = base_ranks(yd.X @ w)
        act = np.array([yd.index[pid] for pid in yd.actual])
        actual_rank = np.arange(1, SLOTS + 1)
        obs[yr] = float(np.mean(np.abs(np.minimum(actual_rank, RANK_CAP) - np.minimum(base[act], RANK_CAP))))
        data[yr] = (yd, w, base, act)
    obs_avg = float(np.mean(list(obs.values())))

    grid = []
    for sigma in SIGMA_GRID:
        sim = {}
        for yr, (yd, w, base, act) in data.items():
            ranks = simulate_ranks(yd.X, w, sigma)
            dev = np.abs(np.minimum(ranks[act], RANK_CAP) - np.minimum(base[act], RANK_CAP)[:, None])
            sim[yr] = float(dev.mean())
        sim_avg = float(np.mean(list(sim.values())))
        grid.append({
            "sigma": sigma,
            "sim_by_year": {str(y): sim[y] for y in train_years},
            "sim_avg": sim_avg,
            "abs_gap": abs(sim_avg - obs_avg),
        })
    best = min(grid, key=lambda r: r["abs_gap"])
    return {
        "sigma": best["sigma"],
        "observed_oos_mean_abs_dev": {**{str(y): obs[y] for y in train_years}, "avg": obs_avg},
        "simulated_mean_abs_dev_at_sigma": {**best["sim_by_year"], "avg": best["sim_avg"]},
        "rank_cap": RANK_CAP,
        "n_sim": N_SIM,
        "seed": SEED,
        "grid": grid,
    }


def expected_matrix(P: np.ndarray) -> np.ndarray:
    E = 5.0 * P
    K = P.shape[1]
    for k in range(K):
        for d in (-2, -1, 1, 2):
            r = k + d
            if 0 <= r < K:
                E[:, k] += 3.0 * P[:, r]
    return E


def optimise(year: int = 2026, weights: dict | None = None, sigma: float | None = None,
             contest_path: Path = CONTEST_V2_JSON, prob_path: Path = PROB_V2_CSV,
             root_pred_path: Path | None = PREDICTION_V2_JSON, write: bool = True) -> dict:
    weights = weights or m2.load_weights()
    sigma = float(weights["sigma"]["sigma"] if sigma is None else sigma)
    yd = m2.build_year(year, use_actual=False)
    w = m2.weights_vector(weights["weights"])
    base_scores = yd.X @ w
    base = base_ranks(base_scores)
    ranks = simulate_ranks(yd.X, w, sigma)
    n = len(yd.ids)
    P = np.zeros((n, SLOTS))
    for k in range(SLOTS):
        P[:, k] = (ranks == k + 1).mean(axis=1)

    row_sums = P.sum(axis=1)
    col_sums = P.sum(axis=0)
    assert row_sums.max() <= 1 + 1e-9
    assert np.allclose(col_sums, 1.0, atol=1e-9)

    E = expected_matrix(P)
    rows, cols = linear_sum_assignment(E, maximize=True)
    assign = np.empty(SLOTS, dtype=np.int64)
    assign[cols] = rows
    assert len(set(assign.tolist())) == SLOTS

    slots_idx = np.arange(SLOTS)
    opt_total = float(E[assign, slots_idx].sum())
    raw_idx = np.array([int(np.where(base == k + 1)[0][0]) for k in range(SLOTS)])
    raw_total = float(E[raw_idx, slots_idx].sum())
    p_top20 = P.sum(axis=1)
    p10 = np.percentile(ranks, 10, axis=1, method="inverted_cdf")
    p90 = np.percentile(ranks, 90, axis=1, method="inverted_cdf")

    slots = []
    for k in range(SLOTS):
        i = int(assign[k])
        m = yd.meta[i]
        slots.append({
            "slot": k + 1,
            "player_id": m["player_id"],
            "nick": m["nick"],
            "team": m["team"],
            "expected_points": float(E[i, k]),
            "base_rank": int(base[i]),
            "base_score": float(base_scores[i]),
            "p_top20": float(p_top20[i]),
            "rank_p10": int(p10[i]),
            "rank_p90": int(p90[i]),
        })

    raw_order = []
    for k in range(SLOTS):
        i = int(raw_idx[k])
        raw_order.append({
            "slot": k + 1,
            "player_id": yd.meta[i]["player_id"],
            "nick": yd.meta[i]["nick"],
            "expected_points_at_slot": float(E[i, k]),
        })

    moved = []
    for k in range(SLOTS):
        i = int(assign[k])
        raw = int(base[i])
        if raw == k + 1:
            continue
        from_slot = raw if raw <= SLOTS else None
        moved.append({
            "nick": yd.meta[i]["nick"],
            "player_id": yd.meta[i]["player_id"],
            "base_rank": raw,
            "from_slot": from_slot,
            "to_slot": k + 1,
            "expected_points_at_to_slot": float(E[i, k]),
            "expected_points_change_vs_raw_slot": (float(E[i, k] - E[i, raw - 1]) if from_slot else None),
        })

    final_set = {s["player_id"] for s in slots}
    by_p = sorted(range(n), key=lambda i: (-p_top20[i], base[i]))
    bubble = []
    for i in by_p:
        if yd.ids[i] in final_set:
            continue
        m = yd.meta[i]
        bubble.append({
            "nick": m["nick"],
            "player_id": m["player_id"],
            "team": m["team"],
            "base_rank": int(base[i]),
            "base_score": float(base_scores[i]),
            "p_top20": float(p_top20[i]),
            "rank_p10": int(p10[i]),
            "rank_p90": int(p90[i]),
        })
        if len(bubble) == 8:
            break

    result = {
        "version": "v2",
        "predict_year": year,
        "seed": SEED,
        "n_sim": N_SIM,
        "sigma": sigma,
        "expected_points_raw_order": raw_total,
        "expected_points_optimised": opt_total,
        "slots": slots,
        "raw_order": raw_order,
        "moved": moved,
        "bubble": bubble,
        "checks": {
            "max_row_sum_P": float(row_sums.max()),
            "min_col_sum_P": float(col_sums.min()),
            "max_col_sum_P": float(col_sums.max()),
            "distinct_players_in_assignment": len(set(assign.tolist())),
        },
    }

    if write:
        m2.save_json(contest_path, result)
        if root_pred_path is not None:
            m2.save_json(root_pred_path, result)
        order = np.argsort(base)
        rows_df = []
        for i in order:
            m = yd.meta[int(i)]
            row = {
                "player_id": m["player_id"],
                "nick": m["nick"],
                "team": m["team"],
                "base_rank": int(base[i]),
                "p_top20": round(float(p_top20[i]), 6),
            }
            for k in range(SLOTS):
                row[f"p_slot_{k + 1}"] = round(float(P[i, k]), 6)
            rows_df.append(row)
        pd.DataFrame(rows_df).to_csv(prob_path, index=False, encoding="utf-8")

    result["_sim"] = {"yd": yd, "w": w, "base_scores": base_scores, "base": base,
                      "ranks": ranks, "P": P, "p_top20": p_top20, "p10": p10, "p90": p90}
    result["_E"] = E
    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--predict-year", type=int, default=2026)
    ap.add_argument("--out-suffix", default="v2")
    args = ap.parse_args()

    w_path = DATA / f"weights_{args.out_suffix}.json"
    weights = m2.load_weights(w_path)
    if "sigma" not in weights:
        info = calibrate_sigma(weights)
        weights["sigma"] = info
        m2.save_json(w_path, weights)
        print(f"sigma={info['sigma']} (obs={info['observed_oos_mean_abs_dev']}, sim={info['simulated_mean_abs_dev_at_sigma']})")
    res = optimise(
        year=args.predict_year,
        weights=weights,
        contest_path=DATA / f"contest_{args.predict_year}_{args.out_suffix}.json",
        prob_path=DATA / f"prob_matrix_{args.predict_year}_{args.out_suffix}.csv",
        root_pred_path=ROOT / f"prediction_{args.out_suffix}.json",
        write=True,
    )
    print(f"expected points: raw={res['expected_points_raw_order']:.3f}, optimised={res['expected_points_optimised']:.3f}")


if __name__ == "__main__":
    main()
