"""Contest optimiser for the 2026 top 20: Monte Carlo over the model, then assignment.

CLI: python src/optimize_contest.py
  - if data/weights.json has no "sigma", sigma is calibrated and saved there first;
  - then the 2026 simulation and assignment run and write
    data/contest_2026.json and data/prob_matrix_2026.csv.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

import model

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CONTEST_JSON = DATA / "contest_2026.json"
PROB_CSV = DATA / "prob_matrix_2026.csv"

N_SIM = 10000
SEED = 2026
WEIGHT_SD = 0.175
WEIGHT_FLOOR = 0.05
SIGMA_GRID = [round(float(x), 1) for x in np.arange(0.1, 5.0 + 1e-9, 0.1)]
RANK_CAP = 30
SLOTS = 20
SE_COL = model.FEATURES.index("se_evp")


def simulate_ranks(X: np.ndarray, w: np.ndarray, sigma: float, bern_prob=None,
                   n_sim: int = N_SIM, seed: int = SEED) -> np.ndarray:
    """Return ranks (n_players, n_sim), 1 = best. Vectorised.

    Each iteration: every weight * Normal(1, 0.175) clipped at >= 0.05; if bern_prob is given
    the Singapore EVP part of se_evp is Bernoulli(prob) instead of the expected value;
    additive Normal(0, sigma) editorial noise per player.
    """
    rng = np.random.default_rng(seed)
    n, f = X.shape
    W = np.maximum(WEIGHT_FLOOR, w[None, :] * rng.normal(1.0, WEIGHT_SD, size=(n_sim, f)))
    Xm = X
    B = None
    if bern_prob is not None:
        p = np.asarray(bern_prob, dtype=float)
        Xm = X.copy()
        Xm[:, SE_COL] = X[:, SE_COL] - p
        B = (rng.random((n, n_sim)) < p[:, None]).astype(float)
    S = Xm @ W.T
    if B is not None:
        S += B * W[:, SE_COL][None, :]
    S += sigma * rng.normal(size=(n, n_sim))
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
    """Choose sigma so the simulated mean |rank - base rank| of the actual top 20 matches the
    observed out-of-sample mean, averaged over 2025 (weights fitted on 2024) and 2024 (fitted on 2025)."""
    setups = {2025: model.weights_vector(weights["weights_fit_2024"]),
              2024: model.weights_vector(weights["weights"])}
    data, obs = {}, {}
    for year, w in setups.items():
        yd = model.build_year(year)
        base = base_ranks(yd.X @ w)
        act = np.array([yd.index[pid] for pid in yd.actual])
        actual_rank = np.arange(1, SLOTS + 1)
        obs[year] = float(np.mean(np.abs(np.minimum(actual_rank, RANK_CAP)
                                         - np.minimum(base[act], RANK_CAP))))
        data[year] = (yd, w, base, act)
    obs_avg = float(np.mean(list(obs.values())))
    grid = []
    for sigma in SIGMA_GRID:
        sim = {}
        for year, (yd, w, base, act) in data.items():
            ranks = simulate_ranks(yd.X, w, sigma)
            dev = np.abs(np.minimum(ranks[act], RANK_CAP) - np.minimum(base[act], RANK_CAP)[:, None])
            sim[year] = float(dev.mean())
        sim_avg = float(np.mean(list(sim.values())))
        grid.append({"sigma": sigma, "sim_2025": sim[2025],
                     "sim_2024": sim[2024], "sim_avg": sim_avg,
                     "abs_gap": abs(sim_avg - obs_avg)})
    best = min(grid, key=lambda r: r["abs_gap"])
    return {
        "sigma": best["sigma"],
        "observed_oos_mean_abs_dev": {"2025": obs[2025], "2024": obs[2024], "avg": obs_avg},
        "simulated_mean_abs_dev_at_sigma": {"2025": best["sim_2025"], "2024": best["sim_2024"],
                                            "avg": best["sim_avg"]},
        "rank_cap": RANK_CAP,
        "n_sim": N_SIM,
        "seed": SEED,
        "grid": grid,
    }


def save_sigma(info: dict) -> None:
    weights = model.load_weights()
    weights["sigma"] = info
    model.save_json(model.WEIGHTS_PATH, weights)


def expected_matrix(P: np.ndarray) -> np.ndarray:
    """E(i,k) = 5*P(i,k) + 3*sum over 1 <= |r-k| <= 2 of P(i,r)."""
    E = 5.0 * P
    K = P.shape[1]
    for k in range(K):
        for d in (-2, -1, 1, 2):
            r = k + d
            if 0 <= r < K:
                E[:, k] += 3.0 * P[:, r]
    return E


def simulate_2026(weights: dict, sigma: float, sg: dict | None = None) -> dict:
    sg = sg if sg is not None else model.load_singapore()
    yd = model.build_year(2026, sg=sg)
    w = model.weights_vector(weights["weights"])
    base_scores = yd.X @ w
    base = base_ranks(base_scores)
    if sg["singapore_evp_official"]:
        bern = None  # listed players already carry 1.0, no randomness
    else:
        bern = np.array([m["sg_amount"] for m in yd.meta], dtype=float)
    ranks = simulate_ranks(yd.X, w, sigma, bern_prob=bern)
    n = len(yd.ids)
    P = np.zeros((n, SLOTS))
    for k in range(SLOTS):
        P[:, k] = (ranks == k + 1).mean(axis=1)
    return {"yd": yd, "w": w, "base_scores": base_scores, "base": base, "ranks": ranks, "P": P,
            "p_top20": P.sum(axis=1),
            "p10": np.percentile(ranks, 10, axis=1, method="inverted_cdf"),
            "p90": np.percentile(ranks, 90, axis=1, method="inverted_cdf"),
            "official": bool(sg["singapore_evp_official"])}


def optimise(weights: dict | None = None, sigma: float | None = None, write: bool = True) -> dict:
    weights = weights or model.load_weights()
    sigma = float(weights["sigma"]["sigma"] if sigma is None else sigma)
    sim = simulate_2026(weights, sigma)
    yd, base, P = sim["yd"], sim["base"], sim["P"]
    n = len(yd.ids)
    if n < SLOTS:
        raise RuntimeError("В пуле меньше 20 кандидатов")
    # Sanity checks.
    row_sums = P.sum(axis=1)
    col_sums = P.sum(axis=0)
    assert row_sums.max() <= 1 + 1e-9, "сумма строки P больше 1"
    assert np.allclose(col_sums, 1.0, atol=1e-9), "сумма столбца P не равна 1"

    E = expected_matrix(P)
    rows, cols = linear_sum_assignment(E, maximize=True)
    assign = np.empty(SLOTS, dtype=np.int64)
    assign[cols] = rows
    assert len(set(assign.tolist())) == SLOTS, "в назначении не 20 разных игроков"
    slots_idx = np.arange(SLOTS)
    opt_total = float(E[assign, slots_idx].sum())
    raw_idx = np.array([int(np.where(base == k + 1)[0][0]) for k in range(SLOTS)])
    raw_total = float(E[raw_idx, slots_idx].sum())
    final_ids = [yd.ids[i] for i in assign]

    def meta_of(i):
        return yd.meta[i]

    slots = []
    for k in range(SLOTS):
        i = int(assign[k])
        m = meta_of(i)
        slots.append({"slot": k + 1, "player_id": m["player_id"], "nick": m["nick"], "team": m["team"],
                      "expected_points": float(E[i, k]), "base_rank": int(base[i]),
                      "p_top20": float(sim["p_top20"][i]),
                      "rank_p10": int(sim["p10"][i]), "rank_p90": int(sim["p90"][i])})
    raw_order = []
    for k in range(SLOTS):
        i = int(raw_idx[k])
        raw_order.append({"slot": k + 1, "player_id": meta_of(i)["player_id"], "nick": meta_of(i)["nick"],
                          "expected_points_at_slot": float(E[i, k])})

    moved = []
    for k in range(SLOTS):
        i = int(assign[k])
        raw = int(base[i])
        if raw == k + 1:
            continue
        from_slot = raw if raw <= SLOTS else None
        change_from = {j + 1: float(E[i, k] - E[i, j]) for j in range(SLOTS)}
        moved.append({"nick": meta_of(i)["nick"], "player_id": meta_of(i)["player_id"],
                      "base_rank": raw, "from_slot": from_slot, "to_slot": k + 1,
                      "expected_points_at_to_slot": float(E[i, k]),
                      "expected_points_change_if_moved_from_slot": change_from,
                      "expected_points_change_vs_raw_slot": (float(E[i, k] - E[i, raw - 1])
                                                             if from_slot else None)})

    final_set = set(final_ids)
    by_p = sorted(range(n), key=lambda i: -sim["p_top20"][i])
    bubble = []
    for i in by_p:
        if yd.ids[i] in final_set:
            continue
        m = meta_of(i)
        bubble.append({"nick": m["nick"], "player_id": m["player_id"], "base_rank": int(base[i]),
                       "p_top20": float(sim["p_top20"][i]), "rank_p10": int(sim["p10"][i]),
                       "rank_p90": int(sim["p90"][i])})
        if len(bubble) == 5:
            break

    result = {
        "seed": SEED, "n_sim": N_SIM, "sigma": sigma,
        "singapore_evp_official": sim["official"],
        "expected_points_raw_order": raw_total,
        "expected_points_optimised": opt_total,
        "slots": slots,
        "raw_order": raw_order,
        "moved": moved,
        "bubble": bubble,
        "checks": {"max_row_sum_P": float(row_sums.max()),
                   "min_col_sum_P": float(col_sums.min()), "max_col_sum_P": float(col_sums.max()),
                   "distinct_players_in_assignment": len(set(assign.tolist()))},
    }
    if write:
        model.save_json(CONTEST_JSON, result)
        order = np.argsort(base)
        rows = []
        for i in order:
            m = meta_of(int(i))
            row = {"player_id": m["player_id"], "nick": m["nick"], "team": m["team"],
                   "base_rank": int(base[i]), "p_top20": round(float(sim["p_top20"][i]), 6)}
            for k in range(SLOTS):
                row[f"p_slot_{k + 1}"] = round(float(P[i, k]), 6)
            rows.append(row)
        pd.DataFrame(rows).to_csv(PROB_CSV, index=False, encoding="utf-8")
    result["_sim"] = sim
    result["_E"] = E
    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    weights = model.load_weights()
    if "sigma" not in weights:
        info = calibrate_sigma(weights)
        save_sigma(info)
        weights = model.load_weights()
        print(f"sigma={info['sigma']} (наблюдено {info['observed_oos_mean_abs_dev']}, "
              f"симуляция {info['simulated_mean_abs_dev_at_sigma']})")
    res = optimise(weights)
    print(f"ожидаемые очки, базовый порядок: {res['expected_points_raw_order']:.3f}")
    print(f"ожидаемые очки, оптимизированный: {res['expected_points_optimised']:.3f}")
    print(f"файлы: {CONTEST_JSON}, {PROB_CSV}")


if __name__ == "__main__":
    main()
