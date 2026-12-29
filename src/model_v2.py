"""Scoring model v2: official 5-tier HLTV events, rank-weighted EVPs, VPs,
capped team titles, bad-events floor penalty, nonlinear low-sample penalty,
joint 2024+2025 training with strict Leave-One-Year-Out validation.

Zero 2026 leakage: 2026 actuals are never read during training, feature selection,
or hyperparameter tuning.

CLI:
  python src/model_v2.py
  python src/model_v2.py --train-years 2024 2025 2026 --predict-year 2027 --out-suffix v3
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import kendalltau, spearmanr

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
WEIGHTS_V2_PATH = DATA / "weights_v2.json"
RANKING_V2_CSV = DATA / "ranking_2026_v2.csv"

FEATURES = [
    "po", "big", "lan", "maj", "top5", "clutch", "volume", "low_sample",
    "se_mvp", "eb_mvp", "m_mvp",
    "se_evp", "eb_evp", "m_evp",
    "vp_w",
    "major_titles", "elite_titles",
    "bad_pen",
]

W0 = {
    "po": 3.0, "big": 3.0, "lan": 1.5, "maj": 1.5, "top5": 1.0,
    "clutch": 1.0, "volume": 0.5, "low_sample": 2.0,
    "se_mvp": 5.0, "eb_mvp": 3.2, "m_mvp": 1.2,
    "se_evp": 2.2, "eb_evp": 1.5, "m_evp": 0.45,
    "vp_w": 0.5,
    "major_titles": 0.8, "elite_titles": 0.4,
    "bad_pen": 1.5,
}

# Explicit bounds: strict caps on team titles so individual ranking never turns into a team ranking.
BOUNDS_OVERRIDE = {
    "low_sample": (0.0, 8.0),
    "vp_w": (0.0, 1.5),
    "major_titles": (0.0, 1.5),
    "elite_titles": (0.0, 0.8),
    "bad_pen": (0.0, 5.0),
}

# Monotonic order constraints (a >= ratio * b)
ORDER_CONSTRAINTS = [
    ("se_mvp", "eb_mvp", 1.1),
    ("eb_mvp", "m_mvp", 1.1),
    ("eb_mvp", "se_evp", 1.1),
    ("se_evp", "eb_evp", 1.1),
    ("eb_evp", "m_evp", 1.1),
    ("m_mvp", "m_evp", 1.1),
    ("po", "big", 1.0),
    ("po", "lan", 1.0),
]

K = {"big": 40, "lan": 40, "po": 20, "maj": 15, "top5": 25}
SLICE_OF = {
    "po": "mvp_events_playoffs",
    "big": "big_top20",
    "lan": "lan_top20",
    "maj": "majors",
    "top5": "lan_top5",
}

POOL_MIN_LAN_MAPS = 30
LAM_GRID = [0.03, 0.1, 0.3, 1.0, 3.0]

# Fixed HLTV tier & EVP rank decay constants (selected strictly via LOYO 2024/2025)
MAJOR_MULT = 1.15
BIG_REL_ELITE = 0.75
EVP_DECAY_ALPHA = 0.15  # 1 / (1 + 0.15 * (rank - 1)): #1=1.00, #2=0.87, #3=0.77, #5=0.63, #8=0.49
VP_TIER_MULT = {"major": 1.15, "super_elite": 1.00, "elite": 0.70, "big": 0.45, "medium": 0.20}
LOW_SAMPLE_RATIO = 0.60  # penalize when big_maps < 0.60 * ref_big (95th pct of pool big_maps)
LOW_SAMPLE_POWER = 1.5


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def to_py(obj):
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(to_py(obj), ensure_ascii=False, indent=1), encoding="utf-8")


def weights_vector(w: dict) -> np.ndarray:
    return np.array([float(w[f]) for f in FEATURES], dtype=float)


def weights_dict(vec) -> dict:
    return {f: float(v) for f, v in zip(FEATURES, vec)}


def feature_bounds() -> list[tuple[float, float]]:
    return [BOUNDS_OVERRIDE.get(f, (0.1 * W0[f], 4.0 * W0[f])) for f in FEATURES]


def shrunk(rec, k: int, shrink: bool = True) -> float:
    if rec is None or rec.get("rating") is None:
        return 1.0
    if not shrink:
        return float(rec["rating"])
    m = rec["maps"]
    return (m * rec["rating"] + k * 1.0) / (m + k)


def evp_rank_weight(rank: int | None) -> float:
    if rank is None:
        return 1.0
    return 1.0 / (1.0 + EVP_DECAY_ALPHA * (rank - 1))


def player_features(p: dict, ref_big: float, shrink: bool = True) -> dict:
    s = p["stats"]
    adj = {f: shrunk(s.get(SLICE_OF[f]), K[f], shrink) for f in SLICE_OF}
    feats = {f: (adj[f] - 1.0) * 10.0 for f in ("po", "big", "lan", "maj", "top5")}
    feats["clutch"] = (max(0.0, adj["po"] - adj["big"]) + max(0.0, adj["maj"] - adj["big"])) * 10.0
    big_maps = (s.get("big_top20") or {}).get("maps", 0)
    feats["volume"] = min(big_maps, 150) / 150.0

    # Season-normalized nonlinear sample-size penalty
    thresh = LOW_SAMPLE_RATIO * ref_big
    deficit = max(0.0, (thresh - big_maps) / thresh) if thresh > 0 else 0.0
    feats["low_sample"] = -(deficit ** LOW_SAMPLE_POWER) if shrink else 0.0

    for k in ("se_mvp", "eb_mvp", "m_mvp", "se_evp", "eb_evp", "m_evp"):
        feats[k] = 0.0

    vp_w = 0.0
    for a in p["awards"]:
        kind = a["kind"]
        tier = a["tier"]
        if kind == "vp":
            vp_w += VP_TIER_MULT[tier]
            continue
        if kind not in ("mvp", "evp"):
            continue
        w_ev = 1.0 if kind == "mvp" else evp_rank_weight(a.get("evp_rank"))
        if tier == "major":
            feats[f"se_{kind}"] += MAJOR_MULT * w_ev
        elif tier == "super_elite":
            feats[f"se_{kind}"] += 1.0 * w_ev
        elif tier == "elite":
            feats[f"eb_{kind}"] += 1.0 * w_ev
        elif tier == "big":
            feats[f"eb_{kind}"] += BIG_REL_ELITE * w_ev
        else:
            feats[f"m_{kind}"] += 1.0 * w_ev

    feats["vp_w"] = vp_w
    ach = p["achievements"]
    feats["major_titles"] = float(ach["major_titles"])
    feats["elite_titles"] = float(
        ach["super_elite_titles"] + 0.75 * ach["elite_titles"] + 0.35 * ach["big_titles"]
    )
    n_not = ach.get("notable_events_rated", 0)
    b_cnt = ach.get("bad_events_lt100", 0)
    feats["bad_pen"] = -(b_cnt / (n_not + 3.0)) * 3.0
    return feats


class YearDataV2:
    def __init__(self, year: int, pool_ids, X, Xu, meta, actual, ref_big: float):
        self.year = year
        self.ids = list(pool_ids)
        self.X = X
        self.Xu = Xu
        self.meta = meta
        self.actual = actual
        self.ref_big = ref_big
        self.index = {pid: i for i, pid in enumerate(self.ids)}


def load_players_v2(year: int) -> dict:
    d = load_json(DATA / f"players_v2_{year}.json")
    return {p["player_id"]: p for p in d["players"]}


def load_actual(year: int):
    path = DATA / f"actual_top20_{year}.json"
    if not path.exists():
        return None
    rows = sorted(load_json(path)["top20"], key=lambda r: r["rank"])
    return [r["player_id"] for r in rows]


def build_year(year: int, use_actual: bool = True) -> YearDataV2:
    players = load_players_v2(year)
    actual = load_actual(year) if use_actual else None
    pool = [
        pid for pid, p in players.items()
        if p["stats"].get("lan_top20") and p["stats"]["lan_top20"]["maps"] >= POOL_MIN_LAN_MAPS
    ]
    if actual is not None:
        pool = sorted(set(pool) | set(actual), key=lambda pid: (pid not in actual, pid))
    else:
        pool = sorted(pool)

    big_maps_list = sorted([(players[pid]["stats"].get("big_top20") or {}).get("maps", 0) for pid in pool])
    ref_big = float(np.percentile(big_maps_list, 95))

    X, Xu, meta = [], [], []
    for pid in pool:
        p = players[pid]
        fs = player_features(p, ref_big, shrink=True)
        fu = player_features(p, ref_big, shrink=False)
        X.append([fs[f] for f in FEATURES])
        Xu.append([fu[f] for f in FEATURES])
        s = p["stats"]
        big = s.get("big_top20")
        lan = s.get("lan_top20")
        po = s.get("mvp_events_playoffs")
        maj = s.get("majors")
        ach = p["achievements"]
        awards = p["awards"]
        meta.append({
            "player_id": pid,
            "nick": p["nick"],
            "team": "/".join(str(t) for t in p["team"]),
            "lan_maps": lan["maps"] if lan else 0,
            "big_rating": big["rating"] if big else None,
            "big_maps": big["maps"] if big else 0,
            "po_rating": po["rating"] if po else None,
            "po_maps": po["maps"] if po else 0,
            "maj_rating": maj["rating"] if maj else None,
            "maj_maps": maj["maps"] if maj else 0,
            "mvp_counts": {t: sum(1 for a in awards if a["kind"] == "mvp" and a["tier"] == t)
                           for t in ("major", "super_elite", "elite", "big", "medium")},
            "evp_counts": {t: sum(1 for a in awards if a["kind"] == "evp" and a["tier"] == t)
                           for t in ("major", "super_elite", "elite", "big", "medium")},
            "vp_count": sum(1 for a in awards if a["kind"] == "vp"),
            "major_titles": ach["major_titles"],
            "super_elite_titles": ach["super_elite_titles"],
            "elite_titles": ach["elite_titles"],
            "big_titles": ach["big_titles"],
            "grand_finals": ach["grand_finals_reached"],
            "playoffs": ach["playoff_appearances"],
            "bad_events": ach["bad_events_lt100"],
            "notable_events": ach["notable_events_rated"],
        })

    return YearDataV2(
        year, pool,
        np.array(X, dtype=float).reshape(len(pool), len(FEATURES)),
        np.array(Xu, dtype=float).reshape(len(pool), len(FEATURES)),
        meta, actual, ref_big,
    )


# ----------------------------------------------------------------- pairs & fit

def pair_diffs(yd: YearDataV2):
    if yd.actual is None:
        raise RuntimeError(f"{yd.year}: нет actual_top20, калибровка невозможна")
    top = [yd.index[pid] for pid in yd.actual]
    ranked = [yd.X[top[i]] - yd.X[top[j]] for i in range(20) for j in range(i + 1, 20)]
    top_set = set(top)
    others = [i for i in range(len(yd.ids)) if i not in top_set]
    unranked = [yd.X[t] - yd.X[u] for t in top for u in others]
    return np.array(ranked), np.array(unranked)


def fit(year_data: list[YearDataV2], lam: float) -> np.ndarray:
    parts = [pair_diffs(yd) for yd in year_data]
    w0 = weights_vector(W0)
    scale = np.maximum(w0, 0.5)
    n_years = len(parts)

    def fun(w):
        total = 0.0
        grad = np.zeros_like(w)
        for dr, du in parts:
            for D in (dr, du):
                z = D @ w
                total += np.mean(np.logaddexp(0.0, -z)) / n_years
                grad += -(D.T @ expit(-z)) / len(D) / n_years
        r = (w - w0) / scale
        total += lam * np.mean(r ** 2)
        grad += lam * 2.0 * r / scale / len(w)
        return total, grad

    A = np.zeros((len(ORDER_CONSTRAINTS), len(FEATURES)))
    for row, (a, b, ratio) in enumerate(ORDER_CONSTRAINTS):
        A[row, FEATURES.index(a)] = 1.0
        A[row, FEATURES.index(b)] = -ratio
    cons = [{"type": "ineq", "fun": lambda w: A @ w, "jac": lambda w: A}]
    bounds = feature_bounds()
    res = minimize(fun, w0, jac=True, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 1000, "ftol": 1e-10})
    if not res.success:
        raise RuntimeError(f"Калибровка v2 не сошлась (lam={lam}, годы {[yd.year for yd in year_data]}): {res.message}")
    if np.min(A @ res.x) < -1e-6:
        raise RuntimeError("Калибровка v2: нарушено ограничение порядка весов")
    return res.x


# ----------------------------------------------------------------- metrics

def contest_detail(pred20, actual20):
    pos = {pid: i + 1 for i, pid in enumerate(actual20)}
    out = []
    for k, pid in enumerate(pred20):
        if pid in pos:
            d = abs((k + 1) - pos[pid])
            pts = 5 if d == 0 else 3 if d <= 2 else 0
            out.append((pid, k + 1, pos[pid], pts))
        else:
            out.append((pid, k + 1, None, 0))
    return out


def contest_points(pred20, actual20) -> int:
    return int(sum(p for _, _, _, p in contest_detail(pred20, actual20)))


def ranking_order(yd: YearDataV2, w: np.ndarray):
    scores = yd.X @ w
    order = np.argsort(-scores, kind="stable")
    return scores, order


def evaluate(yd: YearDataV2, w: np.ndarray) -> dict:
    scores, order = ranking_order(yd, w)
    ranked_ids = [yd.ids[i] for i in order]
    pred20 = ranked_ids[:20]
    actual = yd.actual
    detail = contest_detail(pred20, actual)
    pos_pool = {pid: i + 1 for i, pid in enumerate(ranked_ids)}
    x = np.arange(1, 21)
    y = np.array([pos_pool[pid] for pid in actual])
    return {
        "contest_points": int(sum(d[3] for d in detail)),
        "exact_hits": int(sum(1 for d in detail if d[3] == 5)),
        "near_hits": int(sum(1 for d in detail if d[3] == 3)),
        "top20_overlap": int(len(set(pred20) & set(actual))),
        "spearman": float(spearmanr(x, y)[0]),
        "kendall_tau": float(kendalltau(x, y)[0]),
    }


def backtest_rows(yd: YearDataV2, w_in: np.ndarray, w_oos: np.ndarray) -> list[dict]:
    s_in, o_in = ranking_order(yd, w_in)
    ids_in = [yd.ids[i] for i in o_in]
    pos_in = {pid: i + 1 for i, pid in enumerate(ids_in)}
    det_in = {d[0]: d for d in contest_detail(ids_in[:20], yd.actual)}

    s_oos, o_oos = ranking_order(yd, w_oos)
    ids_oos = [yd.ids[i] for i in o_oos]
    pos_oos = {pid: i + 1 for i, pid in enumerate(ids_oos)}
    det_oos = {d[0]: d for d in contest_detail(ids_oos[:20], yd.actual)}

    rows = []
    for rank, pid in enumerate(yd.actual, start=1):
        d1 = det_in.get(pid)
        d2 = det_oos.get(pid)
        rows.append({
            "player_id": pid,
            "nick": yd.meta[yd.index[pid]]["nick"],
            "actual_rank": rank,
            "predicted_rank_joint": pos_in[pid],
            "points_joint": int(d1[3]) if d1 else 0,
            "predicted_rank_oos": pos_oos[pid],
            "points_oos": int(d2[3]) if d2 else 0,
            "score_joint": float(s_in[yd.index[pid]]),
        })
    return rows


# ----------------------------------------------------------------- calibration

def calibrate(train_years: tuple[int, ...] = (2024, 2025), out_path: Path = WEIGHTS_V2_PATH) -> dict:
    """Calibrate v2 weights via Leave-One-Year-Out CV on train_years, then fit joint weights."""
    yds = {yr: build_year(yr, use_actual=True) for yr in train_years}
    grid = []
    for lam in LAM_GRID:
        loyo_metrics = {}
        for holdout_yr in train_years:
            train_yds = [yds[y] for y in train_years if y != holdout_yr]
            w_cv = fit(train_yds, lam)
            loyo_metrics[holdout_yr] = evaluate(yds[holdout_yr], w_cv)
        score = float(np.mean([
            m["contest_points"] + 20.0 * m["kendall_tau"] for m in loyo_metrics.values()
        ]))
        grid.append({
            "lam": lam,
            "score": score,
            "loyo": {str(y): m for y, m in loyo_metrics.items()},
        })
    best = max(grid, key=lambda r: r["score"])
    lam = best["lam"]

    # Joint final weights across all train_years
    w_joint = fit([yds[y] for y in train_years], lam)
    w_loyo = {}
    for holdout_yr in train_years:
        train_yds = [yds[y] for y in train_years if y != holdout_yr]
        w_loyo[holdout_yr] = fit(train_yds, lam)

    w0 = weights_vector(W0)
    metrics = {}
    backtest_by_year = {}
    for yr in train_years:
        metrics[f"oos_{yr}"] = evaluate(yds[yr], w_loyo[yr])
        metrics[f"in_sample_joint_{yr}"] = evaluate(yds[yr], w_joint)
        metrics[f"uncalibrated_w0_{yr}"] = evaluate(yds[yr], w0)
        backtest_by_year[str(yr)] = backtest_rows(yds[yr], w_joint, w_loyo[yr])

    out = {
        "version": "v2",
        "train_years": list(train_years),
        "features": FEATURES,
        "weights": weights_dict(w_joint),
        "weights_loyo": {str(y): weights_dict(w) for y, w in w_loyo.items()},
        "w0": W0,
        "bounds": {f: list(b) for f, b in zip(FEATURES, feature_bounds())},
        "hyperparams": {
            "major_mult": MAJOR_MULT,
            "big_rel_elite": BIG_REL_ELITE,
            "evp_decay_alpha": EVP_DECAY_ALPHA,
            "vp_tier_mult": VP_TIER_MULT,
            "low_sample_ratio": LOW_SAMPLE_RATIO,
            "low_sample_power": LOW_SAMPLE_POWER,
        },
        "lam": lam,
        "selection": "LOYO mean of contest_points + 20*kendall_tau",
        "lam_grid": grid,
        "metrics": metrics,
        "backtest_by_year": backtest_by_year,
        "pool_sizes": {str(y): len(yds[y].ids) for y in train_years},
        "ref_big_maps": {str(y): yds[y].ref_big for y in train_years},
    }
    save_json(out_path, out)
    return out


def load_weights(path: Path = WEIGHTS_V2_PATH) -> dict:
    return load_json(path)


def rank_year(year: int = 2026, weights: dict | None = None,
              write_csv: Path | None = RANKING_V2_CSV) -> tuple[pd.DataFrame, YearDataV2, np.ndarray]:
    weights = weights or load_weights()
    # Strictly blind: never load actual_top20 for prediction year
    yd = build_year(year, use_actual=False)
    w = weights_vector(weights["weights"])
    scores = yd.X @ w
    unshrunk = yd.Xu @ w
    penalty = scores - unshrunk
    order = np.argsort(-scores, kind="stable")

    rows = []
    for rank, i in enumerate(order, start=1):
        m = yd.meta[i]
        row = {
            "rank": rank,
            "player_id": m["player_id"],
            "nick": m["nick"],
            "team": m["team"],
            "score": float(scores[i]),
            "penalty": float(penalty[i]),
            "big_rating": m["big_rating"],
            "big_maps": m["big_maps"],
            "po_rating": m["po_rating"],
            "po_maps": m["po_maps"],
            "maj_rating": m["maj_rating"],
            "maj_maps": m["maj_maps"],
            "lan_maps": m["lan_maps"],
            "vp_count": m["vp_count"],
            "major_titles": m["major_titles"],
            "super_elite_titles": m["super_elite_titles"],
            "elite_titles": m["elite_titles"],
            "big_titles": m["big_titles"],
            "bad_events": m["bad_events"],
            "notable_events": m["notable_events"],
        }
        for fi, f in enumerate(FEATURES):
            row[f"f_{f}"] = float(yd.X[i, fi])
            row[f"c_{f}"] = float(yd.X[i, fi] * w[fi])
        rows.append(row)
    df = pd.DataFrame(rows)
    if write_csv is not None:
        df.to_csv(write_csv, index=False, encoding="utf-8")
    return df, yd, w


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-years", type=int, nargs="+", default=[2024, 2025])
    ap.add_argument("--predict-year", type=int, default=2026)
    ap.add_argument("--out-suffix", default="v2")
    ap.add_argument("--recalibrate", action="store_true")
    args = ap.parse_args()

    w_path = DATA / f"weights_{args.out_suffix}.json"
    r_path = DATA / f"ranking_{args.predict_year}_{args.out_suffix}.csv"
    if args.recalibrate or not w_path.exists():
        weights = calibrate(tuple(args.train_years), out_path=w_path)
    else:
        weights = load_weights(w_path)

    print(f"=== Model {args.out_suffix} (train={weights['train_years']}, lam={weights['lam']}) ===")
    for yr in weights["train_years"]:
        m = weights["metrics"][f"oos_{yr}"]
        print(f"  LOYO OOS {yr}: pts={m['contest_points']} exact={m['exact_hits']} near={m['near_hits']} "
              f"overlap={m['top20_overlap']}/20 spearman={m['spearman']:.3f} kendall={m['kendall_tau']:.3f}")

    if (DATA / f"players_v2_{args.predict_year}.json").exists():
        df, _, _ = rank_year(args.predict_year, weights, write_csv=r_path)
        print(f"\nBlind Top-25 ({args.predict_year}):")
        for _, r in df.head(25).iterrows():
            print(f"  {int(r['rank']):2d}. {r['nick']:<12s} {r['team']:<16s} score={r['score']:5.2f} "
                  f"Big={r['big_rating'] or 0:.2f}({int(r['big_maps'])}) VP={int(r['vp_count'])} "
                  f"MajT={int(r['major_titles'])} Bad={int(r['bad_events'])}/{int(r['notable_events'])}")
        print(f"Saved: {r_path}")


if __name__ == "__main__":
    main()
