"""Scoring model: features, calibration, backtest and the 2026 ranking.

CLI: python src/model.py
  - if data/weights.json is missing it is calibrated and written;
  - otherwise the saved weights are used;
  - prints the backtest and the 2026 top 30, writes data/ranking_2026.csv.
"""
from __future__ import annotations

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
WEIGHTS_PATH = DATA / "weights.json"
SINGAPORE_PATH = DATA / "singapore_evp.json"
RANKING_CSV = DATA / "ranking_2026.csv"

FEATURES = ["po", "big", "lan", "maj", "top5", "clutch", "volume",
            "se_mvp", "e_mvp", "m_mvp", "se_evp", "e_evp", "m_evp"]
W0 = {"po": 3, "big": 3, "lan": 1.5, "maj": 1.5, "top5": 1, "clutch": 1, "volume": 0.5,
      "se_mvp": 5, "e_mvp": 3, "m_mvp": 1.5, "se_evp": 2, "e_evp": 1.2, "m_evp": 0.5}
# Shrinkage strengths k: adj = (maps*rating + k*1.00)/(maps+k).
K = {"big": 40, "lan": 40, "po": 20, "maj": 15, "top5": 25}
SLICE_OF = {"po": "mvp_events_playoffs", "big": "big_top20", "lan": "lan_top20",
            "maj": "majors", "top5": "lan_top5"}
TIER_SHORT = {"super_elite": "se", "elite": "e", "medium": "m"}
POOL_MIN_LAN_MAPS = 30
LAM_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3]
# (a, b, ratio): a >= ratio * b, as written in the card.
ORDER_CONSTRAINTS = [("se_mvp", "e_mvp", 1.1), ("e_mvp", "m_mvp", 1.1), ("e_mvp", "se_evp", 1.1),
                     ("se_evp", "e_evp", 1.1), ("e_evp", "m_evp", 1.1), ("m_mvp", "m_evp", 1.1),
                     ("po", "big", 1.0), ("po", "lan", 1.0)]
SINGAPORE_EVENT_ID = 8302


class DataError(Exception):
    """Input file problem with a message for the owner (Russian). Printed without a traceback."""


def load_json(path: Path):
    """Read JSON; a UTF-8 BOM (Windows Notepad) is accepted. Syntax errors give file and line."""
    path = Path(path)
    text = path.read_text(encoding="utf-8-sig")
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise DataError(f"Файл {path.name}: синтаксическая ошибка в строке {exc.lineno}: {exc.msg}. "
                        f"Проверьте запятые, кавычки и скобки.") from None


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(to_py(obj), ensure_ascii=False, indent=1), encoding="utf-8")


def to_py(obj):
    """Convert numpy types so json can write them."""
    if isinstance(obj, dict):
        return {str(k): to_py(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_py(v) for v in obj]
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    return obj


def weights_vector(w: dict) -> np.ndarray:
    return np.array([float(w[f]) for f in FEATURES])


def weights_dict(vec) -> dict:
    return {f: float(v) for f, v in zip(FEATURES, vec)}


# ----------------------------------------------------------------- Singapore EVP

def _line_of(path: Path, needle: str) -> int | None:
    """First line number (1-based) that contains needle, for error messages."""
    for n, line in enumerate(Path(path).read_text(encoding="utf-8-sig").splitlines(), start=1):
        if needle in line:
            return n
    return None


def load_singapore(path: Path = SINGAPORE_PATH) -> dict:
    """Load and validate the Singapore EVP file. Raises DataError with a Russian message."""
    path = Path(path)
    sg = load_json(path)
    if not isinstance(sg, dict):
        raise DataError(f"Файл {path.name}: верхний уровень должен быть объектом {{...}}.")
    official = sg.get("singapore_evp_official")
    if not isinstance(official, bool):
        line = _line_of(path, "singapore_evp_official")
        where = f", строка {line}" if line else ""
        raise DataError(f"Файл {path.name}{where}: singapore_evp_official должен быть true или false "
                        f"(без кавычек), сейчас: {official!r}.")
    evp = sg.get("evp")
    if not isinstance(evp, list):
        raise DataError(f"Файл {path.name}: поле evp должно быть списком [...].")
    if official and not evp:
        raise DataError(f"Файл {path.name}: singapore_evp_official = true, но список evp пуст. "
                        f"Впишите официальных EVP Сингапура.")
    if official:
        for e in evp:
            if isinstance(e, dict) and e.get("proxy") is True:
                line = _line_of(path, '"proxy"')
                where = f", строка {line}" if line else ""
                raise DataError(f"Файл {path.name}{where}: официальный режим, но в списке остались прокси-записи "
                                f"(поле \"proxy\": true у {e.get('nick', '?')}). Оставьте в evp только официальных "
                                f"игроков и уберите поля proxy, prob и event_rating.")
    return sg


def singapore_amounts(players: dict, sg: dict) -> tuple[dict, list[str]]:
    """Return ({player_id: amount added to se_evp}, notes).

    official false: amount = prob (expected value). official true: amount = 1 for every listed player.
    Players matched by player_id when present, else by nick (case-insensitive).
    Never adds an EVP to the MVP of event 8302 and never adds a second EVP for event 8302.
    Raises ValueError (Russian message) for unknown players.
    """
    nick_index: dict[str, list] = {}
    for pid, p in players.items():
        nick_index.setdefault(p["nick"].lower(), []).append(pid)
    official = bool(sg["singapore_evp_official"])
    notes: list[str] = []
    amounts: dict = {}
    for e in sg["evp"]:
        pid = e.get("player_id")
        nick = e.get("nick")
        if pid is not None:
            if pid not in players:
                raise ValueError(f"Singapore EVP: игрок с player_id {pid} ({nick}) не найден в данных players_2026.json")
            if nick and players[pid]["nick"].lower() != nick.lower():
                raise ValueError(f"Singapore EVP: player_id {pid} соответствует нику "
                                 f"'{players[pid]['nick']}', а в файле указан '{nick}'")
        else:
            if not nick:
                raise ValueError("Singapore EVP: в записи нет ни player_id, ни ника")
            matches = nick_index.get(nick.lower(), [])
            if not matches:
                raise ValueError(f"Singapore EVP: ник '{nick}' не найден в данных игроков 2026")
            if len(matches) > 1:
                raise ValueError(f"Singapore EVP: ник '{nick}' неоднозначен, укажите player_id")
            pid = matches[0]
        mvp_8302 = any(a["kind"] == "mvp" and a["event_id"] == SINGAPORE_EVENT_ID for a in players[pid]["awards"])
        evp_8302 = any(a["kind"] == "evp" and a["event_id"] == SINGAPORE_EVENT_ID for a in players[pid]["awards"])
        if mvp_8302:
            notes.append(f"{players[pid]['nick']}: MVP события 8302, EVP не начисляется")
            continue
        if evp_8302:
            notes.append(f"{players[pid]['nick']}: EVP события 8302 уже в наградах, второй раз не начисляется")
            continue
        if official:
            amounts[pid] = 1.0
        else:
            if "prob" not in e:
                raise ValueError(f"Singapore EVP: у {players[pid]['nick']} нет вероятности prob")
            amounts[pid] = float(e["prob"])
    return amounts, notes


# ----------------------------------------------------------------- features

def shrunk(rec, k, shrink=True) -> float:
    if rec is None or rec.get("rating") is None:
        return 1.0
    if not shrink:
        return float(rec["rating"])
    m = rec["maps"]
    return (m * rec["rating"] + k * 1.0) / (m + k)


def player_features(p: dict, shrink: bool = True, drop_slices=(), drop_awards=None,
                    sg_amount: float = 0.0) -> dict:
    """Per-player features. drop_slices / drop_awards are used for the what-if checks only."""
    def rec(name):
        return None if name in drop_slices else p["stats"].get(name)

    adj = {f: shrunk(rec(SLICE_OF[f]), K[f], shrink) for f in SLICE_OF}
    feats = {f: (adj[f] - 1.0) * 10 for f in ("po", "big", "lan", "maj", "top5")}
    feats["clutch"] = (max(0.0, adj["po"] - adj["big"]) + max(0.0, adj["maj"] - adj["big"])) * 10
    big = rec("big_top20")
    feats["volume"] = min(big["maps"] if big else 0, 150) / 150
    awards = [a for a in p["awards"] if not (drop_awards and drop_awards(a))]
    for kind in ("mvp", "evp"):
        for tier, short in TIER_SHORT.items():
            feats[f"{short}_{kind}"] = float(sum(1 for a in awards if a["kind"] == kind and a["tier"] == tier))
    feats["se_evp"] += sg_amount
    return feats


class YearData:
    """Candidate pool of one year with feature matrices (shrunk and unshrunk)."""

    def __init__(self, year: int, pool_ids, X, Xu, meta, actual):
        self.year = year
        self.ids = list(pool_ids)
        self.X = X
        self.Xu = Xu
        self.meta = meta
        self.actual = actual  # list of 20 player ids in actual rank order, or None
        self.index = {pid: i for i, pid in enumerate(self.ids)}


def load_players(year: int) -> dict:
    d = load_json(DATA / f"players_{year}.json")
    return {p["player_id"]: p for p in d["players"]}


def load_actual(year: int):
    path = DATA / f"actual_top20_{year}.json"
    if not path.exists():
        return None
    rows = sorted(load_json(path)["top20"], key=lambda r: r["rank"])
    return [r["player_id"] for r in rows]


def build_year(year: int, sg: dict | None = None, players: dict | None = None) -> YearData:
    """sg: Singapore EVP dict (only for 2026). Pool = lan_top20 maps >= 30 plus the actual top 20."""
    players = players if players is not None else load_players(year)
    actual = load_actual(year)
    amounts, notes = ({}, [])
    if sg is not None:
        amounts, notes = singapore_amounts(players, sg)
    pool = [pid for pid, p in players.items()
            if p["stats"].get("lan_top20") and p["stats"]["lan_top20"]["maps"] >= POOL_MIN_LAN_MAPS]
    if actual is not None:
        missing = [pid for pid in actual if pid not in players]
        if missing:
            raise RuntimeError(f"{year}: игроки из actual_top20 не найдены в players_{year}.json: {missing}")
        pool = sorted(set(pool) | set(actual), key=lambda pid: (pid not in actual, pid))
    else:
        pool = sorted(pool)
    X, Xu, meta = [], [], []
    for pid in pool:
        p = players[pid]
        fs = player_features(p, True, sg_amount=amounts.get(pid, 0.0))
        fu = player_features(p, False, sg_amount=amounts.get(pid, 0.0))
        X.append([fs[f] for f in FEATURES])
        Xu.append([fu[f] for f in FEATURES])
        big = p["stats"].get("big_top20")
        lan = p["stats"].get("lan_top20")
        meta.append(dict(player_id=pid, nick=p["nick"], team="/".join(str(t) for t in p["team"]),
                         lan_maps=lan["maps"] if lan else 0,
                         big_rating=big["rating"] if big else None, big_maps=big["maps"] if big else 0,
                         po_rating=(p["stats"].get("mvp_events_playoffs") or {}).get("rating"),
                         po_maps=(p["stats"].get("mvp_events_playoffs") or {}).get("maps", 0),
                         maj_rating=(p["stats"].get("majors") or {}).get("rating"),
                         maj_maps=(p["stats"].get("majors") or {}).get("maps", 0),
                         sg_amount=amounts.get(pid, 0.0)))
    data = YearData(year, pool, np.array(X, dtype=float).reshape(len(pool), len(FEATURES)),
                    np.array(Xu, dtype=float).reshape(len(pool), len(FEATURES)), meta, actual)
    data.singapore_notes = notes
    return data


# ----------------------------------------------------------------- pairs and fit

def pair_diffs(yd: YearData):
    """Ranked pairs (both in top 20, better rank first) and (top-20 player, unranked candidate) pairs."""
    if yd.actual is None:
        raise RuntimeError(f"{yd.year}: нет actual_top20, калибровка невозможна")
    top = [yd.index[pid] for pid in yd.actual]
    ranked = [yd.X[top[i]] - yd.X[top[j]] for i in range(20) for j in range(i + 1, 20)]
    top_set = set(top)
    others = [i for i in range(len(yd.ids)) if i not in top_set]
    unranked = [yd.X[t] - yd.X[u] for t in top for u in others]
    return np.array(ranked), np.array(unranked)


def fit(year_data: list, lam: float) -> np.ndarray:
    """Calibrate weights on one or more years. Loss averaged over years."""
    parts = [pair_diffs(yd) for yd in year_data]
    w0 = weights_vector(W0)
    n_years = len(parts)

    def fun(w):
        total = 0.0
        grad = np.zeros_like(w)
        for dr, du in parts:
            for D in (dr, du):
                z = D @ w
                total += np.mean(np.logaddexp(0.0, -z)) / n_years
                grad += -(D.T @ expit(-z)) / len(D) / n_years
        r = (w - w0) / w0
        total += lam * np.mean(r ** 2)
        grad += lam * 2 * r / w0 / len(w)
        return total, grad

    A = np.zeros((len(ORDER_CONSTRAINTS), len(FEATURES)))
    for row, (a, b, ratio) in enumerate(ORDER_CONSTRAINTS):
        A[row, FEATURES.index(a)] = 1.0
        A[row, FEATURES.index(b)] = -ratio
    cons = [{"type": "ineq", "fun": lambda w: A @ w, "jac": lambda w: A}]
    bounds = list(zip(0.1 * w0, 4 * w0))
    res = minimize(fun, w0, jac=True, method="SLSQP", bounds=bounds, constraints=cons,
                   options={"maxiter": 1000, "ftol": 1e-10})
    if not res.success:
        raise RuntimeError(f"Калибровка весов не сошлась (lam={lam}, годы {[yd.year for yd in year_data]}): {res.message}")
    if np.min(A @ res.x) < -1e-6:
        raise RuntimeError("Калибровка: нарушено ограничение порядка весов")
    return res.x


# ----------------------------------------------------------------- metrics

def contest_detail(pred20, actual20):
    """Per predicted slot: (player, predicted position, actual position or None, points)."""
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


def ranking_order(yd: YearData, w: np.ndarray):
    scores = yd.X @ w
    order = np.argsort(-scores, kind="stable")
    return scores, order


def evaluate(yd: YearData, w: np.ndarray) -> dict:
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


def backtest_rows(yd: YearData, w: np.ndarray, w_oos: np.ndarray | None = None) -> list:
    """Per actual top-20 player: actual rank, predicted rank in the pool, predicted slot, points."""
    scores, order = ranking_order(yd, w)
    ranked_ids = [yd.ids[i] for i in order]
    pos_pool = {pid: i + 1 for i, pid in enumerate(ranked_ids)}
    detail = {d[0]: d for d in contest_detail(ranked_ids[:20], yd.actual)}
    rows = []
    for rank, pid in enumerate(yd.actual, start=1):
        d = detail.get(pid)
        row = {"player_id": pid, "nick": yd.meta[yd.index[pid]]["nick"], "actual_rank": rank,
               "predicted_rank": pos_pool[pid], "predicted_slot": d[1] if d and pos_pool[pid] <= 20 else None,
               "points": int(d[3]) if d else 0, "score": float(scores[yd.index[pid]])}
        if w_oos is not None:
            s2, o2 = ranking_order(yd, w_oos)
            ids2 = [yd.ids[i] for i in o2]
            row["predicted_rank_oos"] = ids2.index(pid) + 1
            d2 = {x[0]: x for x in contest_detail(ids2[:20], yd.actual)}.get(pid)
            row["points_oos"] = int(d2[3]) if d2 else 0
        rows.append(row)
    return rows


# ----------------------------------------------------------------- calibration

def calibrate() -> dict:
    """Fit, choose lam, write data/weights.json. Returns the saved dict."""
    y24 = build_year(2024)
    y25 = build_year(2025)
    grid = []
    for lam in LAM_GRID:
        w25 = fit([y25], lam)
        w24 = fit([y24], lam)
        m24 = evaluate(y24, w25)
        m25 = evaluate(y25, w24)
        score = float(np.mean([m24["contest_points"] + 20 * m24["kendall_tau"],
                               m25["contest_points"] + 20 * m25["kendall_tau"]]))
        grid.append({"lam": lam, "score": score,
                     "oos_2024_fit2025": m24, "oos_2025_fit2024": m25})
    best = max(grid, key=lambda r: r["score"])
    lam = best["lam"]
    w_final = fit([y25], lam)          # fitted on 2025
    w_fit2024 = fit([y24], lam)        # fitted on 2024, used for 2025 out-of-sample
    w_joint = fit([y25, y24], lam)     # robustness check only
    w0 = weights_vector(W0)
    out = {
        "weights": weights_dict(w_final),
        "w0": W0,
        "lam": lam,
        "selection": "mean over both directions of contest_points + 20*kendall_tau",
        "lam_grid": grid,
        "fit_years": [2025],
        "metrics": {
            "in_sample_2025_fit2025": evaluate(y25, w_final),
            "oos_2024_fit2025": evaluate(y24, w_final),
            "oos_2025_fit2024": evaluate(y25, w_fit2024),
            "uncalibrated_w0_2024": evaluate(y24, w0),
            "uncalibrated_w0_2025": evaluate(y25, w0),
        },
        "weights_fit_2024": weights_dict(w_fit2024),
        "weights_joint": weights_dict(w_joint),
        "backtest_2025": backtest_rows(y25, w_final, w_fit2024),
        "pool_sizes": {"2024": len(y24.ids), "2025": len(y25.ids)},
    }
    save_json(WEIGHTS_PATH, out)
    return out


def load_weights() -> dict:
    return load_json(WEIGHTS_PATH)


# ----------------------------------------------------------------- 2026 ranking

def build_2026(weights: dict | None = None, sg: dict | None = None):
    weights = weights or load_weights()
    sg = sg if sg is not None else load_singapore()
    yd = build_year(2026, sg=sg)
    w = weights_vector(weights["weights"])
    scores = yd.X @ w
    unshrunk = yd.Xu @ w
    return yd, w, scores, scores - unshrunk


def rank_2026(weights: dict | None = None, sg: dict | None = None, write: bool = True) -> pd.DataFrame:
    yd, w, scores, penalty = build_2026(weights, sg)
    order = np.argsort(-scores, kind="stable")
    rows = []
    for rank, i in enumerate(order, start=1):
        m = yd.meta[i]
        row = {"rank": rank, "player_id": m["player_id"], "nick": m["nick"], "team": m["team"],
               "score": scores[i], "penalty": penalty[i], "big_rating": m["big_rating"],
               "big_maps": m["big_maps"], "po_rating": m["po_rating"], "po_maps": m["po_maps"],
               "maj_rating": m["maj_rating"], "maj_maps": m["maj_maps"], "lan_maps": m["lan_maps"],
               "sg_evp_amount": m["sg_amount"]}
        for f_i, f in enumerate(FEATURES):
            row[f"f_{f}"] = yd.X[i, f_i]
            row[f"c_{f}"] = yd.X[i, f_i] * w[f_i]
        rows.append(row)
    df = pd.DataFrame(rows)
    if write:
        df.to_csv(RANKING_CSV, index=False, encoding="utf-8")
    return df


def print_backtest(weights: dict) -> None:
    m = weights["metrics"]
    print("Бэктест (контест: 5 точно, 3 если +-1..2, итог 100 = идеал)")
    names = [("in_sample_2025_fit2025", "2025 in-sample (калибровка на 2025)"),
             ("oos_2024_fit2025", "2024 OOS (калибровка на 2025)"),
             ("oos_2025_fit2024", "2025 OOS (калибровка на 2024)"),
             ("uncalibrated_w0_2024", "2024 базовые w0"),
             ("uncalibrated_w0_2025", "2025 базовые w0")]
    for key, label in names:
        r = m[key]
        print(f"  {label:38s} очки={r['contest_points']:3d} точных={r['exact_hits']:2d} "
              f"близких={r['near_hits']:2d} пересечение={r['top20_overlap']:2d} "
              f"spearman={r['spearman']:.3f} kendall={r['kendall_tau']:.3f}")
    print("Веса (lam=%s):" % weights["lam"])
    for f in FEATURES:
        print(f"  {f:8s} w={weights['weights'][f]:.4f}  w0={W0[f]}")


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if not WEIGHTS_PATH.exists():
        print("data/weights.json нет, калибровка...")
        calibrate()
    weights = load_weights()
    print_backtest(weights)
    df = rank_2026(weights)
    print(f"\nТоп-30 2026 (базовая модель), вклад факторов в очках:")
    cols = ["c_" + f for f in FEATURES]
    head = df.head(30)
    for _, r in head.iterrows():
        contrib = " ".join(f"{f}={r['c_' + f]:+.2f}" for f in FEATURES if abs(r["c_" + f]) >= 0.005)
        print(f"{int(r['rank']):2d}. {r['nick']:<12s} {r['team']:<18s} score={r['score']:.2f} "
              f"pen={r['penalty']:+.2f} | {contrib}")
    print(f"\nФайл: {RANKING_CSV}")


if __name__ == "__main__":
    main()
