# HLTV Top-20 Probabilistic Ranker

[![CI](https://github.com/feddosoff/hltv-top20-ranker/actions/workflows/ci.yml/badge.svg)](https://github.com/feddosoff/hltv-top20-ranker/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](requirements.txt)

A statistical modeling and **Monte Carlo contest-score optimization** pipeline that forecasts the **HLTV Top-20 CS2 Players of 2026**, rigorously backtested out-of-sample on the official 2024 and 2025 rankings.

---

## Method

1. **Feature Engineering & Shrinkage (`src/model.py`)** — Combines playoff/Big-Event/LAN/Major/Top-5 ratings, clutch metrics, event sample size, and tiered MVP/EVP awards (`super_elite`, `elite`, `medium`). Ratings with small map counts are shrunk toward the pool mean (`shrunk(rating, maps, prior)`).
2. **Constrained L2-Regularized Weight Calibration** — Learns feature weights via bounded `scipy.optimize.minimize` with monotonicity/ordering constraints and L2 regularization tuned strictly out-of-sample (selected λ = `0.3`).
3. **Monte Carlo Uncertainty & Hungarian Optimization (`src/optimize_contest.py`)** — Runs **10,000 simulations** (`seed = 2026`, `σ = 1.40`) to produce the full rank probability matrix `P(player, slot)`, then solves optimal 20-player slot assignment via `scipy.optimize.linear_sum_assignment` to maximize expected contest points (5 pts exact, 3 pts within ±2).
4. **Reproducible Reporting (`src/report.py`)** — Generates the full Russian markdown report (`report.md`) directly from processed JSON/CSV artifacts with zero manual number editing.

## Out-of-Sample Backtest

Contest scoring: `5` pts exact rank, `3` pts within ±2 ranks (`100` max). Only cross-year rows are honest out-of-sample estimates:

| Mode | Points | Exact | Close (±2) | Top-20 Overlap | Spearman | Kendall τ |
|---|---:|---:|---:|---:|---:|---:|
| **2024 out-of-sample** (weights fit on 2025) | **53** | 4 | 11 | **19 / 20** | **0.916** | 0.758 |
| **2025 out-of-sample** (weights fit on 2024) | **58** | 8 | 6 | **19 / 20** | **0.907** | 0.758 |
| 2024 baseline weights | 50 | 7 | 5 | 19 / 20 | 0.905 | 0.768 |
| 2025 baseline weights | 41 | 4 | 7 | 17 / 20 | 0.917 | 0.779 |
| *2025 in-sample (reference only, optimistic)* | *65* | *7* | *10* | *20 / 20* | *0.955* | *0.863* |

Simulation calibration check (predicted expected points vs realized):
- **2025** (2024 weights): expected `51.0` (5–95% range `39–63`), realized **`58`**.
- **2024** (2025 weights): expected `60.8` (5–95% range `49–73`), realized **`53`**.

## Snapshot: 2026 Forecast Summary

Full table and stability analysis across 4 weight sets: [`report.md`](report.md).
Top-5: **1. ZywOo** (`P=100%`), **2. donk** (`100%`), **3. m0NESY** (`100%`), **4. molodoy** (`100%`), **5. KSCERATO** (`100%`). Bubble slot #20: `xfl0ud` vs `YEKINDAR` (`44%` vs `46%`, optimized slot order gives `62.945` expected pts).

### Honest Limitations
- Does not observe internal EVP ordering within an event, player roles (IGL/support), or editorial discretion.
- Raw scraped HLTV HTML pages (`data/raw/`) are intentionally excluded from this public repository; processed feature datasets (`data/players_*.json`, `data/event_tiers_*.json`, `data/singapore_evp.json`) are included so tests and `--recalc-only` run completely offline.

## Model v2 (Blind Recalculation, Joint 2024+2025)

All v1 files (`report.md`, `report_v1.md`, `prediction_v1.json`, `src/model.py`) are frozen unchanged. Model **v2** (`src/model_v2.py`, `src/optimize_contest_v2.py`, [`report_v2.md`](report_v2.md), [`prediction_v2.json`](prediction_v2.json)) adds five LOYO-validated improvements trained strictly on 2024+2025 (zero 2026 leakage):
1. **Official 5 HLTV event tiers** (`Major / Super-Elite / Elite / Big / Medium`) from HLTV's 2024–2026 Introduction articles.
2. **Rank-weighted EVPs** inside each tournament (`1 / (1 + 0.15 * (rank - 1))`, 333/333 EVPs ranked).
3. **Tier-weighted VP / Honorable Mentions** (458 awards across 63/64 events).
4. **Weight-capped team titles** (`major_titles` cap `1.5`, `elite_titles` cap `0.8`).
5. **Consistency & sample-size penalties** (`bad_events < 1.00` floor penalty + season-normalized nonlinear `low_sample` penalty).

| Mode (Leave-One-Year-Out OOS) | v1 Points | **v2 Points** | v1 Spearman / Kendall | **v2 Spearman / Kendall** |
|---|---:|---:|---:|---:|
| **2024 OOS** (fit on 2025) | 53 | **62** (+9) | 0.916 / 0.758 | **0.949 / 0.853** |
| **2025 OOS** (fit on 2024) | 58 | **66** (+8) | 0.907 / 0.758 | **0.956 / 0.853** |
| **Blind test on revealed 2026 #15–#20** (6 slots, max 30) | 0 / 30 (MAE 3.00) | **15 / 30 (MAE 1.50)** | — | 3 exact hits: NiKo #15, xertioN #18, YEKINDAR #19 |

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt pytest

# Run all 19 unit & integrity checks (v1 + v2)
pytest -v

# Recompute v1 or blind v2 offline
python src/run_all.py --recalc-only
python src/run_all_v2.py --recalc-only
```

---

## Кратко (RU)

Вероятностная модель и оптимизатор конкурсного прогноза **HLTV Top-20 CS2 (2026)** на Python (`numpy`, `scipy`, `pandas`): сжатие рейтингов для малых выборок, L2-регуляризованная калибровка весов, 10 000 симуляций Монте-Карло и венгерский алгоритм (`linear_sum_assignment`). Кросс-годовая проверка: `53` очка / Spearman `0.916` (2024) и `58` очков / Spearman `0.907` (2025), пересечение `19/20` в обоих годах. Запуск тестов: `pytest -v`.

## License

[MIT](LICENSE)
