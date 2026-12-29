"""Generate report_v2.md (Russian) comparing v1 vs blind v2.

Strictly separates training/validation (2024+2025) from the independent blind evaluation
on the already-revealed 2026 places #15-#20 (only computed here at reporting time).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import model
import model_v2 as m2
import optimize_contest_v2 as oc2

ROOT = m2.ROOT
DATA = m2.DATA
REPORT_V2 = ROOT / "report_v2.md"

FEATS_RU = {
    "po": "PO рейтинг",
    "big": "Big рейтинг",
    "lan": "LAN рейтинг",
    "maj": "Majors рейтинг",
    "top5": "Top5 LAN рейтинг",
    "clutch": "Clutch",
    "volume": "Объем Big",
    "low_sample": "Штраф low-sample (нелин.)",
    "se_mvp": "MVP Major/SE",
    "eb_mvp": "MVP Elite/Big",
    "m_mvp": "MVP Medium",
    "se_evp": "EVP Major/SE (ранг)",
    "eb_evp": "EVP Elite/Big (ранг)",
    "m_evp": "EVP Medium (ранг)",
    "vp_w": "VP / Hon. Mentions",
    "major_titles": "Титулы Major (потолок 1.5)",
    "elite_titles": "Титулы SE/Elite/Big (потолок 0.8)",
    "bad_pen": "Штраф bad events (<1.00)",
}

# Officially revealed HLTV Top 20 2026 places #15-#20 (as of Dec 28, 2026).
# Used ONLY here in the final independent test block — NEVER in training/tuning!
REVEALED_2026 = [
    {"rank": 15, "nick": "NiKo", "player_id": 3741},
    {"rank": 16, "nick": "Wicadia", "player_id": 21243},
    {"rank": 17, "nick": "latto", "player_id": 19045},
    {"rank": 18, "nick": "xertioN", "player_id": 20312},
    {"rank": 19, "nick": "YEKINDAR", "player_id": 13915},
    {"rank": 20, "nick": "dem0n", "player_id": 20584},
]

# Recorded LOYO 2024/2025 ablation results (reproducible via model_v2 / scratch ablation)
ABLATION_SUMMARY = [
    ("v1 (эвристические тиры, плоские EVP, без VP/титулов/штрафов)", "0.30", "70.66", "53 (0.916 / 0.758)", "58 (0.907 / 0.758)", "55.5"),
    ("+ Официальные 5 тиров HLTV (compact weighted)", "0.10", "73.61", "61 (0.937 / 0.811)", "54 (0.926 / 0.800)", "57.5"),
    ("Полная v2 (тиры + EVP-ранг + VP + титулы + bad_events + low_sample)", "0.30", "81.05", "62 (0.949 / 0.853)", "66 (0.956 / 0.853)", "64.0"),
    ("  - без затухания по рангу EVP (плоские EVP)", "0.10", "75.32", "60 (0.955 / 0.853)", "58 (0.922 / 0.779)", "59.0"),
    ("  - без VP (Honorable mentions)", "0.03", "77.42", "60 (0.938 / 0.821)", "62 (0.938 / 0.821)", "61.0"),
    ("  - без титулов (major_titles + elite_titles)", "0.10", "74.00", "54 (0.920 / 0.789)", "62 (0.941 / 0.811)", "58.0"),
    ("  - без штрафа провальных турниров (bad_events < 1.00)", "0.10", "76.84", "58 (0.944 / 0.832)", "62 (0.956 / 0.853)", "60.0"),
    ("  - без нелинейного штрафа low_sample", "0.30", "77.34", "59 (0.947 / 0.842)", "62 (0.955 / 0.842)", "60.5"),
    ("  + Rating vs Top 10 (ОТБРОШЕНО: ухудшает OOS)", "1.00", "77.84", "53 (0.925 / 0.800)", "69 (0.964 / 0.884)", "61.0"),
    ("  + grand_finals / playoffs rate (ОТБРОШЕНО: ухудшает OOS)", "0.30", "75.42", "61 (0.919 / 0.800)", "57 (0.947 / 0.842)", "59.0"),
    ("  + grand_finals / playoffs + Top 10 (ОТБРОШЕНО: ухудшает OOS)", "0.30", "78.03", "61 (0.926 / 0.811)", "62 (0.955 / 0.842)", "61.5"),
]


def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def num(x, d=2) -> str:
    return "-" if x is None else f"{x:.{d}f}"


def pct(x) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def slot_points(pred_slot: int | None, actual_rank: int) -> int:
    if pred_slot is None or pred_slot > 20:
        return 0
    d = abs(pred_slot - actual_rank)
    return 5 if d == 0 else 3 if d <= 2 else 0


def data_status_section() -> list[str]:
    p24 = m2.load_json(DATA / "players_v2_2024.json")
    p25 = m2.load_json(DATA / "players_v2_2025.json")
    p26 = m2.load_json(DATA / "players_v2_2026.json")
    raw_v2_cnt = len(list((DATA / "raw_v2").glob("*.json")))
    return [
        "## 0. Статус данных и защита от утечки",
        "",
        "- **Файлы v1 сохранены без изменений:** `report_v1.md`, `prediction_v1.json`, `report.md`, `data/raw/` (93 файла).",
        f"- **Дособранные данные (`data/raw_v2/`, {raw_v2_cnt} файлов через `agent-browser`):**",
        f"  - Официальные 5 тиров HLTV (`Major / Super-Elite / Elite / Big / Medium`) из статей *Introduction / Final list* за 2024, 2025 и 2026 годы (64/64 турниров).",
        f"  - Точный порядок EVP внутри каждого турнира: 2024 — `{p24['evp_order_coverage']}`, 2025 — `{p25['evp_order_coverage']}`, 2026 — `{p26['evp_order_coverage']}` (333/333 EVP ранжированы).",
        f"  - VP (`Honorable mentions` из EVP-статей): 2024 — `{p24['vp_coverage']}`, 2025 — `{p25['vp_coverage']}`, 2026 — `{p26['vp_coverage']}` (единственный пропуск: Medium-турнир `FISSURE Playground 1` 2025, где HLTV не публиковал блок Honorable mentions).",
        f"  - Потурнирные таблицы игроков (`event_stats`, для точной привязки титулов при трансферах и `bad_events < 1.00`): 2024 — `{p24['event_stats_coverage']}`, 2025 — `{p25['event_stats_coverage']}`, 2026 — `{p26['event_stats_coverage']}`.",
        "  - Статистика против Top 10 (`Big` и `LAN`) за 2024–2026 (6 таблиц) — проверена в абляции и отброшена, так как ухудшила LOYO OOS.",
        "- **Строгий запрет data leakage:** все решения по составу признаков, гиперпараметрам (`lam`, `sigma`) и весам приняты **исключительно по 2024 и 2025 годам** (Leave-One-Year-Out). Открытые места `#15–#20` 2026 года не участвовали ни в обучении, ни в валидации и используются **только в разделе 4** как независимый слепой тест.",
        "",
    ]


def backtest_comparison_section(w1: dict, w2: dict) -> list[str]:
    m1 = w1["metrics"]
    m2m = w2["metrics"]

    def row(label, r):
        return (
            label,
            r["contest_points"],
            r["exact_hits"],
            r["near_hits"],
            f"{r['top20_overlap']}/20",
            num(r["spearman"], 3),
            num(r["kendall_tau"], 3),
        )

    avg1_pts = 0.5 * (m1["oos_2024_fit2025"]["contest_points"] + m1["oos_2025_fit2024"]["contest_points"])
    avg2_pts = 0.5 * (m2m["oos_2024"]["contest_points"] + m2m["oos_2025"]["contest_points"])
    avg1_sp = 0.5 * (m1["oos_2024_fit2025"]["spearman"] + m1["oos_2025_fit2024"]["spearman"])
    avg2_sp = 0.5 * (m2m["oos_2024"]["spearman"] + m2m["oos_2025"]["spearman"])
    avg1_kt = 0.5 * (m1["oos_2024_fit2025"]["kendall_tau"] + m1["oos_2025_fit2024"]["kendall_tau"])
    avg2_kt = 0.5 * (m2m["oos_2024"]["kendall_tau"] + m2m["oos_2025"]["kendall_tau"])

    rows = [
        row("**v1** — 2024 OOS (обучение на 2025)", m1["oos_2024_fit2025"]),
        row("**v2** — 2024 OOS (обучение на 2025)", m2m["oos_2024"]),
        row("**v1** — 2025 OOS (обучение на 2024)", m1["oos_2025_fit2024"]),
        row("**v2** — 2025 OOS (обучение на 2024)", m2m["oos_2025"]),
        (
            "**Среднее LOYO OOS: v1 -> v2**",
            f"**{avg1_pts:.1f} -> {avg2_pts:.1f} ({avg2_pts - avg1_pts:+.1f})**",
            "-", "-", "-",
            f"**{avg1_sp:.3f} -> {avg2_sp:.3f}**",
            f"**{avg1_kt:.3f} -> {avg2_kt:.3f}**",
        ),
        row("v2 — 2024 in-sample (совместные 2024+2025, справка)", m2m["in_sample_joint_2024"]),
        row("v2 — 2025 in-sample (совместные 2024+2025, справка)", m2m["in_sample_joint_2025"]),
    ]

    lines = [
        "## 1. Сравнение бэктеста: v1 vs v2 (2024 и 2025, Leave-One-Year-Out)",
        "",
        "Правила контеста: `+5` за точное место, `+3` за отклонение на `1–2` места, `0` иначе (максимум 100).",
        "",
        md_table(["Режим", "Очки", "Точных", "Близких", "В топ-20", "Spearman", "Kendall"], rows),
        "",
        "### Выбор регуляризации `lam` (LOYO 2024+2025)",
        "",
        md_table(
            ["lam", "Целевая (очки + 20·tau)", "2024 OOS", "2025 OOS"],
            [
                (
                    g["lam"],
                    num(g["score"], 2),
                    f"{g['loyo']['2024']['contest_points']} (tau={g['loyo']['2024']['kendall_tau']:.3f})",
                    f"{g['loyo']['2025']['contest_points']} (tau={g['loyo']['2025']['kendall_tau']:.3f})",
                )
                for g in w2["lam_grid"]
            ],
        ),
        "",
        f"Выбрана регуляризация **`lam = {w2['lam']}`**, редакционный шум **`sigma = {w2['sigma']['sigma']}`** "
        f"(наблюдаемое OOS среднее `|rank - base| = {w2['sigma']['observed_oos_mean_abs_dev']['avg']:.2f}`, "
        f"симуляция `{w2['sigma']['simulated_mean_abs_dev_at_sigma']['avg']:.2f}`).",
        "",
    ]
    return lines


def features_and_weights_section(w2: dict) -> list[str]:
    lines = [
        "## 2. Какие новые фичи сработали и какие веса получились",
        "",
        "### Абляция на Leave-One-Year-Out (2024 и 2025)",
        "",
        "Каждую новую группу признаков проверяли удалением из полной v2 и добавлением поверх неё. Оставлены **только те**, удаление которых ухудшает вневыборочный скор на обоих годах:",
        "",
        md_table(["Конфигурация", "lam", "LOYO цель", "2024 OOS (sp / kt)", "2025 OOS (sp / kt)", "Сред. очки"], ABLATION_SUMMARY),
        "",
        "- **Сработали и оставлены (5 улучшений):**",
        "  1. **Официальные 5 тиров HLTV** (`Major=1.15`, `Super-Elite=1.0` в `se`; `Elite=1.0`, `Big=0.75` в `eb`; `Medium=1.0` в `m`) — компактная схема без лишних параметров.",
        "  2. **Затухание EVP по рангу внутри турнира** `1 / (1 + 0.15·(rank - 1))`: #1 EVP = `1.00`, #2 = `0.87`, #3 = `0.77`, #5 = `0.63`, #8 = `0.49` (+5.73 к LOYO-цели vs плоские EVP).",
        "  3. **Взвешенные VP (`Honorable mentions`)** с весами по тирам (`Major 1.15`, `SE 1.0`, `Elite 0.70`, `Big 0.45`, `Medium 0.20`) (+3.63 к LOYO-цели).",
        "  4. **Командные титулы с жёстким потолком веса:** `major_titles` (потолок `1.5`, выучено `0.53`) и `elite_titles` (`SE + 0.75·Elite + 0.35·Big`, потолок `0.8`, выучено `0.48`) — закрывают недооценку ключевых игроков команд-чемпионов (в 2025 `flameZ` поднялся с OOS #14 до #9!), но не превращают рейтинг в командный (+7.05 к LOYO-цели).",
        "  5. **Штраф за провальные турниры (`bad_events < 1.00`)** `-(bad / (notable + 3))·3` (+4.21) и **сезонно-нормированный нелинейный штраф за малое число карт (`low_sample`)** `-max(0, (0.60·P95_big - big_maps) / (0.60·P95_big))^1.5` (+3.71).",
        "- **Проверены и отброшены (защита от переобучения):** `Rating vs Top 10` (сильно коллинеарен с `Big Top 20` и `LAN Top 5`, роняет 2024 OOS с 62 до 53) и `grand_finals / playoffs rate` (дублирует титулы и объём PO-карт, роняет OOS с 81.05 до 78.03).",
        "",
        "### Итоговые веса модели v2",
        "",
    ]

    w_rows = []
    for f in m2.FEATURES:
        lo, hi = w2["bounds"][f]
        w_rows.append((
            FEATS_RU[f],
            num(w2["w0"][f], 2),
            num(w2["weights_loyo"]["2025"][f], 3),  # fitted on 2024
            num(w2["weights_loyo"]["2024"][f], 3),  # fitted on 2025
            f"**{num(w2['weights'][f], 3)}**",
            f"[{lo:.2f}, {hi:.2f}]",
        ))
    lines.append(md_table(["Фактор", "База w0", "По 2024", "По 2025", "Совместные 2024+2025 (итог)", "Границы"], w_rows))
    lines.append("")

    # Per-player OOS error table for 2025 (showing how v2 fixed v1's biggest misses!)
    w1 = model.load_weights()
    v1_bt25 = {r["player_id"]: r for r in w1["backtest_2025"]}
    v2_bt25 = w2["backtest_by_year"]["2025"]
    err_rows = []
    for r in v2_bt25:
        r1 = v1_bt25.get(r["player_id"], {})
        err_rows.append((
            r["actual_rank"],
            r["nick"],
            r1.get("predicted_rank_oos", "-"),
            r1.get("points_oos", "-"),
            r["predicted_rank_oos"],
            f"{r['predicted_rank_oos'] - r['actual_rank']:+d}",
            r["points_oos"],
        ))
    lines += [
        "### Сравнение вневыборочных ошибок 2025 (веса обучены только на 2024): v1 vs v2",
        "",
        md_table(["Факт", "Игрок", "v1 OOS", "Очки v1", "v2 OOS", "Ошибка v2", "Очки v2"], err_rows),
        "",
    ]
    return lines


def prediction_comparison_section(res_v2: dict, pred_v1: dict) -> list[str]:
    sim = res_v2["_sim"]
    yd = sim["yd"]
    v1_slot = {s["player_id"]: s["slot"] for s in pred_v1["slots"]}

    rows = []
    for s in res_v2["slots"]:
        pid = s["player_id"]
        i = yd.index[pid]
        m = yd.meta[i]
        s1 = v1_slot.get(pid)
        if s1 is None:
            shift = "NEW (вне топ-20 в v1)"
            s1_str = ">20"
        else:
            d = s1 - s["slot"]  # positive = rose in v2
            shift = f"{d:+d}" if d != 0 else "0"
            s1_str = str(s1)
        big = "-" if m["big_rating"] is None else f"{m['big_rating']:.2f} ({m['big_maps']})"
        po = "-" if m["po_rating"] is None else f"{m['po_rating']:.2f} ({m['po_maps']})"
        mvp_tot = sum(m["mvp_counts"].values())
        evp_tot = sum(m["evp_counts"].values())
        se_mvp = m["mvp_counts"]["major"] + m["mvp_counts"]["super_elite"]
        eb_mvp = m["mvp_counts"]["elite"] + m["mvp_counts"]["big"]
        m_mvp = m["mvp_counts"]["medium"]
        se_evp = m["evp_counts"]["major"] + m["evp_counts"]["super_elite"]
        eb_evp = m["evp_counts"]["elite"] + m["evp_counts"]["big"]
        m_evp = m["evp_counts"]["medium"]
        rows.append((
            s["slot"],
            s["nick"],
            m["team"],
            s1_str,
            shift,
            big,
            po,
            f"{se_mvp}/{eb_mvp}/{m_mvp}",
            f"{se_evp}/{eb_evp}/{m_evp}",
            m["vp_count"],
            f"{m['major_titles']}/{m['super_elite_titles'] + m['elite_titles']}/{m['big_titles']}",
            f"{m['bad_events']}/{m['notable_events']}",
            f"{s['rank_p10']}-{s['rank_p90']}",
            pct(s["p_top20"]),
            num(s["expected_points"], 2),
        ))

    # Players dropped out of v1 Top 20
    v2_ids = {s["player_id"] for s in res_v2["slots"]}
    dropped = []
    for s1 in pred_v1["slots"]:
        if s1["player_id"] not in v2_ids:
            pid = s1["player_id"]
            b2 = int(sim["base"][yd.index[pid]]) if pid in yd.index else None
            p2 = float(sim["p_top20"][yd.index[pid]]) if pid in yd.index else 0.0
            dropped.append(f"**{s1['nick']}** (v1 `#{s1['slot']}` -> v2 база `#{b2}`, P(топ-20)={pct(p2)})")

    lines = [
        "## 3. Полный слепой прогноз v2 Top 20 2026 (рядом с v1)",
        "",
        f"Оптимизация под правила `+5 / +3 / 0` (10 000 прогонов Monte Carlo, `sigma = {res_v2['sigma']}`, `seed = {res_v2['seed']}`). "
        f"Ожидаемые очки v2: базовый порядок `{res_v2['expected_points_raw_order']:.3f}`, оптимизированный **`{res_v2['expected_points_optimised']:.3f}`** "
        f"(в v1 было `{pred_v1['expected_points_optimised']:.3f}`).",
        "",
        "Колонка `Сдвиг`: `+N` означает подъём в v2 относительно v1, `-N` — падение. Награды `MVP` и `EVP` показаны как `Major+SE / Elite+Big / Medium`; титулы — `Major / SE+Elite / Big`; `Bad` — турниры с рейтингом `< 1.00` из заметных.",
        "",
        md_table(
            ["v2", "Игрок", "Команда", "v1", "Сдвиг", "Big (карт)", "PO (карт)", "MVP", "EVP", "VP", "Титулы", "Bad", "10–90%", "P(20)", "Ожид."],
            rows,
        ),
        "",
    ]

    if dropped:
        lines.append("**Вылетели из топ-20 по сравнению с v1:** " + "; ".join(dropped) + ".")
        lines.append("")

    if res_v2["moved"]:
        lines.append("### Что сдвинула оптимизация Monte Carlo в v2")
        lines.append("")
        lines.append(md_table(
            ["Игрок", "Базовое место v2", "Место после оптимизации", "Прирост ожид. очков"],
            [(m["nick"], m["base_rank"], m["to_slot"],
              num(m["expected_points_change_vs_raw_slot"], 3) if m["expected_points_change_vs_raw_slot"] is not None else "новый в топ-20")
             for m in res_v2["moved"]],
        ))
        lines.append("")
    else:
        lines.append("Оптимизация Monte Carlo подтвердила базовый порядок v2 без перестановок.")
        lines.append("")

    # Bubble #21-28
    b_rows = []
    for b in res_v2["bubble"][:8]:
        pid = b["player_id"]
        s1 = v1_slot.get(pid)
        m = yd.meta[yd.index[pid]]
        b_rows.append((
            b["base_rank"], b["nick"], b["team"],
            str(s1) if s1 else ">20",
            f"{m['big_rating'] or 0:.2f} ({m['big_maps']})",
            m["vp_count"], f"{m['bad_events']}/{m['notable_events']}",
            pct(b["p_top20"]), f"{b['rank_p10']}-{b['rank_p90']}",
        ))
    lines += [
        "### Пузырь v2 (ближайшие за топ-20)",
        "",
        md_table(["База v2", "Игрок", "Команда", "Место v1", "Big (карт)", "VP", "Bad", "P(топ-20)", "Коридор 10–90%"], b_rows),
        "",
    ]

    # Factor contributions for top 25
    order = np.argsort(sim["base"])
    w = sim["w"]
    f_rows = []
    for i in order[:25]:
        c = yd.X[i] * w
        # Group cleanly so table stays readable
        ratings_c = c[0] + c[1] + c[2] + c[3] + c[4] + c[5]
        sample_c = c[6] + c[7]
        mvp_c = c[8] + c[9] + c[10]
        evp_c = c[11] + c[12] + c[13]
        vp_c = c[14]
        titles_c = c[15] + c[16]
        bad_c = c[17]
        f_rows.append((
            int(sim["base"][i]), yd.meta[i]["nick"],
            f"{ratings_c:+.2f}", f"{sample_c:+.2f}", f"{mvp_c:+.2f}", f"{evp_c:+.2f}",
            f"{vp_c:+.2f}", f"{titles_c:+.2f}", f"{bad_c:+.2f}", f"**{float(c.sum()):.2f}**",
        ))
    lines += [
        "### Вклад групп факторов в v2 (топ-25 базовой модели)",
        "",
        md_table(["База", "Игрок", "Рейтинги+Clutch", "Объём+LowSample", "MVP", "EVP (ранг)", "VP", "Титулы", "Bad events", "Итого"], f_rows),
        "",
    ]
    return lines


def blind_revealed_test_section(res_v2: dict, pred_v1: dict) -> list[str]:
    sim = res_v2["_sim"]
    yd = sim["yd"]
    v1_opt = {s["player_id"]: s["slot"] for s in pred_v1["slots"]}
    v1_raw = {s["player_id"]: s["slot"] for s in pred_v1["raw_order"]}
    v2_opt = {s["player_id"]: s["slot"] for s in res_v2["slots"]}

    # Load v1 full pool ranks from data/ranking_2026.csv so we can show exact pool rank for >20 too
    import pandas as pd
    df1 = pd.read_csv(DATA / "ranking_2026.csv")
    v1_pool = dict(zip(df1["player_id"], df1["rank"]))

    rows = []
    tot_v1_opt = tot_v1_raw = tot_v2_opt = tot_v2_base = 0
    mae_v1 = []
    mae_v2 = []

    for r in REVEALED_2026:
        pid = r["player_id"]
        act = r["rank"]
        s1_opt = v1_opt.get(pid)
        s1_raw = v1_raw.get(pid)
        p1 = int(v1_pool.get(pid, 99))
        s2_opt = v2_opt.get(pid)
        p2 = int(sim["base"][yd.index[pid]]) if pid in yd.index else 99

        pts1_opt = slot_points(s1_opt, act)
        pts1_raw = slot_points(s1_raw, act)
        pts2_opt = slot_points(s2_opt, act)
        pts2_base = slot_points(p2 if p2 <= 20 else None, act)

        tot_v1_opt += pts1_opt
        tot_v1_raw += pts1_raw
        tot_v2_opt += pts2_opt
        tot_v2_base += pts2_base
        mae_v1.append(abs((s1_opt if s1_opt else p1) - act))
        mae_v2.append(abs((s2_opt if s2_opt else p2) - act))

        rows.append((
            f"**#{act}**",
            r["nick"],
            f"#{s1_opt}" if s1_opt else f"вне топ-20 (пул #{p1})",
            f"{(s1_opt if s1_opt else p1) - act:+d}",
            pts1_opt,
            f"#{s2_opt}" if s2_opt else f"вне топ-20 (пул #{p2})",
            f"{(s2_opt if s2_opt else p2) - act:+d}",
            pts2_opt,
            f"#{p2}",
        ))

    rows.append((
        "**Итого (6 мест)**",
        f"MAE: v1 `{np.mean(mae_v1):.2f}` -> v2 **`{np.mean(mae_v2):.2f}`**",
        f"баз. v1: {tot_v1_raw} очк.",
        "-",
        f"**{tot_v1_opt} / 30**",
        f"баз. v2: {tot_v2_base} очк.",
        "-",
        f"**{tot_v2_opt} / 30**",
        f"Δ = **{tot_v2_opt - tot_v1_opt:+d}** очк.",
    ))

    return [
        "## 4. Независимый слепой тест на уже открытых местах `#15–#20` HLTV 2026",
        "",
        "Эти 6 мест (опубликованы HLTV 23–28 декабря 2026) **не использовались** при разработке, выборе фич, калибровке `lam`/`sigma` и обучении `v2`. "
        "Максимум за 6 мест = `30` очков (`6 × 5`).",
        "",
        md_table(
            ["Факт HLTV", "Игрок", "Прогноз v1", "Ошибка v1", "Очки v1", "Слепой прогноз v2", "Ошибка v2", "Очки v2", "База v2 (пул)"],
            rows,
        ),
        "",
    ]


def future_v3_section() -> list[str]:
    return [
        "## 5. Как пересобрать финальную v3 после 9 января 2027 (под декабрь 2027)",
        "",
        "После церемонии HLTV Awards (9 января 2027) сохраните полный официальный список 2026 года в `data/actual_top20_2026.json` (в том же формате, что `data/actual_top20_2025.json`: `{\"year\": 2026, \"top20\": [{\"rank\": 1, \"player_id\": ..., \"nick\": ...}, ...]}`), затем в декабре 2027 соберите сырые данные 2027 года и выполните в PowerShell:",
        "",
        "```powershell",
        "# 1. Обучить v3 на трёх годах (2024 + 2025 + 2026) с LOYO-проверкой и откалибровать sigma",
        ".\\.venv\\Scripts\\python.exe src\\model_v2.py --train-years 2024 2025 2026 --predict-year 2027 --out-suffix v3 --recalibrate",
        ".\\.venv\\Scripts\\python.exe src\\optimize_contest_v2.py --predict-year 2027 --out-suffix v3",
        "```",
        "",
        "Чтобы воспроизвести текущий слепой отчёт `v2` полностью оффлайн (без обращения к сети):",
        "",
        "```powershell",
        ".\\.venv\\Scripts\\python.exe src\\run_all_v2.py",
        "```",
        "",
    ]


def generate(write: bool = True) -> str:
    w1 = model.load_weights()
    w2 = m2.load_weights()
    pred_v1 = m2.load_json(ROOT / "prediction_v1.json")
    res_v2 = oc2.optimise(year=2026, weights=w2, write=False)

    lines = [
        "# HLTV Top 20 2026 — Модель v2 (слепой пересчёт без подглядывания)",
        "",
        "Отчёт сгенерирован автоматически (`src/report_v2.py`) из `data/players_v2_*.json` и `data/weights_v2.json`. "
        "Файлы v1 (`report_v1.md`, `prediction_v1.json`, `report.md`) не изменены.",
        "",
    ]
    lines += data_status_section()
    lines += backtest_comparison_section(w1, w2)
    lines += features_and_weights_section(w2)
    lines += prediction_comparison_section(res_v2, pred_v1)
    lines += blind_revealed_test_section(res_v2, pred_v1)
    lines += future_v3_section()

    text = "\n".join(lines) + "\n"
    if write:
        REPORT_V2.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    generate(write=True)
    print(f"Report saved: {REPORT_V2}")


if __name__ == "__main__":
    main()
