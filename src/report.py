"""Generate report.md (Russian) from the data files. Nothing is hard-coded that can go stale.

CLI: python src/report.py   (needs data/weights.json and data/contest_2026.json, i.e. after run_all.py)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

import model
import optimize_contest as oc

ROOT = model.ROOT
DATA = model.DATA
REPORT = ROOT / "report.md"
NOTES = DATA / "notes.md"
FEATS_RU = {"po": "PO рейтинг", "big": "Big рейтинг", "lan": "LAN рейтинг", "maj": "Majors рейтинг",
            "top5": "Top5 LAN рейтинг", "clutch": "Clutch", "volume": "Объем Big",
            "se_mvp": "MVP супер-элит", "e_mvp": "MVP элит", "m_mvp": "MVP средние",
            "se_evp": "EVP супер-элит", "e_evp": "EVP элит", "m_evp": "EVP средние"}
PS_PY = str(ROOT / ".venv" / "Scripts" / "python.exe")
PS_RUN = str(ROOT / "src" / "run_all.py")


def md_table(headers, rows) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def pct(x) -> str:
    return "-" if x is None else f"{100 * x:.0f}%"


def num(x, d=2) -> str:
    return "-" if x is None else f"{x:.{d}f}"


def collected_status() -> tuple[str, str, int]:
    dates = []
    for f in sorted((DATA / "raw").glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8-sig"))
        if isinstance(d, dict) and "collected_at" in d:
            dates.append(d["collected_at"])
    return min(dates), max(dates), len(dates)


def status_section(sg: dict) -> list[str]:
    lo, hi, n = collected_status()
    lines = ["## Статус данных", "",
             f"- Сырые данные собраны с {lo} по {hi} (UTC), файлов с отметкой времени: {n}.",
             "- Источник: HLTV, файлы data/raw/. При пересчете сеть не используется."]
    if sg["singapore_evp_official"]:
        lines.append("- EVP Сингапура: официальный список HLTV.")
    else:
        lines.append("- EVP Сингапура: оценочный список, не официальный. Для каждого игрока из списка в прогноз "
                     "берется его ожидаемое число EVP (вероятность). В симуляции EVP выпадает случайно "
                     "с этой вероятностью.")
        lines += ["", md_table(["Игрок", "Команда", "Вероятность EVP", "Рейтинг на Сингапуре"],
                               [(e["nick"], e["team"], f"{e['prob']:.2f}", num(e.get("event_rating")))
                                for e in sg["evp"]]), ""]
    return lines


def predict_section(res: dict) -> list[str]:
    yd = res["_sim"]["yd"]
    rows = [slot_row(yd, s) for s in res["slots"]]
    return ["## Итоговый предикт Топ-20", "",
            f"Порядок - итоговый (места 1-20). Ожидаемые очки всего: {num(res['expected_points_optimised'], 2)}. "
            "MVP и EVP показаны как супер-элит / элит / средние турниры. EVP супер-элит может быть дробным "
            "(ожидаемое значение).",
            "",
            md_table(["Место", "Игрок", "Команда", "Rating Big (карт)", "Rating PO (карт)",
                      "Rating Majors (карт)", "MVP (супер/элит/средние)", "EVP (супер/элит/средние)",
                      "Коридор мест 10-90%", "P(топ-20)", "Ожидаемые очки"], rows), ""]


def slot_row(yd, rec) -> tuple:
    i = yd.index[rec["player_id"]]
    x = yd.meta[i]
    f = dict(zip(model.FEATURES, yd.X[i]))
    big = "-" if x["big_rating"] is None else f"{x['big_rating']:.2f} ({x['big_maps']})"
    po = "-" if x["po_rating"] is None else f"{x['po_rating']:.2f} ({x['po_maps']})"
    maj = "-" if x["maj_rating"] is None else f"{x['maj_rating']:.2f} ({x['maj_maps']})"
    mvp = f"{int(f['se_mvp'])}/{int(f['e_mvp'])}/{int(f['m_mvp'])}"
    evp = f"{f['se_evp']:.1f}/{f['e_evp']:.0f}/{f['m_evp']:.0f}"
    return (rec["slot"], rec["nick"], rec["team"], big, po, maj, mvp, evp,
            f"{rec['rank_p10']}-{rec['rank_p90']}", pct(rec["p_top20"]), num(rec["expected_points"], 2))


def comment_section() -> list[str]:
    lines = ["## Комментарий", ""]
    if NOTES.exists():
        lines += [NOTES.read_text(encoding="utf-8-sig").strip(), ""]
    else:
        lines += ["Комментария нет (файл data/notes.md не создан).", ""]
    return lines


def moved_section(res: dict, max_shift: float) -> list[str]:
    lines = ["## Что сдвинула оптимизация", ""]
    lines.append(f"- Ожидаемые очки в базовом порядке: {num(res['expected_points_raw_order'], 3)}; "
                 f"в итоговом: {num(res['expected_points_optimised'], 3)}.")
    if not res["moved"]:
        lines.append("- Оптимизация никого не сдвинула: среди всех расстановок из этих кандидатов порядок модели "
                     "уже даёт максимум ожидаемых очков.")
    else:
        rows = [(m["nick"], m["base_rank"], m["to_slot"], num(m["expected_points_change_vs_raw_slot"], 3)
                 if m["expected_points_change_vs_raw_slot"] is not None else "новый в топ-20")
                for m in res["moved"]]
        lines += ["", md_table(["Игрок", "Базовое место", "Место после оптимизации",
                                "Изменение ожидаемых очков"], rows)]
    lines.append("")
    return lines


def backtest_section(weights: dict, sg_years: list) -> list[str]:
    m = weights["metrics"]
    rows = []
    labels = [("in_sample_2025_fit2025", "2025, на том же году (веса подобраны по 2025, оценка завышена)"),
              ("oos_2024_fit2025", "2024, проверка на другом году (веса подобраны по 2025)"),
              ("oos_2025_fit2024", "2025, проверка на другом году (веса подобраны по 2024)"),
              ("uncalibrated_w0_2024", "2024, исходные веса"),
              ("uncalibrated_w0_2025", "2025, исходные веса")]
    for key, label in labels:
        r = m[key]
        rows.append((label, r["contest_points"], r["exact_hits"], r["near_hits"], r["top20_overlap"],
                     num(r["spearman"], 3), num(r["kendall_tau"], 3)))
    lines = ["## Бэктест", "",
             "Очки контеста: 5 за точное место, 3 за место, отличающееся на 1-2, идеал = 100. "
             "Честная оценка - строки 'проверка на другом году'; строка 2025 'на том же году' только для справки.", "",
             md_table(["Режим", "Очки", "Точных", "Близких", "Пересечение с топ-20", "Spearman", "Kendall"], rows),
             "", "### Выбор силы удержания весов", "",
             md_table(["Сила удержания", "Оценка (очки + 20 x tau)", "Очки: проверка на 2024", "Очки: проверка на 2025"],
                      [(g["lam"], num(g["score"], 2), g["oos_2024_fit2025"]["contest_points"],
                        g["oos_2025_fit2024"]["contest_points"]) for g in weights["lam_grid"]]),
             "", f"Выбрана сила удержания {weights['lam']} (максимум оценки).", "",
             "### Веса", "",
             md_table(["Фактор", "Исходные веса", "Итоговые (подобраны по 2025)",
                       "Подобраны по 2024", "Совместные 2025+2024 (проверка)"],
                      [(FEATS_RU[f], model.W0[f], num(weights["weights"][f], 3),
                        num(weights["weights_fit_2024"][f], 3), num(weights["weights_joint"][f], 3))
                       for f in model.FEATURES]), "",
             "### Ошибки по игрокам 2025", "",
             "Предсказанное место - место в пуле кандидатов (не в топ-20). Ошибка = предсказание минус факт.", ""]
    bt = weights["backtest_2025"]
    lines.append(md_table(["Факт", "Игрок", "Предсказано (на том же году)", "Ошибка", "Очки",
                           "Предсказано (проверка на другом году, веса с 2024)", "Очки (проверка)"],
                          [(r["actual_rank"], r["nick"], r["predicted_rank"],
                            f"{r['predicted_rank'] - r['actual_rank']:+d}", r["points"],
                            r["predicted_rank_oos"], r["points_oos"]) for r in bt]))
    lines.append("")
    return lines


def promised_points(R: np.ndarray) -> np.ndarray:
    """Points the simulation 'promised' the base order.

    R: (20, n_sim) simulated ranks of the base top 20; row k is the player the model put in slot k+1.
    Scoring is the contest rule: 5 for the exact slot, 3 for 1-2 places off, 0 otherwise or outside the top 20.
    Returns the points for each simulation (length n_sim).
    """
    slots = np.arange(1, R.shape[0] + 1)[:, None]
    d = np.abs(R - slots)
    return np.where(R <= 20, np.where(d == 0, 5, np.where(d <= 2, 3, 0)), 0).sum(axis=0)


def past_points_section(weights: dict) -> list[str]:
    """Points the simulation promised to the base order on past years vs the points it really scored."""
    sigma = float(weights["sigma"]["sigma"])
    rows = []
    for year, key, label in [(2025, "weights_fit_2024", "веса с 2024"), (2024, "weights", "веса с 2025")]:
        yd = model.build_year(year)
        w = model.weights_vector(weights[key])
        base = oc.base_ranks(yd.X @ w)
        base_top = np.argsort(base)[:20]          # slot order: slot k+1 is base_top[k]
        top20 = [yd.ids[i] for i in base_top]
        real = model.contest_points(top20, yd.actual)
        ranks = oc.simulate_ranks(yd.X, w, sigma)
        pts = promised_points(ranks[base_top])
        lo, hi = np.percentile(pts, [5, 95])
        rows.append((year, label, num(float(pts.mean()), 1), f"{lo:.0f} - {hi:.0f}", real))
    return ["### Сколько очков симуляция обещала базовому порядку и сколько он набрал на самом деле", "",
            f"Симуляция с учетом неопределенности (sigma = {num(sigma, 2)}, {oc.N_SIM} прогонов, "
            f"фиксированное зерно {oc.SEED}). Места базового порядка фиксированы (слоты 1-20), "
            "а симулированные места играют роль реального результата. "
            "Сколько очков симуляция обещала базовому порядку и сколько он набрал на самом деле.", "",
            md_table(["Год", "Веса", "Обещано симуляцией (среднее)", "Диапазон 5-95%",
                      "Набрано на самом деле"], rows), ""]


def stability_section(weights: dict, res: dict, yd) -> list[str]:
    sets = [("2025 (итоговые)", weights["weights"]), ("2024", weights["weights_fit_2024"]),
            ("совместные 2025+2024", weights["weights_joint"]), ("исходные", model.W0)]
    ranks = {name: oc.base_ranks(yd.X @ model.weights_vector(w)) for name, w in sets}
    rows = []
    for s in res["slots"]:
        i = yd.index[s["player_id"]]
        rows.append([s["slot"], s["nick"]] + [int(ranks[n][i]) for n, _ in sets])
    for b in res["bubble"]:
        i = yd.index[b["player_id"]]
        rows.append(["запас", b["nick"]] + [int(ranks[n][i]) for n, _ in sets])
    return ["## Устойчивость", "",
            "Базовое место каждого игрока итогового топ-20 и пяти игроков пузыря при четырех наборах весов.", "",
            md_table(["Итоговое место", "Игрок"] + [n for n, _ in sets], rows), ""]


def factors_section(weights: dict, yd, w, base) -> list[str]:
    order = np.argsort(base)
    feats = model.FEATURES
    rows = []
    for i in order[:25]:
        contrib = yd.X[i] * w
        pen = float(yd.X[i] @ w - yd.Xu[i] @ w)
        rows.append([int(base[i]), yd.meta[i]["nick"]] + [f"{c:+.2f}" for c in contrib]
                    + [f"{float(contrib.sum()):.2f}", f"{pen:+.2f}"])
    return ["## Вклад факторов (топ-25 базовой модели)", "",
            "Вклад = значение признака, умноженное на вес. Штраф = оценка минус оценка с рейтингами "
            "без поправки на малое число карт.", "",
            md_table(["Место", "Игрок"] + [FEATS_RU[f] for f in feats] + ["Итого", "Штраф"], rows), ""]


def disputed_section(weights: dict, yd, sim, base) -> list[str]:
    lines = ["## Спорные места", ""]
    idx_by_base = {int(base[i]): i for i in range(len(base))}
    top = [idx_by_base[k] for k in range(2, 6)]
    lines.append("Вероятность, что A финиширует выше B, по симуляции, для мест 2-5 базовой модели:")
    lines.append("")
    rows = []
    for a in range(len(top)):
        for b in range(a + 1, len(top)):
            ia, ib = top[a], top[b]
            p = float((sim["ranks"][ia] < sim["ranks"][ib]).mean())
            adjacent = "да" if b == a + 1 else "нет"
            rows.append((f"{yd.meta[ia]['nick']} (база {int(base[ia])})",
                         f"{yd.meta[ib]['nick']} (база {int(base[ib])})", adjacent, pct(p)))
    lines += [md_table(["A", "B", "Соседние", "P(A выше B)"], rows), ""]
    moll = [i for i, m in enumerate(yd.meta) if m["nick"].lower() == "molodoy"]
    if moll:
        i = moll[0]
        m = yd.meta[i]
        sg_mvp = lambda a: a["kind"] == "mvp" and a["event_id"] == model.SINGAPORE_EVENT_ID
        players = model.load_players(2026)
        p = players[m["player_id"]]
        w = model.weights_vector(weights["weights"])
        f_without = model.player_features(p, True, drop_slices=("majors",), drop_awards=sg_mvp,
                                          sg_amount=m["sg_amount"])
        s_with = float(yd.X[i] @ w)
        s_without = float(sum(f_without[f] * w[j] for j, f in enumerate(model.FEATURES)))
        others = np.delete(yd.X @ w, i)
        rank_with = int(base[i])
        rank_without = int(1 + np.sum(others > s_without))
        lines += ["### molodoy: с MVP Сингапура и без него (и без Majors)", "",
                  md_table(["Вариант", "Базовое место в пуле", "Оценка модели"],
                           [("Как есть", rank_with, num(s_with, 2)),
                            ("Без MVP Сингапура и без Majors", rank_without, num(s_without, 2))]),
                  ""]
    else:
        lines += ["molodoy не в пуле 2026, проверка без MVP Сингапура пропущена.", ""]
    mid = [(float(sim["p_top20"][i]), i) for i in range(len(yd.ids))
           if 0.25 <= sim["p_top20"][i] <= 0.75]
    mid.sort(reverse=True)
    lines += ["### Игроки с P(топ-20) от 25% до 75%", ""]
    lines.append(md_table(["Игрок", "Базовое место", "P(топ-20)", "Коридор 10-90%"],
                          [(yd.meta[i]["nick"], int(base[i]), pct(p), f"{int(sim['p10'][i])}-{int(sim['p90'][i])}")
                           for p, i in mid] or [("нет", "-", "-", "-")]))
    lines.append("")
    return lines


def bubble_section(yd, sim, base) -> list[str]:
    order = np.argsort(base)
    rows = []
    for i in order[20:25]:
        rows.append((int(base[i]), yd.meta[i]["nick"], yd.meta[i]["team"], pct(sim["p_top20"][i]),
                     f"{int(sim['p10'][i])}-{int(sim['p90'][i])}"))
    return ["## Пузырь #21-25", "",
            md_table(["Базовое место", "Игрок", "Команда", "P(топ-20)", "Коридор 10-90%"], rows), ""]


def howto_section() -> list[str]:
    return ["## Как обновить", "",
            "Полный пересчет (с перестройкой данных и калибровкой, сеть не нужна). Команда для PowerShell:", "",
            "```powershell",
            f'& "{PS_PY}" "{PS_RUN}"',
            "```", "",
            "Если изменился файл data\\singapore_evp.json (например, HLTV опубликовал официальный список EVP), "
            "достаточно пересчета без перестройки и калибровки:", "",
            "```powershell",
            f'& "{PS_PY}" "{PS_RUN}" --recalc-only',
            "```", ""]


def generate(write: bool = True) -> str:
    weights = model.load_weights()
    sg = model.load_singapore()
    res = oc.optimise(weights, write=False)
    sim = res["_sim"]
    yd = sim["yd"]
    base = sim["base"]
    w = model.weights_vector(weights["weights"])
    lines = ["# Прогноз Топ-20 HLTV 2026", "",
             "Отчет сгенерирован из data/ (src/report.py). Числа не редактируются вручную.", ""]
    lines += status_section(sg)
    lines += predict_section(res)
    lines += comment_section()
    shifts = []
    for s in res["slots"]:
        i = yd.index[s["player_id"]]
        shifts.append(abs(float(np.mean(sim["ranks"][i])) - int(base[i])))
    lines += moved_section(res, max(shifts))
    lines += backtest_section(weights, [])
    lines += past_points_section(weights)
    lines += stability_section(weights, res, yd)
    lines += factors_section(weights, yd, w, base)
    lines += disputed_section(weights, yd, sim, base)
    lines += bubble_section(yd, sim, base)
    lines += howto_section()
    text = "\n".join(lines) + "\n"
    if write:
        REPORT.write_text(text, encoding="utf-8")
    return text


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    generate(write=True)
    print(f"отчет: {REPORT}")


if __name__ == "__main__":
    main()
