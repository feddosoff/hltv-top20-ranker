"""Run the whole pipeline. No network access in either mode.

  python src/run_all.py               build datasets, calibrate, rank, optimise, report
  python src/run_all.py --recalc-only reuse data/players_2026.json and data/weights.json (incl. saved sigma),
                                      reread data/singapore_evp.json, rerun ranking, simulation and report
"""
from __future__ import annotations

import sys

import build_dataset
import model
import optimize_contest as oc
import report


def print_final_top20(res: dict) -> None:
    print("\nФинальный топ-20 (оптимизированный порядок):")
    for s in res["slots"]:
        print(f"{s['slot']:2d}. {s['nick']:<12s} {s['team']:<18s} P(топ-20)={s['p_top20'] * 100:5.1f}% "
              f"коридор {s['rank_p10']}-{s['rank_p90']} ожид.очки={s['expected_points']:.2f}")
    print(f"ожидаемые очки: базовый порядок {res['expected_points_raw_order']:.3f}, "
          f"оптимизированный {res['expected_points_optimised']:.3f}")


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    recalc_only = "--recalc-only" in argv
    unknown = [a for a in argv if a != "--recalc-only"]
    if unknown:
        print(f"неизвестные аргументы: {unknown}")
        return 2
    if not recalc_only:
        print("== 1. Сборка данных из data/raw")
        summary = build_dataset.build_all()
        for year, info in summary.items():
            print(f"   {year}: событий {info['events']}, игроков {info['players']}, тиры {info['tiers']}")
        print("== 2. Калибровка весов")
        weights = model.calibrate()
        print(f"   lam = {weights['lam']}")
        print("== 3. Калибровка sigma")
        info = oc.calibrate_sigma(weights)
        oc.save_sigma(info)
        print(f"   sigma = {info['sigma']}, наблюдено {info['observed_oos_mean_abs_dev']}, "
              f"симуляция {info['simulated_mean_abs_dev_at_sigma']}")
    else:
        print("== --recalc-only: данные и веса не пересчитываются")
    weights = model.load_weights()
    if "sigma" not in weights:
        raise RuntimeError("В data/weights.json нет sigma. Запустите run_all.py без --recalc-only.")
    print("== 4. Ранжирование 2026")
    df = model.rank_2026(weights)
    print(f"   кандидатов: {len(df)}; файл {model.RANKING_CSV}")
    print("== 5. Симуляция и назначение")
    res = oc.optimise(weights, write=True)
    print(f"   файлы: {oc.CONTEST_JSON}, {oc.PROB_CSV}")
    print("== 6. Отчет")
    report.generate(write=True)
    print(f"   {report.REPORT}")
    print_final_top20(res)
    return 0


def cli(argv: list[str]) -> int:
    """Run main, turning input-data problems into a short Russian message and exit code 1."""
    try:
        return main(argv)
    except model.DataError as exc:
        print(f"ОШИБКА ДАННЫХ: {exc}")
        return 1
    except ValueError as exc:
        print(f"ОШИБКА ДАННЫХ: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(cli(sys.argv[1:]))
