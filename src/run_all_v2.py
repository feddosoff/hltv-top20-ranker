"""Run the full offline v2 pipeline without touching any v1 files.

  python src/run_all_v2.py
  python src/run_all_v2.py --recalc-only
"""
from __future__ import annotations

import sys

import build_dataset_v2
import model_v2 as m2
import optimize_contest_v2 as oc2
import report_v2


def main(argv: list[str]) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    recalc_only = "--recalc-only" in argv
    if not recalc_only:
        print("== 1. Сборка датасета v2 (data/raw + data/raw_v2)")
        for yr in (2024, 2025, 2026):
            info = build_dataset_v2.build_year_v2(yr)
            print(f"   {yr}: events={info['events']} players={info['players']} "
                  f"evp_order={info['evp_order']} vp={info['vp_sections']} event_stats={info['event_stats']}")
        print("== 2. Калибровка весов v2 (LOYO 2024+2025 -> совместные веса)")
        weights = m2.calibrate(train_years=(2024, 2025))
        print(f"   lam = {weights['lam']}")
        for yr in (2024, 2025):
            mm = weights["metrics"][f"oos_{yr}"]
            print(f"   OOS {yr}: pts={mm['contest_points']} overlap={mm['top20_overlap']}/20 "
                  f"spearman={mm['spearman']:.3f} kendall={mm['kendall_tau']:.3f}")
        print("== 3. Калибровка sigma v2 (строго по LOYO 2024+2025)")
        sig = oc2.calibrate_sigma(weights)
        weights["sigma"] = sig
        m2.save_json(m2.WEIGHTS_V2_PATH, weights)
        print(f"   sigma = {sig['sigma']} (obs={sig['observed_oos_mean_abs_dev']}, sim={sig['simulated_mean_abs_dev_at_sigma']})")
    else:
        print("== --recalc-only: веса и датасет не пересчитываются")

    weights = m2.load_weights()
    print("== 4. Слепое ранжирование 2026 (v2)")
    df, _, _ = m2.rank_year(2026, weights, write_csv=m2.RANKING_V2_CSV)
    print(f"   кандидатов: {len(df)}, файл: {m2.RANKING_V2_CSV}")

    print("== 5. Симуляция Monte Carlo и оптимизация (v2)")
    res = oc2.optimise(year=2026, weights=weights, write=True)
    print(f"   ожидаемые очки: базовый {res['expected_points_raw_order']:.3f}, "
          f"оптимизированный {res['expected_points_optimised']:.3f}")

    print("== 6. Генерация report_v2.md (включая независимый тест на #15-#20)")
    report_v2.generate(write=True)
    print(f"   отчёт: {report_v2.REPORT_V2}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
