"""Core checks. Run: python tests/test_core.py  (plain asserts, no pytest needed).

Real data files are only read. The official-mode check works on a temporary copy of the JSON
that is passed to the function as an argument.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import model  # noqa: E402
import optimize_contest as oc  # noqa: E402

DATA = ROOT / "data"
SG_PATH = DATA / "singapore_evp.json"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_contest_points() -> None:
    actual = [f"p{i}" for i in range(1, 21)]
    assert model.contest_points(actual, actual) == 100
    shift2 = actual[2:] + ["x1", "x2"]           # every actual player is 2 places away
    assert model.contest_points(shift2, actual) == 3 * 18
    shift3 = actual[3:] + ["x1", "x2", "x3"]     # every actual player is 3 places away
    assert model.contest_points(shift3, actual) == 0
    assert model.contest_points(["x%d" % i for i in range(20)], actual) == 0
    detail = model.contest_detail(actual, actual)
    assert sum(1 for d in detail if d[3] == 5) == 20


def test_shrinkage_formula() -> None:
    rec = {"maps": 30, "rating": 1.30}
    assert abs(model.shrunk(rec, 40) - (30 * 1.30 + 40) / 70) < 1e-12
    assert model.shrunk(None, 40) == 1.0
    assert model.shrunk(rec, 40, shrink=False) == 1.30


def test_assignment_distinct() -> None:
    rng = np.random.default_rng(1)
    n = 30
    ranks = np.array([rng.permutation(n) + 1 for _ in range(2000)]).T  # (n, sims)
    P = np.zeros((n, 20))
    for k in range(20):
        P[:, k] = (ranks == k + 1).mean(axis=1)
    E = oc.expected_matrix(P)
    rows, cols = linear_sum_assignment(E, maximize=True)
    assign = np.empty(20, dtype=int)
    assign[cols] = rows
    assert len(set(assign.tolist())) == 20, "назначение не дает 20 разных игроков"
    contest = DATA / "contest_2026.json"
    if contest.exists():
        slots = json.loads(contest.read_text(encoding="utf-8"))["slots"]
        assert len({s["player_id"] for s in slots}) == 20, "в contest_2026.json не 20 разных игроков"
    else:
        print("  (contest_2026.json нет, проверка файла пропущена)")


def test_weight_order_constraints() -> None:
    weights = model.load_weights()["weights"]
    for a, b, ratio in model.ORDER_CONSTRAINTS:
        assert weights[a] >= ratio * weights[b] - 1e-6, f"нарушено {a} >= {ratio}*{b}"
    w0 = model.W0
    for f in model.FEATURES:
        assert 0.1 * w0[f] - 1e-9 <= weights[f] <= 4 * w0[f] + 1e-9, f"{f} вне границ"


def test_column_sums_of_P() -> None:
    rng = np.random.default_rng(7)
    n = 25
    ranks = np.array([rng.permutation(n) + 1 for _ in range(500)]).T
    P = np.zeros((n, 20))
    for k in range(20):
        P[:, k] = (ranks == k + 1).mean(axis=1)
    assert P.sum(axis=1).max() <= 1 + 1e-12
    assert np.allclose(P.sum(axis=0), 1.0, atol=1e-12)
    csv = DATA / "prob_matrix_2026.csv"
    if csv.exists():
        import pandas as pd
        df = pd.read_csv(csv)
        P_real = df[[f"p_slot_{k}" for k in range(1, 21)]].to_numpy()
        assert P_real.sum(axis=1).max() <= 1 + 1e-5, "строка P больше 1"
        assert np.allclose(P_real.sum(axis=0), 1.0, atol=1e-4), "столбец P не равен 1"
    else:
        print("  (prob_matrix_2026.csv нет, проверка файла пропущена)")


def test_singapore_official_on_temp_copy() -> None:
    before = sha(SG_PATH)
    players = model.load_players(2026)
    tmpdir = Path(tempfile.mkdtemp(prefix="sg_test_"))
    try:
        tmp = tmpdir / "singapore_evp.json"
        shutil.copy(SG_PATH, tmp)
        sg = json.loads(tmp.read_text(encoding="utf-8"))
        sg["singapore_evp_official"] = True
        for e in sg["evp"]:  # official list: only nick/player_id, no proxy fields
            for k in ("proxy", "prob", "event_rating", "team"):
                e.pop(k, None)
        tmp.write_text(json.dumps(sg, ensure_ascii=False), encoding="utf-8")
        sg_tmp = model.load_singapore(tmp)
        amounts, notes = model.singapore_amounts(players, sg_tmp)
        assert set(amounts.values()) == {1.0}, "в официальном режиме каждому должно быть 1"
        assert 11893 in amounts, "ZywOo должен получить EVP"
        assert len(amounts) == len(sg_tmp["evp"]), "число начислений не совпадает со списком"
        # proxy mode on a synthetic copy gives probabilities instead of 1.0
        sg_proxy = json.loads(SG_PATH.read_text(encoding="utf-8"))
        sg_proxy["singapore_evp_official"] = False
        for e in sg_proxy["evp"]:
            e["prob"] = 0.85 if e.get("player_id") == 11893 else 0.5
            e["proxy"] = True
        amounts_p, _ = model.singapore_amounts(players, sg_proxy)
        assert abs(amounts_p[11893] - 0.85) < 1e-9
        # EVP for the event 8302 MVP is never added
        molodoy = [pid for pid, p in players.items() if p["nick"] == "molodoy"][0]
        sg_tmp["evp"].append({"nick": "molodoy", "player_id": molodoy, "prob": 0.5})
        amounts_m, notes_m = model.singapore_amounts(players, sg_tmp)
        assert molodoy not in amounts_m, "EVP начислен MVP события 8302"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    assert sha(SG_PATH) == before, "реальный singapore_evp.json изменился"


def test_unknown_nick_raises() -> None:
    players = model.load_players(2026)
    tmpdir = Path(tempfile.mkdtemp(prefix="sg_nick_"))
    try:
        tmp = tmpdir / "singapore_evp.json"
        sg = json.loads(SG_PATH.read_text(encoding="utf-8"))
        sg["evp"] = [{"nick": "NoSuchPlayerXYZ"}]
        sg["singapore_evp_official"] = True
        tmp.write_text(json.dumps(sg, ensure_ascii=False), encoding="utf-8")
        raised = False
        try:
            model.singapore_amounts(players, model.load_singapore(tmp))
        except ValueError as exc:
            raised = "не найден" in str(exc)
        assert raised, "неизвестный ник должен вызывать понятную ошибку"
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_promised_points_noise_off() -> None:
    """Constant weights, no noise: simulated ranks equal the base ranks, so the promised points are 100."""
    import report
    rng = np.random.default_rng(3)
    scores = rng.normal(size=60)
    base = oc.base_ranks(scores)
    top = np.argsort(base)[:20]              # slot k+1 is top[k]
    R = np.repeat(base[top][:, None], 50, axis=1)
    pts = report.promised_points(R)
    assert pts.shape == (50,) and (pts == 100).all(), pts[:5]
    # two places off for every slot gives 3 each, outside the top 20 gives 0
    shifted = np.repeat((base[top] + 2)[:, None], 1, axis=1)
    assert report.promised_points(shifted)[0] == 3 * 18


def _temp_sg(content: bytes):
    """Write bytes to a temporary singapore file; returns (dir, path)."""
    tmpdir = Path(tempfile.mkdtemp(prefix="sg_case_"))
    path = tmpdir / "singapore_evp.json"
    path.write_bytes(content)
    return tmpdir, path


def _sg_variant(**changes) -> bytes:
    sg = json.loads(SG_PATH.read_text(encoding="utf-8"))
    for k, v in changes.items():
        sg[k] = v
    return json.dumps(sg, ensure_ascii=False).encode("utf-8")


def test_bom_file_loads() -> None:
    before = sha(SG_PATH)
    data = b"\xef\xbb\xbf" + SG_PATH.read_bytes()
    tmpdir, path = _temp_sg(data)
    try:
        sg = model.load_singapore(path)
        expected_len = len(json.loads(SG_PATH.read_text(encoding="utf-8"))["evp"])
        assert isinstance(sg["evp"], list) and len(sg["evp"]) == expected_len and expected_len > 0
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)
    assert sha(SG_PATH) == before


def test_broken_json_clear_error() -> None:
    text = SG_PATH.read_text(encoding="utf-8")
    broken = text.replace('"nick": "KSCERATO",', '"nick": "KSCERATO"', 1)  # missing comma
    tmpdir, path = _temp_sg(broken.encode("utf-8"))
    try:
        try:
            model.load_singapore(path)
            raise AssertionError("битый JSON не вызвал ошибку")
        except model.DataError as exc:
            assert "строке" in str(exc) and path.name in str(exc), str(exc)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_official_leftover_proxy_raises() -> None:
    sg = json.loads(SG_PATH.read_text(encoding="utf-8"))
    sg["singapore_evp_official"] = True
    sg["evp"][0]["proxy"] = True  # synthetic leftover proxy marker
    tmpdir, path = _temp_sg(json.dumps(sg, ensure_ascii=False).encode("utf-8"))
    try:
        try:
            model.load_singapore(path)
            raise AssertionError("прокси-запись в официальном режиме не вызвала ошибку")
        except model.DataError as exc:
            assert "прокси" in str(exc), str(exc)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_official_empty_list_raises() -> None:
    tmpdir, path = _temp_sg(_sg_variant(singapore_evp_official=True, evp=[]))
    try:
        try:
            model.load_singapore(path)
            raise AssertionError("пустой список при официальном режиме не вызвал ошибку")
        except model.DataError as exc:
            assert "пуст" in str(exc), str(exc)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_official_flag_not_boolean_raises() -> None:
    tmpdir, path = _temp_sg(_sg_variant(singapore_evp_official="true"))
    try:
        try:
            model.load_singapore(path)
            raise AssertionError("строка вместо true/false не вызвала ошибку")
        except model.DataError as exc:
            assert "true или false" in str(exc), str(exc)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def main() -> None:
    tests = [test_contest_points, test_shrinkage_formula, test_assignment_distinct,
             test_weight_order_constraints, test_column_sums_of_P,
             test_singapore_official_on_temp_copy, test_unknown_nick_raises,
             test_bom_file_loads, test_broken_json_clear_error, test_official_leftover_proxy_raises,
             test_official_empty_list_raises, test_official_flag_not_boolean_raises,
             test_promised_points_noise_off]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"OK   {t.__name__}")
        except AssertionError as exc:
            failed += 1
            print(f"FAIL {t.__name__}: {exc}")
    print(f"итог: {len(tests) - failed} из {len(tests)} прошли")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
