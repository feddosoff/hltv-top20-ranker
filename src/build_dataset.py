"""Build data/players_{year}.json and data/event_tiers_{year}.json from data/raw.

No network access. Inputs in data/raw are read only.
Run: python src/build_dataset.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
YEARS = (2024, 2025, 2026)

# Fixed super elite ids given by the owner (card section 1).
SUPER_ELITE = {2024: [7148, 7524, 7435, 7436], 2025: [7902, 8042, 8034, 8038], 2026: [8301, 8302, 8240]}
# Order matters: it decides which team record is used for the player's team list (as in merge26.py).
SLICE_ORDER = ["lan_top20", "big_top20", "mvp_events_all", "mvp_events_playoffs", "majors", "lan_top5"]
TIER_RULE = ("super_elite: задано пользователем; elite: Big event по HLTV и >=6 команд топ-10 "
             "(или >=5 при 8 участниках); остальное medium")
# Text after the team block. "Formats" is added to the card list: 2024 pages have no VRS section.
BLOCK_END = ["VRS Ranking", "Show VRS", "Placements are", "Now playing", "Formats"]

WARNINGS: list[str] = []


def warn(msg: str) -> None:
    WARNINGS.append(msg)
    print("WARNING: " + msg)


def load_json(path: Path):
    with path.open(encoding="utf-8-sig") as fh:
        return json.load(fh)


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def num(s):
    """Parse a stats/awards rating or number. '-' or empty -> None."""
    if s in ("", "-", None):
        return None
    return float(str(s).replace("%", "").replace("+", "").replace(",", ""))


def parse_teams(text: str):
    """Return [(team, world_rank_or_None)] from the 'Teams attended' block, or None if no block.

    The world rank is the first '#N' line after a team name (card section 1).
    """
    i = text.find("Teams attended")
    if i < 0:
        return None
    ends = [text.find(term, i) for term in BLOCK_END]
    ends = [e for e in ends if e > 0]
    if not ends:
        return None
    block = text[i + len("Teams attended"): min(ends)]
    lines = [ln.strip() for ln in block.split("\n") if ln.strip()]
    teams = []
    for k, ln in enumerate(lines):
        if (re.fullmatch(r"#\d+", ln) and k > 0
                and not re.fullmatch(r"#\d+", lines[k - 1])
                and lines[k - 1] != "Show lineups"):
            teams.append((lines[k - 1], int(ln[1:])))
    return teams


def big_event_ids() -> set[int]:
    """Event ids that appear as /stats/players/<id>/...event=<eid> links on the big-event pages."""
    ids: set[int] = set()
    for name in ("page_mvp_big.json", "page_evp_big.json"):
        for link in load_json(RAW / name)["links"]:
            m = re.search(r"/stats/players/\d+/.*[?&]event=(\d+)", str(link[1]))
            if m:
                ids.add(int(m.group(1)))
    return ids


def parse_event(path: Path, big_ids: set[int]) -> dict:
    d = load_json(path)
    text = d["text"]
    eid = int(path.stem.split("_")[1])
    m = re.search(r"Date\tPrize pool[^\t\n]*\tTeams\tLocation\n([^\n]*)", text)
    head = m.group(1) if m else ""
    parts = head.split("\t") if head else []
    year = None
    if parts:
        ym = re.search(r"(\d{4})", parts[0])
        year = int(ym.group(1)) if ym else None
    teams_head = int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None
    slug = d["url"].rstrip("/").split("/")[-1]

    team_list = parse_teams(text)
    block_ok = bool(team_list)
    if not block_ok:
        warn(f"event {eid}: блок 'Teams attended' отсутствует или пуст; top5/top10/top20 = 0, tier = medium")
        team_list = []
    ranks = [r for _, r in team_list]
    top5 = sum(1 for r in ranks if r <= 5)
    top10 = sum(1 for r in ranks if r <= 10)
    top20 = sum(1 for r in ranks if r <= 20)
    if teams_head is None:
        warn(f"event {eid}: нет числа команд в шапке, беру число распознанных команд ({len(team_list)})")
        teams = len(team_list)
    else:
        teams = teams_head
        if block_ok and len(team_list) != teams_head:
            names = [n for n, _ in team_list]
            warn(f"event {eid}: распознано {len(team_list)} команд из {teams_head} в шапке; "
                 f"проверьте блок (распознанные: {names})")
    if year is None:
        warn(f"event {eid}: нет года в дате события")
    return dict(event_id=eid, slug=slug, big=eid in big_ids, head=head, teams=teams,
                top5=top5, top10=top10, top20=top20, year=year, block_ok=block_ok)


def classify(ev: dict, year: int) -> str:
    if ev["event_id"] in SUPER_ELITE.get(year, []):
        return "super_elite"
    if not ev["block_ok"]:
        return "medium"
    if ev["big"] and (ev["top10"] >= 6 or (ev["teams"] <= 8 and ev["top10"] >= 5)):
        return "elite"
    return "medium"


def load_events() -> dict[int, dict]:
    big = big_event_ids()
    events = {}
    for path in sorted(RAW.glob("event_*.json")):
        ev = parse_event(path, big)
        events[ev["event_id"]] = ev
    return events


def build_tiers(events: dict[int, dict], year: int) -> dict:
    rows = []
    for ev in sorted((e for e in events.values() if e["year"] == year), key=lambda e: e["event_id"]):
        tier = classify(ev, year)
        rows.append({"event_id": ev["event_id"], "slug": ev["slug"], "big": ev["big"], "head": ev["head"],
                     "teams": ev["teams"], "top5": ev["top5"], "top10": ev["top10"],
                     "top20": ev["top20"], "tier": tier})
    return {"year": year, "rule": TIER_RULE, "events": rows}


def load_stats(year: int, name: str) -> dict:
    d = load_json(RAW / f"stats_{year}_{name}.json")
    cols = d["columns"]
    rating_col = cols[-1]
    out = {}
    for r in d["rows"]:
        out[r["player_id"]] = dict(nick=r["nick"], teams=r["teams"], maps=int(r["Maps"]),
                                   rounds=int(r["Rounds"]), net_kills_24=num(r["Net Kills /24"]),
                                   eco_swing=num(r["Eco Swing"]), round_swing=num(r["Rnd Swing"]),
                                   rating=num(r[rating_col]))
    assert len(out) == len(d["rows"]), f"duplicate player_id in stats_{year}_{name}"
    return out


def load_awards(year: int, tiers: dict[int, str]) -> list[dict]:
    out = []
    for a in load_json(RAW / f"awards_{year}.json"):
        if a["event_id"] not in tiers:
            raise RuntimeError(f"Награда {a['kind']} за событие {a['event_id']} ({a['slug']}) "
                               f"не найдена среди событий {year} года")
        out.append(dict(kind=a["kind"], nick=a["nick"], player_id=a["player_id"], event=a["slug"],
                        event_id=a["event_id"], tier=tiers[a["event_id"]], rating=num(a["rating"])))
    return out


def build_players(year: int, tiers: dict[int, str]) -> dict:
    slices = {}
    for name in SLICE_ORDER:
        if (RAW / f"stats_{year}_{name}.json").exists():
            slices[name] = load_stats(year, name)
    for required in ("lan_top20", "big_top20", "mvp_events_playoffs", "majors", "lan_top5"):
        if required not in slices:
            raise RuntimeError(f"нет файла stats_{year}_{required}.json")
    awards = load_awards(year, tiers)
    by_award: dict[int, list] = {}
    for a in awards:
        by_award.setdefault(a["player_id"], []).append(
            {k: a[k] for k in ("kind", "event", "event_id", "tier", "rating")})
    ids = set().union(*[set(s) for s in slices.values()]) | set(by_award)
    players = []
    for pid in ids:
        first = next((slices[k][pid] for k in slices if pid in slices[k]), None)
        nick = first["nick"] if first else next(a["nick"] for a in awards if a["player_id"] == pid)
        team = first["teams"] if first else [None]
        stats = {}
        for k in slices:
            if pid in slices[k]:
                stats[k] = {x: y for x, y in slices[k][pid].items() if x not in ("nick", "teams")}
            else:
                stats[k] = None
        players.append(dict(player_id=pid, nick=nick, team=team, stats=stats,
                            awards=by_award.get(pid, [])))
    players.sort(key=lambda p: -((p["stats"]["big_top20"] or {}).get("rating") or 0))
    return dict(year=year, n_players=len(players), players=players)


def check_against_existing_2026(tiers_2026: dict, players_2026: dict) -> None:
    """Assert the 2026 tiers equal the existing data/event_tiers_2026.json (card section 1)."""
    old_path = DATA / "event_tiers_2026.json"
    if not old_path.exists():
        raise RuntimeError("нет data/event_tiers_2026.json для сверки")
    old = {e["event_id"]: e for e in load_json(old_path)["events"]}
    new = {e["event_id"]: e for e in tiers_2026["events"]}
    assert set(old) == set(new), f"набор событий 2026 отличается: {set(old) ^ set(new)}"
    for eid in old:
        assert old[eid]["tier"] == new[eid]["tier"], f"тир события {eid}: {old[eid]['tier']} != {new[eid]['tier']}"
        for key in ("big", "teams", "top5", "top10", "top20", "head", "slug"):
            if old[eid][key] != new[eid][key]:
                warn(f"событие {eid}: поле {key} отличается от старого файла: {old[eid][key]!r} != {new[eid][key]!r}")
    old_players = DATA / "players_2026.json"
    if old_players.exists():
        old_p = {p["player_id"]: p for p in load_json(old_players)["players"]}
        new_p = {p["player_id"]: p for p in players_2026["players"]}
        diff = [pid for pid in set(old_p) | set(new_p) if old_p.get(pid) != new_p.get(pid)]
        print(f"сверка players_2026: игроков в старом {len(old_p)}, в новом {len(new_p)}, отличаются {len(diff)}")


def build_all() -> dict:
    events = load_events()
    result = {}
    tiers_by_year = {}
    for year in YEARS:
        tiers_by_year[year] = build_tiers(events, year)
    sg = load_json(DATA / "singapore_evp.json")
    players = {}
    for year in YEARS:
        tiers = {e["event_id"]: e["tier"] for e in tiers_by_year[year]["events"]}
        for ev in tiers_by_year[year]["events"]:
            if ev["event_id"] in SUPER_ELITE[year] and ev["tier"] != "super_elite":
                raise RuntimeError(f"событие {ev['event_id']} должно быть super_elite")
        players[year] = build_players(year, tiers)
        if year == 2026:
            players[year]["singapore_evp_official"] = bool(sg["singapore_evp_official"])
    # 2026 tiers must match the existing file before anything is overwritten.
    check_against_existing_2026(tiers_by_year[2026], players[2026])
    for year in YEARS:
        p = players[year]
        if year == 2026:
            p = {"year": 2026, "singapore_evp_official": p.pop("singapore_evp_official"),
                 "n_players": p["n_players"], "players": p["players"]}
        save_json(DATA / f"players_{year}.json", p)
        save_json(DATA / f"event_tiers_{year}.json", tiers_by_year[year])
        result[year] = {"events": len(tiers_by_year[year]["events"]), "players": p["n_players"],
                        "tiers": {t: sum(1 for e in tiers_by_year[year]["events"] if e["tier"] == t)
                                  for t in ("super_elite", "elite", "medium")}}
    return result


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    summary = build_all()
    for year, info in summary.items():
        print(f"{year}: событий {info['events']}, игроков {info['players']}, тиры {info['tiers']}")
    print(f"предупреждений: {len(WARNINGS)}")


if __name__ == "__main__":
    main()
