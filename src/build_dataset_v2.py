"""Build v2 datasets from data/raw/ (read-only) and data/raw_v2/.

Never modifies any v1 files (data/players_*.json, data/event_tiers_*.json, etc.).
Outputs:
  data/event_tiers_v2_{year}.json
  data/awards_v2_{year}.json
  data/players_v2_{year}.json

Run: python src/build_dataset_v2.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_V1 = DATA / "raw"
RAW_V2 = DATA / "raw_v2"
YEARS = (2024, 2025, 2026)

# Official HLTV event tiers from "Top 20 players of 2024/2025/2026: Introduction / Final list"
# Ordered within each tier by HLTV weight (highest first).
OFFICIAL_TIERS: dict[int, dict[str, list[int]]] = {
    2024: {
        "major": [7148, 7524],  # PGL Major Copenhagen, PW Shanghai Major
        "super_elite": [7435, 7436],  # IEM Katowice, IEM Cologne
        "elite": [7485, 7556, 7557],  # BLAST Spring Final, Fall Final, World Final
        "big": [7437, 7440, 7438, 7732, 7441, 7439],  # Chengdu, EPL S19, Dallas, EWC, EPL S20, Rio
        "medium": [7755, 7475, 7993],  # BB Dacha Belgrade, YaLLa Compass, BB Dacha S2
    },
    2025: {
        "major": [7902, 8042],  # BLAST.tv Austin Major, StarLadder Budapest Major
        "super_elite": [8034, 8038],  # IEM Katowice, IEM Cologne
        "elite": [8041, 7904],  # IEM Chengdu, BLAST Open Lisbon
        "big": [
            8039, 8040, 8292, 8036, 8037,  # EWC, EPL S22, EPL S21, Melbourne, Dallas
            7908, 7905, 7912, 7909, 7910,  # Rivals S2, Rivals S1, Open London, Bounty S1, Bounty S2
            8064, 8045, 8043, 8044,  # FISSURE PG2, PGL Astana, PGL Cluj-Napoca, PGL Bucharest
        ],
        "medium": [8067, 8063, 8046, 8027],  # Thunderpick WC, FISSURE PG1, PGL Masters Bucharest, CAC
    },
    2026: {
        "major": [8301, 8302],  # IEM Cologne Major, PGL Major Singapore
        "super_elite": [8240],  # IEM Krakow
        "elite": [8261, 8249, 8244, 8248, 8047, 8251],  # EWC, Porto, EPL S24, Rotterdam, Cluj-Napoca, Rivals S2
        "big": [
            8050, 8242, 8245, 8250, 8246,  # PGL Masters Bucharest, Rio, Beijing, Rivals S1, Bounty S1
            8049, 8243, 8057, 8932, 8413,  # PGL Astana, Atlanta, StarSeries Fall, Thunderpick WC, EPL S23
        ],
        "medium": [8266, 8263, 8247, 8048, 8914],  # FISSURE PG3, CAC, Bounty S2, PGL Bucharest, XSE PL
    },
}

TIER_NAMES = ("major", "super_elite", "elite", "big", "medium")
SLICE_ORDER = [
    "lan_top20",
    "big_top20",
    "lan_top10",
    "big_top10",
    "mvp_events_all",
    "mvp_events_playoffs",
    "majors",
    "lan_top5",
]

PLACEMENT_RE = re.compile(r"^(\d+)(?:-(\d+))?(?:st|nd|rd|th)$", re.IGNORECASE)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


def num(s):
    if s in ("", "-", None):
        return None
    return float(str(s).replace("%", "").replace("+", "").replace(",", ""))


def tier_lookup(year: int) -> dict[int, tuple[str, int]]:
    """Return {event_id: (official_tier, within_tier_rank)}."""
    out: dict[int, tuple[str, int]] = {}
    for tier in TIER_NAMES:
        for idx, eid in enumerate(OFFICIAL_TIERS[year][tier], start=1):
            assert eid not in out, f"Duplicate event_id {eid} in OFFICIAL_TIERS[{year}]"
            out[eid] = (tier, idx)
    return out


# ----------------------------------------------------------------- Prize distribution

def parse_placements(event_id: int) -> dict:
    """Parse team placements from data/raw/event_{eid}.json -> {team_lower: {team, min_place, max_place}}."""
    d = load_json(RAW_V1 / f"event_{event_id}.json")
    txt = d["text"]
    i = txt.find("Prize distribution")
    if i < 0:
        raise RuntimeError(f"event {event_id}: no Prize distribution section")
    ends = [
        txt.find(m, i + 18)
        for m in ("\nMVP\n", "\nBrackets\n", "\nGroup play\n", "\nHighlights\n",
                  "\nNews\n", "\nTeams attended\n", "\nStickers:")
    ]
    ends = [e for e in ends if e > 0]
    block = txt[i + len("Prize distribution"): min(ends)] if ends else txt[i:i + 2000]
    lines = [ln.strip() for ln in block.split("\n") if ln.strip()]

    placements: list[dict] = []
    for k, ln in enumerate(lines):
        m = PLACEMENT_RE.match(ln)
        if m and k > 0:
            team_name = lines[k - 1]
            if team_name.startswith("$") or PLACEMENT_RE.match(team_name):
                continue
            lo = int(m.group(1))
            hi = int(m.group(2)) if m.group(2) else lo
            placements.append({"team": team_name, "min_place": lo, "max_place": hi})

    # Determine playoff cutoff based on event size and placements present
    n_teams = len(placements)
    # Count how many teams have hi <= 8, hi <= 6, hi <= 4
    # Standard CS2 LAN playoff cutoffs:
    #  - 6-team or 8-team finals (BLAST Final/Rivals/Bounty/EPL S23/Thunderpick/BB Dacha):
    #    if 8 teams -> top 4 or top 6 (check if 5-6th exists, else top 4)
    #  - 12/15/16/32-team events -> top 8 (if 5-8th or 5-6th exists; note some 16-team like IEM have 6-team playoffs -> hi<=6)
    max_places = sorted({p["max_place"] for p in placements})
    if n_teams <= 8:
        if 6 in max_places and 4 in max_places and n_teams == 8:
            # 6-team playoffs in an 8-team event (e.g. BLAST Spring/Fall/World Final)
            playoff_cut = 6
        elif n_teams == 6 and 6 in max_places:
            # 6-team LAN finals (already playoffs, e.g. BLAST Open London)
            playoff_cut = 6
        else:
            playoff_cut = 4
    else:
        if 8 in max_places:
            playoff_cut = 8
        elif 6 in max_places:
            playoff_cut = 6
        else:
            playoff_cut = 4

    by_team = {}
    for p in placements:
        p["is_winner"] = p["min_place"] == 1
        p["is_finalist"] = p["min_place"] <= 2
        p["is_playoff"] = p["max_place"] <= playoff_cut
        by_team[p["team"].lower()] = p
    return {"event_id": event_id, "n_teams": n_teams, "playoff_cut": playoff_cut,
            "placements": placements, "by_team": by_team}


# ----------------------------------------------------------------- EVP ranks & VPs

def _is_hm_heading(b: dict) -> bool:
    t = b["text"].strip().lower()
    return b["tag"] in ("h2", "h3", "h4") and (
        "honorable" in t or "honourable" in t or "valuable player" in t
    )


def _is_post_evp_heading(b: dict) -> bool:
    t = b["text"].strip().lower()
    return b["tag"] in ("h2", "h3", "h4") and any(
        k in t for k in (
            "honorable", "honourable", "best five", "all-star",
            "multiple award", "multi-award", "players with multiple",
            "the evps", "mvp",
        )
    )


def _extract_from_blocks(blocks: list[dict], known_evps: dict[int, str], mvp_ids: set[int]) -> tuple[list[int], list[int], str]:
    """Extract (ordered_evp_ids, vp_ids, method) from article blocks for one event."""
    # 1. Check for explicit summary list ("The best players of ...")
    summary_start = None
    for idx, b in enumerate(blocks):
        if "the best players of" in b["text"].lower():
            summary_start = idx
            break

    order: list[int] = []
    method = "unknown"

    if summary_start is not None:
        # Read consecutive single-player blocks after summary heading until next h2/h3 or non-player paragraph
        cand = []
        for b in blocks[summary_start + 1:]:
            if _is_post_evp_heading(b):
                break
            if len(b["players"]) == 1 and len(b["text"]) < 70:
                pid = b["players"][0]["player_id"]
                if pid in known_evps and pid not in cand:
                    cand.append(pid)
            elif cand and len(b["text"]) > 80:
                break
        if set(cand) == set(known_evps):
            order = cand
            method = "summary_list"

    # 2. Check for standalone single-player heading/label lines before HM/All-Star
    stop_idx = len(blocks)
    hm_idx = None
    for idx, b in enumerate(blocks):
        if _is_hm_heading(b) and hm_idx is None:
            hm_idx = idx
            stop_idx = min(stop_idx, idx)
        elif _is_post_evp_heading(b) and idx > 1:
            stop_idx = min(stop_idx, idx)

    if not order:
        # Try short player headers (e.g. 'Kaike "KSCERATO" Cerato')
        cand = []
        for b in blocks[:stop_idx]:
            if len(b["players"]) == 1 and len(b["text"]) < 60:
                pid = b["players"][0]["player_id"]
                if pid in known_evps and pid not in cand:
                    cand.append(pid)
        if set(cand) == set(known_evps):
            order = cand
            method = "short_headers"

    if not order:
        # Try first full-name mention ('First "Nick" Last') as the subject of a paragraph (skipping intro)
        # In 2024 articles, each EVP blurb introduces the player with quotes around nick (e.g. Ilya "m0NESY" Osipov)
        cand = []
        for b in blocks[:stop_idx]:
            if b["tag"] not in ("p", "li", "h2", "h3", "h4"):
                continue
            for pl in b["players"]:
                pid = pl["player_id"]
                if pid in known_evps and pid not in cand and '"' in pl["text"]:
                    cand.append(pid)
        # Add any remaining known EVPs by first appearance
        if set(cand) != set(known_evps):
            for b in blocks[:stop_idx]:
                for pl in b["players"]:
                    pid = pl["player_id"]
                    if pid in known_evps and pid not in cand:
                        cand.append(pid)
        if set(cand) == set(known_evps):
            order = cand
            method = "fullname_order"

    # 3. Extract VPs (Honorable Mentions)
    vp_ids: list[int] = []
    if hm_idx is not None:
        exclude = set(known_evps) | set(mvp_ids)
        for b in blocks[hm_idx + 1:]:
            t_low = b["text"].strip().lower()
            if b["tag"] in ("h2", "h3", "h4"):
                break
            if any(k in t_low for k in (
                "traditional role-based best five", "best five of the event",
                "all-star lineup", "dream team", "make it to the all-star",
                "players with multiple", "multiple award",
            )):
                break
            for pl in b["players"]:
                pid = pl["player_id"]
                if pid not in exclude and pid not in vp_ids:
                    vp_ids.append(pid)

    return order, vp_ids, method


def parse_evp_articles(awards_by_eid: dict[int, list[dict]]) -> tuple[dict[int, list[int]], dict[int, list[int]], dict[int, dict]]:
    """Parse all collected data/raw_v2/evp_article_*.json files.

    Returns:
      evp_order_by_eid: {eid: [player_id_rank1, player_id_rank2, ...]}
      vp_by_eid: {eid: [player_id, ...]}
      meta_by_eid: {eid: {news_id, method, has_hm, n_evp, n_vp}}
    """
    evp_order_by_eid: dict[int, list[int]] = {}
    vp_by_eid: dict[int, list[int]] = {}
    meta_by_eid: dict[int, dict] = {}

    for path in sorted(RAW_V2.glob("evp_article_*.json")):
        d = load_json(path)
        eids = d["event_ids"]
        blocks = d["blocks"]

        if len(eids) == 1:
            eid = eids[0]
            known_evps = {a["player_id"]: a["nick"] for a in awards_by_eid.get(eid, []) if a["kind"] == "evp"}
            mvp_ids = {a["player_id"] for a in awards_by_eid.get(eid, []) if a["kind"] == "mvp"}
            order, vps, method = _extract_from_blocks(blocks, known_evps, mvp_ids)
            evp_order_by_eid[eid] = order
            vp_by_eid[eid] = vps
            meta_by_eid[eid] = {
                "news_id": d["news_id"],
                "method": method,
                "has_hm": any(_is_hm_heading(b) for b in blocks),
                "n_evp_expected": len(known_evps),
                "n_evp_parsed": len(order),
                "n_vp": len(vps),
            }
        else:
            # Multi-event articles:
            #  42405: 8038 (IEM Cologne 2025) then 8063 (FISSURE Playground 1) at h2 'The EVPs and All-Stars of FISSURE Playground 1'
            #  43007: 8067 (Thunderpick WC 2025) at h1 then 8027 (CS Asia Championships 2025) at h1
            split_idx = None
            for idx, b in enumerate(blocks):
                t = b["text"].strip().lower()
                if idx > 15 and b["tag"] in ("h1", "h2", "h3") and (
                    ("fissure playground 1" in t and "evp" in t)
                    or t.startswith("cs asia championships")
                ):
                    split_idx = idx
                    break
            if split_idx is not None:
                chunks = [blocks[:split_idx], blocks[split_idx:]]
                for eid in eids:
                    known_evps = {a["player_id"]: a["nick"] for a in awards_by_eid.get(eid, []) if a["kind"] == "evp"}
                    mvp_ids = {a["player_id"] for a in awards_by_eid.get(eid, []) if a["kind"] == "mvp"}
                    best_chunk = max(
                        chunks,
                        key=lambda ch: sum(
                            1 for b in ch for pl in b["players"] if pl["player_id"] in known_evps
                        ),
                    )
                    order, vps, method = _extract_from_blocks(best_chunk, known_evps, mvp_ids)
                    evp_order_by_eid[eid] = order
                    vp_by_eid[eid] = vps
                    meta_by_eid[eid] = {
                        "news_id": d["news_id"],
                        "method": f"multi:{method}",
                        "has_hm": any(_is_hm_heading(b) for b in best_chunk),
                        "n_evp_expected": len(known_evps),
                        "n_evp_parsed": len(order),
                        "n_vp": len(vps),
                    }
            else:
                # Fallback: run on whole article per eid
                for eid in eids:
                    known_evps = {a["player_id"]: a["nick"] for a in awards_by_eid.get(eid, []) if a["kind"] == "evp"}
                    mvp_ids = {a["player_id"] for a in awards_by_eid.get(eid, []) if a["kind"] == "mvp"}
                    order, vps, method = _extract_from_blocks(blocks, known_evps, mvp_ids)
                    evp_order_by_eid[eid] = order
                    vp_by_eid[eid] = vps
                    meta_by_eid[eid] = {
                        "news_id": d["news_id"],
                        "method": f"multi_whole:{method}",
                        "has_hm": any(_is_hm_heading(b) for b in blocks),
                        "n_evp_expected": len(known_evps),
                        "n_evp_parsed": len(order),
                        "n_vp": len(vps),
                    }

    # Singapore 2026 official EVP list from data/singapore_evp.json (already in official order 1..9)
    sg = load_json(DATA / "singapore_evp.json")
    if sg.get("singapore_evp_official") and 8302 not in evp_order_by_eid:
        evp_order_by_eid[8302] = [e["player_id"] for e in sg["evp"]]

    return evp_order_by_eid, vp_by_eid, meta_by_eid


# ----------------------------------------------------------------- Stats loaders

def load_stats_file(path: Path) -> dict:
    d = load_json(path)
    cols = d["columns"]
    rating_col = cols[-1]
    out = {}
    for r in d["rows"]:
        pid = r.get("player_id")
        if pid is None:
            continue
        out[pid] = {
            "nick": r["nick"],
            "teams": r["teams"],
            "maps": int(r["Maps"]),
            "rounds": int(r["Rounds"]),
            "net_kills_24": num(r.get("Net Kills /24")),
            "eco_swing": num(r.get("Eco Swing")),
            "round_swing": num(r.get("Rnd Swing")),
            "rating": num(r[rating_col]),
        }
    return out


def load_event_stats(event_id: int) -> dict | None:
    if event_id == 8302:
        p = RAW_V1 / "stats_2026_singapore_all.json"
        return load_stats_file(p) if p.exists() else None
    p = RAW_V2 / f"event_stats_{event_id}.json"
    return load_stats_file(p) if p.exists() else None


# ----------------------------------------------------------------- Build all

def build_year_v2(year: int) -> dict:
    tmap = tier_lookup(year)
    old_tiers = load_json(DATA / f"event_tiers_{year}.json")["events"]
    assert set(tmap) == {e["event_id"] for e in old_tiers}, f"{year}: event set mismatch"

    events_v2 = []
    placements_by_eid = {}
    event_stats_by_eid = {}
    for ev in sorted(old_tiers, key=lambda e: e["event_id"]):
        eid = ev["event_id"]
        tier, rank_in_tier = tmap[eid]
        pl = parse_placements(eid)
        placements_by_eid[eid] = pl
        es = load_event_stats(eid)
        if es is not None:
            event_stats_by_eid[eid] = es
        events_v2.append({
            **ev,
            "tier_v1": ev["tier"],
            "tier": tier,
            "within_tier_rank": rank_in_tier,
            "playoff_cut": pl["playoff_cut"],
            "winner": next((p["team"] for p in pl["placements"] if p["is_winner"]), None),
            "runner_up": next((p["team"] for p in pl["placements"] if p["min_place"] == 2), None),
            "has_event_stats": es is not None,
        })
    save_json(DATA / f"event_tiers_v2_{year}.json", {
        "year": year,
        "source": f"HLTV Top 20 players of {year}: Introduction / Final list",
        "events": events_v2,
    })

    # Load awards (v1 raw + Singapore 2026 official EVPs)
    raw_awards = list(load_json(RAW_V1 / f"awards_{year}.json"))
    if year == 2026:
        sg = load_json(DATA / "singapore_evp.json")
        existing_8302_evps = {a["player_id"] for a in raw_awards if a["event_id"] == 8302 and a["kind"] == "evp"}
        if sg.get("singapore_evp_official"):
            for e in sg["evp"]:
                if e["player_id"] not in existing_8302_evps:
                    raw_awards.append({
                        "kind": "evp",
                        "nick": e["nick"],
                        "player_id": e["player_id"],
                        "year": 2026,
                        "event": "PGL Major Singapore 2026",
                        "event_id": 8302,
                        "slug": "pgl-major-singapore-2026",
                        "team": "",
                        "rating": None,
                    })

    awards_by_eid: dict[int, list[dict]] = {}
    for a in raw_awards:
        awards_by_eid.setdefault(a["event_id"], []).append(a)

    evp_order_by_eid, vp_by_eid, evp_meta = parse_evp_articles(awards_by_eid)

    # Enrich awards with official tier + evp_rank + vp awards
    awards_v2: list[dict] = []
    for a in raw_awards:
        eid = a["event_id"]
        tier, w_rank = tmap[eid]
        rec = {
            "kind": a["kind"],
            "nick": a["nick"],
            "player_id": a["player_id"],
            "event": a["slug"],
            "event_id": eid,
            "tier": tier,
            "within_tier_rank": w_rank,
            "rating": num(a.get("rating")),
        }
        if a["kind"] == "evp":
            order = evp_order_by_eid.get(eid, [])
            if a["player_id"] in order:
                rec["evp_rank"] = order.index(a["player_id"]) + 1
                rec["evp_total"] = len(order)
            else:
                rec["evp_rank"] = None
                rec["evp_total"] = len(order) if order else None
        awards_v2.append(rec)

    # Add VP (Honorable Mention) awards
    for eid in sorted(tmap):
        tier, w_rank = tmap[eid]
        slug = next(e["slug"] for e in events_v2 if e["event_id"] == eid)
        for pid in vp_by_eid.get(eid, []):
            awards_v2.append({
                "kind": "vp",
                "nick": "",
                "player_id": pid,
                "event": slug,
                "event_id": eid,
                "tier": tier,
                "within_tier_rank": w_rank,
                "rating": None,
            })

    # Load all stats slices (v1 + v2 top10)
    slices: dict[str, dict] = {}
    for name in SLICE_ORDER:
        p1 = RAW_V1 / f"stats_{year}_{name}.json"
        p2 = RAW_V2 / f"stats_{year}_{name}.json"
        if p1.exists():
            slices[name] = load_stats_file(p1)
        elif p2.exists():
            slices[name] = load_stats_file(p2)

    # Fill missing nicks on VP awards
    nick_by_pid: dict[int, str] = {}
    for s in slices.values():
        for pid, r in s.items():
            nick_by_pid.setdefault(pid, r["nick"])
    for es in event_stats_by_eid.values():
        for pid, r in es.items():
            nick_by_pid.setdefault(pid, r["nick"])
    for a in raw_awards:
        nick_by_pid.setdefault(a["player_id"], a["nick"])
    for a in awards_v2:
        if not a["nick"]:
            a["nick"] = nick_by_pid.get(a["player_id"], f"pid_{a['player_id']}")

    save_json(DATA / f"awards_v2_{year}.json", {
        "year": year,
        "evp_coverage": {
            "events_total": len(tmap),
            "events_with_evp_order": sum(1 for eid in tmap if evp_order_by_eid.get(eid)),
            "events_with_vp_section": sum(1 for eid in tmap if evp_meta.get(eid, {}).get("has_hm")),
            "details": {str(eid): evp_meta.get(eid, {"missing": True}) for eid in sorted(tmap)},
        },
        "awards": awards_v2,
    })

    by_award: dict[int, list[dict]] = {}
    for a in awards_v2:
        by_award.setdefault(a["player_id"], []).append(
            {k: a[k] for k in ("kind", "event", "event_id", "tier", "within_tier_rank", "rating", "evp_rank", "evp_total") if k in a}
        )

    # Compute per-player team achievements & per-event consistency (bad_events)
    all_pids = set().union(*[set(s) for s in slices.values()]) | set(by_award)
    for es in event_stats_by_eid.values():
        all_pids |= set(es)

    players = []
    for pid in all_pids:
        first = next((slices[k][pid] for k in SLICE_ORDER if k in slices and pid in slices[k]), None)
        nick = first["nick"] if first else nick_by_pid.get(pid, f"pid_{pid}")
        teams = first["teams"] if first else []
        stats = {k: ({x: y for x, y in slices[k][pid].items() if x not in ("nick", "teams")}
                     if pid in slices[k] else None)
                 for k in slices}

        # Achievements & per-event ratings
        ach = {
            "major_titles": 0,
            "super_elite_titles": 0,  # non-major super-elite
            "elite_titles": 0,
            "big_titles": 0,
            "medium_titles": 0,
            "grand_finals_reached": 0,  # major + super_elite + elite + big
            "grand_finals_all": 0,
            "playoff_appearances": 0,   # major + super_elite + elite + big
            "playoff_appearances_all": 0,
            "events_attended_known": 0,
            "notable_events_attended": 0,  # major + se + elite + big
            "bad_events_lt100": 0,         # rating < 1.00 across notable events
            "bad_events_lt095": 0,         # rating < 0.95 across notable events
            "bad_events_all_lt100": 0,
            "event_ratings": [],
            "team_source": "event_stats" if len(event_stats_by_eid) == len(tmap) else "hybrid",
        }

        player_teams_lower = {t.lower() for t in teams if t}
        for eid, (tier, _) in tmap.items():
            pl = placements_by_eid[eid]
            es = event_stats_by_eid.get(eid)
            is_notable = tier in ("major", "super_elite", "elite", "big")

            ev_team = None
            ev_rating = None
            ev_maps = 0
            if es is not None:
                if pid in es:
                    rec = es[pid]
                    ev_rating = rec["rating"]
                    ev_maps = rec["maps"]
                    for t in rec["teams"]:
                        if t.lower() in pl["by_team"]:
                            ev_team = t.lower()
                            break
                    if ev_team is None and rec["teams"]:
                        ev_team = rec["teams"][0].lower()
            else:
                # Fallback only when event_stats not collected: if player has exactly 1 team all year
                if len(player_teams_lower) == 1:
                    t0 = next(iter(player_teams_lower))
                    if t0 in pl["by_team"]:
                        ev_team = t0

            if ev_team is not None and ev_team in pl["by_team"]:
                pinfo = pl["by_team"][ev_team]
                ach["events_attended_known"] += 1
                if is_notable:
                    ach["notable_events_attended"] += 1
                if pinfo["is_winner"]:
                    ach[f"{tier}_titles"] += 1
                if pinfo["is_finalist"]:
                    ach["grand_finals_all"] += 1
                    if is_notable:
                        ach["grand_finals_reached"] += 1
                if pinfo["is_playoff"]:
                    ach["playoff_appearances_all"] += 1
                    if is_notable:
                        ach["playoff_appearances"] += 1

            if ev_rating is not None and ev_maps >= 2:
                ach["event_ratings"].append({
                    "event_id": eid, "tier": tier, "maps": ev_maps, "rating": ev_rating
                })
                if ev_rating < 1.00:
                    ach["bad_events_all_lt100"] += 1
                    if is_notable:
                        ach["bad_events_lt100"] += 1
                if ev_rating < 0.95 and is_notable:
                    ach["bad_events_lt095"] += 1

        n_not = sum(1 for er in ach["event_ratings"] if er["tier"] in ("major", "super_elite", "elite", "big"))
        ach["notable_events_rated"] = n_not
        ach["bad_events_rate"] = (ach["bad_events_lt100"] / n_not) if n_not > 0 else 0.0
        if ach["event_ratings"]:
            ach["min_event_rating"] = min(er["rating"] for er in ach["event_ratings"])
            ach["median_event_rating"] = sorted(er["rating"] for er in ach["event_ratings"])[len(ach["event_ratings"]) // 2]
        else:
            ach["min_event_rating"] = None
            ach["median_event_rating"] = None

        players.append({
            "player_id": pid,
            "nick": nick,
            "team": teams if teams else [None],
            "stats": stats,
            "awards": by_award.get(pid, []),
            "achievements": ach,
        })

    players.sort(key=lambda p: -((p["stats"].get("big_top20") or {}).get("rating") or 0))
    save_json(DATA / f"players_v2_{year}.json", {
        "year": year,
        "n_players": len(players),
        "event_stats_coverage": f"{len(event_stats_by_eid)}/{len(tmap)}",
        "evp_order_coverage": f"{sum(1 for eid in tmap if evp_order_by_eid.get(eid))}/{len(tmap)}",
        "vp_coverage": f"{sum(1 for eid in tmap if evp_meta.get(eid, {}).get('has_hm'))}/{len(tmap)}",
        "players": players,
    })
    return {
        "year": year,
        "events": len(events_v2),
        "players": len(players),
        "evp_order": f"{sum(1 for eid in tmap if evp_order_by_eid.get(eid))}/{len(tmap)}",
        "vp_sections": f"{sum(1 for eid in tmap if evp_meta.get(eid, {}).get('has_hm'))}/{len(tmap)}",
        "event_stats": f"{len(event_stats_by_eid)}/{len(tmap)}",
        "tiers": {t: len(OFFICIAL_TIERS[year][t]) for t in TIER_NAMES},
    }


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    for yr in YEARS:
        info = build_year_v2(yr)
        print(f"{yr}: events={info['events']} players={info['players']} tiers={info['tiers']} "
              f"evp_order={info['evp_order']} vp={info['vp_sections']} event_stats={info['event_stats']}")


if __name__ == "__main__":
    main()
