"""Collect v2 supplementary HLTV data via agent-browser (dedicated Chrome CDP 9222).

Read-only with respect to data/raw/ (v1 files untouched).
Writes all newly collected raw JSONs to data/raw_v2/.
Resumable: skips valid files that already exist.
Stops immediately if Cloudflare security check is encountered (never retries/bypasses).

Usage:
  python src/collect_v2.py --mode top10
  python src/collect_v2.py --mode evp [--limit N]
  python src/collect_v2.py --mode event_stats [--limit N]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import pathlib
import random
import re
import subprocess
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_V1 = DATA / "raw"
RAW_V2 = DATA / "raw_v2"
RAW_V2.mkdir(parents=True, exist_ok=True)

AB = os.environ.get("AGENT_BROWSER_BIN", "agent-browser")
SESS = "hltv-collect-v2"
SLEEP_SEC = 8.0

CF_MARKERS = (
    "проверки безопасности",
    "just a moment",
    "checking your browser",
    "verify you are human",
    "challenge-platform",
    "cf-turnstile",
)

# Extra known EVP URLs for events whose raw page didn't carry the link directly
EVP_URL_OVERRIDES = {
    8302: "/news/46252/the-evps-and-all-stars-of-pgl-major-singapore-2026",
    8027: "/news/43007/the-evps-and-all-stars-of-cs-asia-championships-and-thunderpick-world-championship",
    8063: "/news/42405/the-evps-and-all-stars-of-iem-cologne-fissure-playground-1",
}


def now_utc() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def ab(*args: str) -> tuple[int, str, str]:
    cmd = [AB, "--cdp", "9222", "--session", SESS, *args]
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45)
    return r.returncode, r.stdout.strip(), r.stderr.strip()


def is_cf(title: str, text: str) -> bool:
    blob = (title + "\n" + text[:1000]).lower()
    return any(m in blob for m in CF_MARKERS)


def load_evp_manifest() -> list[dict]:
    """Return unique EVP article specs mapped to their event_ids."""
    by_url: dict[str, dict] = {}
    for yr in (2024, 2025, 2026):
        tiers = json.loads((DATA / f"event_tiers_{yr}.json").read_text(encoding="utf-8-sig"))["events"]
        for ev in tiers:
            eid = ev["event_id"]
            if eid in EVP_URL_OVERRIDES:
                url = EVP_URL_OVERRIDES[eid]
            else:
                d = json.loads((RAW_V1 / f"event_{eid}.json").read_text(encoding="utf-8-sig"))
                links = [
                    l for l in d.get("links", [])
                    if "/news/" in str(l[1]) and ("evp" in str(l[0]).lower() or "evp" in str(l[1]).lower())
                ]
                url = None
                for l in links:
                    if "the-evp" in l[1].lower():
                        url = l[1]
                        break
                if not url and links:
                    url = links[0][1]
            if not url:
                raise RuntimeError(f"No EVP URL for event {eid} ({ev['slug']})")
            m = re.search(r"/news/(\d+)/", url)
            news_id = int(m.group(1))
            if url not in by_url:
                by_url[url] = {"news_id": news_id, "url": "https://www.hltv.org" + url, "year": yr, "event_ids": []}
            by_url[url]["event_ids"].append(eid)
    return sorted(by_url.values(), key=lambda x: (x["year"], x["news_id"]))


def load_all_event_ids() -> list[tuple[int, int, str]]:
    out = []
    for yr in (2024, 2025, 2026):
        tiers = json.loads((DATA / f"event_tiers_{yr}.json").read_text(encoding="utf-8-sig"))["events"]
        for ev in tiers:
            out.append((yr, ev["event_id"], ev["slug"]))
    return out


JS_EXTRACT_STATS = r"""JSON.stringify((() => {
    const title = document.title;
    const bodyText = document.body ? document.body.innerText.slice(0, 1200) : '';
    const tbl = document.querySelector('table.stats-table');
    if (!tbl) return {url: location.href, title, error: 'no stats-table', text_head: bodyText};
    const cols = Array.from(tbl.querySelectorAll('thead th')).map(th => th.innerText.trim());
    const rows = [];
    for (const tr of tbl.querySelectorAll('tbody tr')) {
        const tds = Array.from(tr.querySelectorAll('td'));
        if (!tds.length) continue;
        const obj = {};
        cols.forEach((c, idx) => { obj[c] = tds[idx] ? tds[idx].innerText.trim() : ''; });
        const pa = tr.querySelector('a[href*="/stats/players/"]');
        if (pa) {
            const m = pa.getAttribute('href').match(/\/stats\/players\/(\d+)\//);
            obj.player_id = m ? parseInt(m[1], 10) : null;
            obj.nick = pa.innerText.trim();
        }
        const tImgs = Array.from(tr.querySelectorAll('td.teamCol img, td.playerCol ~ td img[title]'));
        const teams = [];
        for (const img of tImgs) {
            const t = (img.getAttribute('title') || img.getAttribute('alt') || '').trim();
            if (t && !teams.includes(t)) teams.push(t);
        }
        obj.teams = teams;
        rows.push(obj);
    }
    const filters = Array.from(document.querySelectorAll('.stats-sub-navigation-simple-filter, .filter-item, .stats-top-filter')).map(el => el.innerText.trim()).filter(Boolean);
    return {url: location.href, title, columns: cols, n: rows.length, rows};
})())"""


JS_EXTRACT_ARTICLE = r"""JSON.stringify((() => {
    const title = document.title;
    const art = document.querySelector('.newsitem');
    if (!art) return {url: location.href, title, error: 'no .newsitem', text: document.body ? document.body.innerText.slice(0, 1200) : ''};
    const blocks = [];
    const nodes = art.querySelectorAll('h1, h2, h3, h4, p, li, .news-list-item, .featured-player, .player-card, .evp-player, table');
    for (const el of nodes) {
        const txt = (el.innerText || '').trim();
        if (!txt) continue;
        const plinks = Array.from(el.querySelectorAll('a[href*="/player/"]')).map(a => {
            const href = a.getAttribute('href') || '';
            const m = href.match(/\/player\/(\d+)\//);
            return {player_id: m ? parseInt(m[1], 10) : null, text: a.innerText.trim(), href};
        }).filter(x => x.player_id !== null);
        blocks.push({tag: el.tagName.toLowerCase(), cls: (el.className || '').toString().slice(0, 80), text: txt, players: plinks});
    }
    const allPlayerLinks = Array.from(art.querySelectorAll('a[href*="/player/"]')).map(a => {
        const href = a.getAttribute('href') || '';
        const m = href.match(/\/player\/(\d+)\//);
        return {player_id: m ? parseInt(m[1], 10) : null, text: a.innerText.trim(), href};
    }).filter(x => x.player_id !== null);
    return {url: location.href, title, text: art.innerText, blocks, all_player_links: allPlayerLinks};
})())"""


def fetch_json(url: str, js: str, sleep_sec: float = SLEEP_SEC) -> dict:
    rc, _, err = ab("open", url)
    if rc != 0 and "Timed out" not in err:
        raise RuntimeError(f"open failed for {url}: {err}")
    time.sleep(sleep_sec + random.uniform(0.0, 2.0))
    rc2, out2, err2 = ab("eval", js)
    if rc2 != 0 or not out2:
        raise RuntimeError(f"eval failed for {url}: {err2}")
    data = json.loads(json.loads(out2))
    data["collected_at"] = now_utc()
    if is_cf(data.get("title", ""), data.get("text", data.get("text_head", ""))):
        raise RuntimeError(f"CLOUDFLARE_BLOCK on {url}")
    return data


def run_top10() -> None:
    targets = []
    for yr in (2024, 2025, 2026):
        targets.append((
            RAW_V2 / f"stats_{yr}_big_top10.json",
            f"https://www.hltv.org/stats/players?startDate={yr}-01-01&endDate={yr}-12-31&minMapCount=5&matchType=BigEvents&rankingFilter=Top10",
        ))
        targets.append((
            RAW_V2 / f"stats_{yr}_lan_top10.json",
            f"https://www.hltv.org/stats/players?startDate={yr}-01-01&endDate={yr}-12-31&minMapCount=5&matchType=Lan&rankingFilter=Top10",
        ))
    done = 0
    for path, url in targets:
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8-sig"))
            if d.get("rows"):
                print(f"SKIP {path.name} ({len(d['rows'])} rows)")
                continue
        d = fetch_json(url, JS_EXTRACT_STATS)
        if not d.get("rows"):
            raise RuntimeError(f"Empty rows for {path.name}: {d.get('error')}")
        path.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        done += 1
        print(f"OK   {path.name}: {len(d['rows'])} rows")
    print(f"top10 done (fetched {done})")


def run_evp(limit: int | None) -> None:
    manifest = load_evp_manifest()
    fetched = 0
    for item in manifest:
        path = RAW_V2 / f"evp_article_{item['news_id']}.json"
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8-sig"))
            if d.get("blocks") and not is_cf(d.get("title", ""), d.get("text", "")):
                continue
        d = fetch_json(item["url"], JS_EXTRACT_ARTICLE)
        d["news_id"] = item["news_id"]
        d["year"] = item["year"]
        d["event_ids"] = item["event_ids"]
        if not d.get("blocks"):
            raise RuntimeError(f"No blocks for {item['url']}: {d.get('error')}")
        path.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        fetched += 1
        print(f"OK   evp_article_{item['news_id']}.json ({item['year']} eids={item['event_ids']}) blocks={len(d['blocks'])}")
        if limit and fetched >= limit:
            break
    total_ready = sum(1 for item in manifest if (RAW_V2 / f"evp_article_{item['news_id']}.json").exists())
    print(f"evp done: fetched={fetched}, ready={total_ready}/{len(manifest)}")


def run_event_stats(limit: int | None) -> None:
    events = load_all_event_ids()
    fetched = 0
    for yr, eid, slug in events:
        if eid == 8302:
            continue  # already in data/raw/stats_2026_singapore_all.json
        path = RAW_V2 / f"event_stats_{eid}.json"
        if path.exists():
            d = json.loads(path.read_text(encoding="utf-8-sig"))
            if d.get("rows"):
                continue
        url = f"https://www.hltv.org/stats/players?event={eid}&minMapCount=0"
        d = fetch_json(url, JS_EXTRACT_STATS)
        d["event_id"] = eid
        d["year"] = yr
        d["slug"] = slug
        if not d.get("rows"):
            raise RuntimeError(f"Empty rows for event {eid} ({slug}): {d.get('error')}")
        path.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        fetched += 1
        print(f"OK   event_stats_{eid}.json ({yr} {slug}): {len(d['rows'])} players")
        if limit and fetched >= limit:
            break
    total_ready = sum(1 for _, eid, _ in events if eid == 8302 or (RAW_V2 / f"event_stats_{eid}.json").exists())
    print(f"event_stats done: fetched={fetched}, ready={total_ready}/{len(events)}")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["top10", "evp", "event_stats", "all"], required=True)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    try:
        if args.mode in ("top10", "all"):
            run_top10()
        if args.mode in ("evp", "all"):
            run_evp(args.limit)
        if args.mode in ("event_stats", "all"):
            run_event_stats(args.limit)
    except RuntimeError as exc:
        print(f"STOPPED: {exc}")
        return 1
    finally:
        ab("close")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
