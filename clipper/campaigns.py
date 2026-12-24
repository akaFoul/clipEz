"""Which campaign to clip, which of its footage, and what was clipped already."""
from __future__ import annotations

import datetime as dt
import re
import time
from pathlib import Path

from finder import rules as rules_mod
from finder.__main__ import gaming_related, load_json, save_json

from . import source, twitch
from .tools import log

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CLIPPED = DATA / "clipped.json"
# Per campaign: found to have no gameplay (skipped for NON_GAMING_DAYS), checklist already sent.
CAMP_STATE = DATA / "campaign_state.json"
NON_GAMING_DAYS = 14
MAX_CLIPS_PER_VOD = 6
CLOSING_SOON = 36 * 3600  # a clip needs a day or so to collect its views before a campaign closes
_CHANNEL_RE = re.compile(r"https?://(?:www\.)?(?:twitch\.tv/[\w-]+|kick\.com/[\w-]+|"
                         r"youtube\.com/(?:@[\w.-]+|channel/[\w-]+|c/[\w-]+))/?$", re.I)


# ---------- what a campaign asks for ----------

def rules_cache(c: dict) -> dict:
    cache = load_json(DATA / "rules" / f"{c['id']}.json", {})
    if "footage" not in cache:  # cached before the listed VODs were read with their parts
        cache.update(rules_mod.fetch_rules(c.get("description", "")))
    return cache


def listed_vods(cache: dict) -> tuple[list[str], str]:
    """Footage to clip for a campaign: the VODs and Google Drive videos it lists, else the latest
    streams of the channels it links (campaigns that say "clip content from <creator>'s channels")."""
    drive: list[str] = []
    for d in (cache.get("drive_links") or [])[:3]:
        drive += source.drive_videos(d)
    if cache.get("video_links") or drive:
        how = " + ".join(x for x, ok in (("listed VODs", cache.get("video_links")), ("Drive files", drive)) if ok)
        return (cache.get("video_links") or []) + drive, how
    channels = [u.rstrip(".,") for u in cache.get("source_links") or [] if _CHANNEL_RE.match(u.rstrip(".,"))]
    vods: list[str] = []
    for ch in channels[:3]:
        vods += source.recent_vods(ch, 3)
    return vods, f"latest streams of {', '.join(channels[:3])}" if channels else "none"


def parts(cache: dict) -> dict[str, tuple[float, float | None]]:
    """The part of each listed VOD the campaign points at: {clean url: (start, end or None)}. Campaign
    pages list footage as "Emiru (5:34:02 - 7:39:02)"; only that part may be clipped."""
    return {source.clean_url(f["url"]): (f["start"], f["end"]) for f in cache.get("footage") or []
            if f.get("start") is not None}


def info(cid: str, vods: bool = True) -> dict:
    """Everything the clipper needs to know about a campaign. vods=False skips looking up its footage."""
    latest = load_json(DATA / "latest.json", {})
    camp = next((c for c in latest.get("us", []) if c["id"] == cid), None)
    if not camp and not (DATA / "rules" / f"{cid}.json").exists():
        raise SystemExit(f"Campaign {cid} not found in data/latest.json; run the finder first.")
    camp = camp or {"id": cid, "title": cid, "url": f"https://contentrewards.com/c/campaigns/{cid}"}
    cache = rules_cache(camp)
    links, how = listed_vods(cache) if vods else (cache.get("video_links") or [], "")
    return {"id": cid, "title": camp.get("title", cid), "url": camp.get("url"),
            "rules_text": cache.get("text", ""), "hashtags": cache.get("hashtags", []),
            "submit_within": cache.get("submit_within"), "video_links": links, "vod_source": how,
            "launched": (camp.get("launched_ms") or 0) / 1000 or None, "value": camp.get("score"),
            "paid": (camp.get("paid") or {}).get("clips"),
            "ranges": parts(cache), "source_links": cache.get("source_links") or [],
            **{k: cache.get(k) for k in ("footage", "approved_channels", "must_name", "footage_date", "no_ai_edits",
                                         "closes_at")}}


def why_not(c: dict, cfg: dict) -> str:
    """Why a campaign from the finder's report should be left alone ("" = go ahead)."""
    r = c.get("rules") or {}
    if not gaming_related(c, load_json(ROOT / "config.json", {})["tracks"]["us"]):
        return "not gaming"  # e.g. podcasts: they'd hurt the gaming channel
    if c.get("type") == "pool":
        return "prize pool: only the few biggest clippers get paid"
    if c.get("requires_application"):
        return "you have to apply and be accepted first"
    if r.get("no_ai_edits") and not cfg.get("clip_campaigns_that_ban_ai_edits"):
        return "its rules forbid AI edits or AI captions"
    if r.get("needs_logo"):
        return "it wants its logo in the clip"
    if (c.get("paid") or {}).get("on_hold"):
        return "it takes no clips at the moment"
    if r.get("closes_at") and r["closes_at"] - time.time() < CLOSING_SOON:
        return "it closes within a day and a half"
    seen = load_json(CAMP_STATE, {}).get("non_gaming", {}).get(c["id"])
    if seen and time.time() - seen.get("at", 0) < NON_GAMING_DAYS * 86400:
        return "its footage had no gameplay"  # e.g. a "Streamer" who never games
    return ""


def ranked(cfg: dict) -> list[dict]:
    """The campaigns worth clipping now, in the finder's order. Logs why the others are left out."""
    out, skipped = [], {}
    for c in load_json(DATA / "latest.json", {}).get("us", []):
        why = why_not(c, cfg)
        if why:
            skipped.setdefault(why, []).append(c["title"][:40].strip())
        else:
            out.append(c)
    for why, titles in skipped.items():
        log(f"left out ({why}): {'; '.join(titles)}")
    return out


def mark_non_gaming(cid: str, title: str, why: str) -> None:
    state = load_json(CAMP_STATE, {})
    state.setdefault("non_gaming", {})[cid] = {"title": title[:80], "at": time.time(),
                                               "date": dt.date.today().isoformat(), "why": why[:200]}
    save_json(CAMP_STATE, state)


# ---------- Twitch streams of a campaign ----------

_COMMON = set("clip clips clipping campaign stream streams streamer streamers video videos content fortnite gaming "
              "official creator creators with from your this that week weekly pay paid earn views rewards edit".split())


def _about(title: str, vod_title: str) -> bool:
    """Does a stream's title share a telling word with the campaign's ("Girlies Cup" / "GIRLIES CUP!!")?"""
    words = {w for w in re.findall(r"[a-z]{5,}", title.lower()) if w not in _COMMON}
    return any(w in vod_title.lower() for w in words)


def streams(camp: dict) -> list[dict]:
    """The campaign's Twitch streams with the part that may be clipped: [{"url", "start", "end", "v"}].
    The VODs it lists; when it lists none, recent English streams of its approved or linked channels (on
    its date and about its subject, when it names those)."""
    listed: dict[str, tuple] = {}
    for f in camp.get("footage") or []:
        if twitch.video_id(f["url"]):
            listed[twitch.video_id(f["url"])] = (f["start"], f["end"])
    for u in camp.get("video_links") or []:
        if twitch.video_id(u):
            listed.setdefault(twitch.video_id(u), (rules_mod.link_time(u), None))
    out = []
    for vid, (start, end) in listed.items():
        v = twitch.video(vid)
        if v:
            out.append({"url": f"https://www.twitch.tv/videos/{vid}", "start": start or 0.0, "end": end, "v": v})
        else:
            log(f"  VOD {vid} is gone")
    if out or camp.get("video_links"):
        return out
    names = camp.get("approved_channels") or [
        m.group(1).lower() for u in camp.get("source_links") or []
        if (m := re.match(r"https?://(?:www\.)?twitch\.tv/(\w+)/?$", u))]
    day = camp.get("footage_date")
    # Without a date: the last ten days, or since shortly before a young campaign started (a tournament it is about).
    since = time.time() - 10 * 86400
    if time.time() - (camp.get("launched") or 0) < 21 * 86400:
        since = min(since, camp["launched"] - 4 * 86400)
    for u in twitch.users_by_login(names[:60]) if names else []:
        for v in twitch.past_streams(u["id"], 20):
            on = dt.datetime.fromtimestamp(v["created"], dt.timezone.utc).date()
            near = abs((on - dt.date.fromisoformat(day)).days) <= 1 if day else v["created"] >= since
            if near and v["duration"] >= 1200 and v["language"] in ("", "en"):
                out.append({"url": f"https://www.twitch.tv/videos/{v['id']}", "start": 0.0, "end": None, "v": v})
    about = [s for s in out if _about(camp["title"], s["v"]["title"])]
    return sorted(about or out, key=lambda s: -s["v"]["created"])


# ---------- what was clipped already ----------

def usable(url: str, done: dict) -> bool:
    e = done.get(source.clean_url(url))
    return not e or (not e.get("exhausted") and len(e.get("clips", [])) < MAX_CLIPS_PER_VOD)


def mark_used_up(url: str, reason: str) -> None:
    state = load_json(CLIPPED, {})
    e = state.setdefault(source.clean_url(url), {"title": "", "clips": []})
    e["exhausted"], e["note"] = True, reason[:200]
    save_json(CLIPPED, state)


def next_campaign(cfg: dict, skip: set[str] | None = None) -> str:
    """Highest-ranked campaign in today's report that still has a VOD worth clipping (whole-VOD path)."""
    done = load_json(CLIPPED, {})
    for c in load_json(DATA / "latest.json", {}).get("us", []):
        if (skip and c["id"] in skip) or why_not(c, cfg):
            continue
        vods, how = listed_vods(rules_cache(c))
        if any(usable(u, done) for u in vods):
            log(f"auto: {c['title'][:60]} ({how})")
            return c["id"]
    raise SystemExit("No campaign in today's report has a VOD or channel left to clip.")


def newest_first(links: list[str], probe: int = 10) -> list[str]:
    """Sort VODs newest first by their upload date (the first `probe` links are looked up).
    Links without a date (Drive files, blocked lookups) keep their order, after the dated ones."""
    dated = [(source.published(u) if k < probe else None, k, u) for k, u in enumerate(links)]
    return [u for t, k, u in sorted(dated, key=lambda x: (x[0] is None, -(x[0] or 0), x[1]))]


def next_vod(links: list[str]) -> str | None:
    """The newest never-clipped VOD first, then the one with the fewest clips that isn't used up."""
    done = load_json(CLIPPED, {})
    fresh = [u for u in links if source.clean_url(u) not in done]
    if fresh:
        return newest_first(fresh)[0]
    left = [u for u in links if usable(u, done)]
    return min(left, key=lambda u: len(done[source.clean_url(u)].get("clips", []))) if left else None
