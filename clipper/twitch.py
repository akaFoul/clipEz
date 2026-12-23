"""Twitch's official API (Helix) with an app access token.

Needs TWITCH_CLIENT_ID and TWITCH_CLIENT_SECRET (docs/twitch-app.md). The token can only read
public data: videos, viewer clips, channel info, follower totals, who is live.

    python -m clipper.twitch check <twitch VOD url> [...]   print what the API knows (for testing)
"""
from __future__ import annotations

import datetime as dt
import math
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

API = "https://api.twitch.tv/helix"
_tok: dict = {}


class TwitchError(RuntimeError):
    pass


def configured() -> bool:
    return bool(os.environ.get("TWITCH_CLIENT_ID") and os.environ.get("TWITCH_CLIENT_SECRET"))


def _token(force: bool = False) -> str:
    if _tok.get("v") and not force and _tok["exp"] > time.time() + 60:
        return _tok["v"]
    r = requests.post("https://id.twitch.tv/oauth2/token", timeout=30, data={
        "client_id": os.environ["TWITCH_CLIENT_ID"].strip(),
        "client_secret": os.environ["TWITCH_CLIENT_SECRET"].strip(),
        "grant_type": "client_credentials"})
    if not r.ok:
        raise TwitchError(f"Twitch token request failed: HTTP {r.status_code} (check TWITCH_CLIENT_ID/SECRET)")
    j = r.json()
    _tok.update(v=j["access_token"], exp=time.time() + j.get("expires_in", 3600))
    return _tok["v"]


def get(path: str, **params) -> dict:
    for attempt in range(3):
        r = requests.get(f"{API}/{path}", params=params, timeout=30, headers={
            "Client-Id": os.environ["TWITCH_CLIENT_ID"].strip(),
            "Authorization": f"Bearer {_token(force=attempt > 0)}"})
        if r.status_code == 401:
            continue
        if r.status_code == 429:  # rate limited: wait for the window to reset
            time.sleep(max(1, int(r.headers.get("Ratelimit-Reset", time.time() + 5)) - time.time()))
            continue
        if not r.ok:
            raise TwitchError(f"{path}: HTTP {r.status_code}: {r.text[:200]}")
        return r.json()
    raise TwitchError(f"{path}: failed after retries")


def pages(path: str, limit: int = 1000, **params):
    after = None
    n = 0
    while True:
        j = get(path, first=100, **({"after": after} if after else {}), **params)
        for row in j.get("data", []):
            yield row
            n += 1
            if n >= limit:
                return
        after = (j.get("pagination") or {}).get("cursor")
        if not after or not j.get("data"):
            return


def _dur(s: str) -> int:
    """Twitch durations look like '3h12m5s'."""
    return sum(int(v) * {"h": 3600, "m": 60, "s": 1}[u] for v, u in re.findall(r"(\d+)([hms])", s or ""))


def _ts(s: str) -> float:
    return dt.datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()


def _iso(t: float) -> str:
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def video_id(url: str) -> str | None:
    m = re.search(r"twitch\.tv/videos/(\d+)", url or "")
    return m.group(1) if m else None


def video(vid: str) -> dict | None:
    d = get("videos", id=vid).get("data") or []
    if not d:
        return None
    v = d[0]
    return _video(v)


def _video(v: dict) -> dict:
    return {"id": v["id"], "user_id": v["user_id"], "login": v["user_login"], "name": v["user_name"],
            "title": v.get("title") or "", "language": v.get("language") or "",
            "created": _ts(v["created_at"]), "duration": _dur(v["duration"]), "stream_id": v.get("stream_id"),
            "views": v.get("view_count", 0), "type": v.get("type")}


def past_streams(user_id: str, n: int = 10) -> list[dict]:
    """A channel's latest finished streams (newest first), like video()."""
    return [_video(v) for v in pages("videos", limit=n, user_id=user_id, type="archive")]


def viewer_clips(v: dict, limit: int = 500) -> list[dict]:
    """Clips viewers made of this VOD: where they are in the VOD ("t" to "end"), their views, title and
    who made them. Twitch's `vod_offset` is the *end* of the clip, whatever its docs say: checked in
    December 2026 by matching the sound of 34 clips to their VODs.
    Asked for in steps of an hour: Twitch gives the most-viewed clips of a time span first and only so
    many of them, and what matters is how many people clipped a moment, not the views of their clips."""
    begin, live = v["created"] - 60, v["created"] + v["duration"]
    later = min(time.time(), live + 14 * 86400)  # clips made up to 2 weeks later
    edges = [begin + k * 3600 for k in range(int((live - begin) // 3600) + 1)] + [live + 3600, later]
    spans = [(x, min(y, later)) for x, y in zip(edges, edges[1:]) if min(y, later) - x > 1]
    def fetch(span):
        return list(pages("clips", limit=limit, broadcaster_id=v["user_id"], started_at=_iso(span[0]), ended_at=_iso(span[1])))
    _token()  # once, before the threads need it
    with ThreadPoolExecutor(4) as ex:
        found = {c["id"]: c for part in ex.map(fetch, spans) for c in part}
    out = []
    for c in found.values():
        if c.get("video_id") != v["id"] or c.get("vod_offset") is None:
            continue
        length, stop = float(c.get("duration") or 30), float(c["vod_offset"])
        out.append({"t": max(stop - length, 0.0), "end": stop, "len": length, "views": int(c.get("view_count") or 0),
                    "title": (c.get("title") or "").strip()[:80], "by": c.get("creator_id")})
    return sorted(out, key=lambda c: c["views"], reverse=True)


def streamer(user_id: str) -> dict:
    """Size and age of a channel, to decide how much to trust audience signals."""
    u = (get("users", id=user_id).get("data") or [{}])[0]
    followers = get("channels/followers", broadcaster_id=user_id).get("total", 0)
    created = _ts(u["created_at"]) if u.get("created_at") else None
    years = (time.time() - created) / (365.25 * 86400) if created else None
    kind = u.get("broadcaster_type") or "regular"  # partner | affiliate | "" (regular)
    if kind == "partner" or followers >= 100_000:
        tier = "big"
    elif followers >= 5_000:
        tier = "mid"
    else:
        tier = "small"
    return {"login": u.get("login"), "type": kind, "followers": followers,
            "account_years": round(years, 1) if years is not None else None, "tier": tier}


def users_by_login(logins: list[str]) -> list[dict]:
    out = []
    for k in range(0, len(logins), 100):
        out += get("users", login=logins[k:k + 100]).get("data") or []
    return out


def live(user_ids: list[str]) -> list[dict]:
    """Which of these channels are live right now."""
    out = []
    for k in range(0, len(user_ids), 100):
        for s in get("streams", user_id=user_ids[k:k + 100], type="live").get("data") or []:
            out.append({"user_id": s["user_id"], "login": s["user_login"], "stream_id": s["id"],
                        "started": _ts(s["started_at"]), "title": s.get("title", "")})
    return out


def clip_curve(clips: list[dict], seconds: int):
    """Per-second weight of viewer clips: each clip adds 1 + log(1 + views) over the part it covers."""
    import numpy as np
    r = np.zeros(max(seconds, 1), dtype=np.float32)
    for c in clips:
        a = int(max(0, c["t"]))
        b = min(seconds, int(a + max(c["len"], 5)))
        if a < seconds:
            r[a:b] += 1 + math.log1p(c["views"])
    return r


def _check(urls: list[str]) -> int:
    if not configured():
        print("TWITCH_CLIENT_ID / TWITCH_CLIENT_SECRET not set")
        return 2
    _token()
    print("token: ok")
    for url in urls:
        vid = video_id(url)
        v = video(vid) if vid else None
        if not v:
            print(f"{url}: no such VOD (deleted or not a Twitch VOD)")
            continue
        s = streamer(v["user_id"])
        clips = viewer_clips(v)
        age_h = (time.time() - v["created"]) / 3600
        print(f"{url}: {v['login']} · {v['duration'] // 60} min · {age_h:.0f} h old · stream_id {v['stream_id']}")
        print(f"  streamer: {s['type']}, {s['followers']:,} followers, account {s['account_years']} y -> {s['tier']}")
        print(f"  viewer clips on this VOD: {len(clips)}")
        for c in clips[:5]:
            t = int(c["t"])
            print(f"    {t // 3600}:{t % 3600 // 60:02d}:{t % 60:02d}  {c['views']:>6} views  {c['title']}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "check":
        sys.exit(_check(sys.argv[2:]))
    print(__doc__)
