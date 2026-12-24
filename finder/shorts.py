"""What strangers really watched: the YouTube Shorts of a campaign with their views, the failures too.

Most campaigns make every clipper use the same hashtag, so its page on YouTube lists all their clips (about 800,
those with at least 1,000 views). Two things can be read from it: how often a clip of this campaign passes 10,000
views, and which stories did it again and again.
"""
from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor

import requests

UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36",
      "Accept-Language": "en-US,en;q=0.9"}
# Hashtags many campaigns share: only Shorts that also name the streamer count.
SHARED = {"fortnitecreative", "uefn", "fortnite", "fortniteclips", "gaming", "gamer", "shorts", "ad", "sponsored", "clips", "twitch",
          "roblox", "minecraft", "valorant", "callofduty", "streamer", "fyp", "viral", "mastertheelements", "paidpartnership"}
WON = 10_000  # views most campaigns ask for before they pay


def _find(o, key: str):
    """Every value under this key, however deep."""
    if isinstance(o, dict):
        for k, v in o.items():
            if k == key:
                yield v
            else:
                yield from _find(v, key)
    elif isinstance(o, list):
        for v in o:
            yield from _find(v, key)


def _views(text: str) -> int | None:
    m = re.match(r"([\d.,]+)\s*([KMB]?)\b", text or "")
    return int(float(m[1].replace(",", "")) * {"": 1, "K": 1e3, "M": 1e6, "B": 1e9}[m[2]]) if m else None


def _page(data) -> list[dict]:
    out = []
    for x in _find(data, "shortsLockupViewModel"):
        said = x.get("accessibilityText") or ""  # "<title>, 3.2 thousand views - play Short"
        parts = [(p.get("text") or {}).get("content") or "" for row in _find(x.get("overlayMetadata"), "metadataParts") for p in row]
        views = next((_views(p) for p in parts if "view" in p), None)
        if views is not None and x.get("entityId"):
            out.append({"id": x["entityId"][-11:], "views": views,
                        "title": re.sub(r", [\w.,]+(?: thousand| million| billion)? views? - play Short$", "", said)})
    return out


def listed(tag: str, pages: int = 24) -> list[dict]:
    """The Shorts under a hashtag: [{"id", "title", "views"}], most viewed first."""
    s = requests.Session()
    page = s.get(f"https://www.youtube.com/hashtag/{tag.lstrip('#').lower()}/shorts", headers=UA, timeout=20).text
    m = re.search(r"var ytInitialData = (\{.*?\});</script>", page, re.S)
    if not m:
        return []
    data = json.loads(m[1])
    def conf(name):
        x = re.search(rf'"{name}":"([^"]+)"', page)
        return x[1] if x else ""
    client = {"clientName": "WEB", "clientVersion": conf("INNERTUBE_CLIENT_VERSION"), "hl": "en", "gl": "US",
              "visitorData": conf("VISITOR_DATA")}
    found: dict[str, dict] = {}
    for _ in range(pages):
        for x in _page(data):
            found.setdefault(x["id"], x)
        more = next((c.get("token") for item in _find(data, "continuationItemRenderer") for c in _find(item, "continuationCommand")), None)
        if not more:
            break
        for wait in (0.2, 1.5, 4):  # now and then a page comes back empty
            time.sleep(wait)
            r = s.post("https://www.youtube.com/youtubei/v1/browse?prettyPrint=false", timeout=20,
                       json={"context": {"client": client}, "continuation": more},
                       headers={**UA, "Origin": "https://www.youtube.com", "X-Youtube-Client-Name": "1",
                                "X-Youtube-Client-Version": client["clientVersion"]})
            data = r.json() if r.ok else {}
            if _page(data):
                break
    return sorted(found.values(), key=lambda x: -x["views"])


def _plain(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


def of_campaign(hashtags: list[str], names: list[str] = (), paid: int | None = None) -> list[dict]:
    """The Shorts made for a campaign, most viewed first. With a hashtag of its own: all under it. With only shared
    ones: those under the streamers' names or the shared tags that carry both. `paid`: clips the campaign has paid for;
    many more winners than that means the hashtag is an old one that fans use too, so it says nothing about the campaign
    ([]). Never fails: [] when YouTube doesn't answer."""
    tags = [t.lstrip("#").lower() for t in hashtags or []]
    own = [t for t in tags if t not in SHARED][:2]
    names = [n for n in dict.fromkeys(_plain(n) for n in names or []) if len(n) > 3][:4]
    ask = own or (names + tags[:1] if names and tags else [])
    def look(t):
        try:
            return listed(t, 24 if own else 10)
        except Exception as e:
            print(f"shorts #{t}: {type(e).__name__} {str(e)[:100]}", flush=True)
            return []
    with ThreadPoolExecutor(3) as ex:
        lists = list(ex.map(look, ask))
    found: dict[str, dict] = {}
    for got in lists:
        for x in got:
            text = x["title"].lower()
            if own or (any(f"#{g}" in text for g in tags) and any(n in _plain(text) for n in names)):
                found.setdefault(x["id"], x)
    if paid is not None and sum(x["views"] >= WON for x in found.values()) > 2 * paid + 10:
        return []
    return sorted(found.values(), key=lambda x: -x["views"])
