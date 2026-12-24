"""Read public campaign listings from Content Rewards (contentrewards.com).

The /c/discover pages are Next.js server-rendered and embed the campaign
objects in the React Server Components payload (self.__next_f.push calls),
so plain HTTP is enough: no browser, no login. robots.txt allows /c/.
"""
from __future__ import annotations

import json
import re
import time

import requests

BASE = "https://contentrewards.com"
# The main page shows a selection only; the numbered clipping pages hold the full list (100 each).
LIST_PAGES = ["/c/discover", "/c/discover/clipping", "/c/discover/youtube", "/c/discover/instagram",
              "/c/discover/x", "/c/discover/high-paying"]
NUMBERED = "/c/discover/clipping?page={n}"
MAX_PAGES = 15
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ClipHustleCampaignFinder/1.0"
_PUSH_RE = re.compile(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)', re.S)


def _get(url: str, session: requests.Session) -> str:
    r = session.get(url, headers={"User-Agent": UA}, timeout=30)
    r.raise_for_status()
    return r.text


def _rsc_payload(html: str) -> str:
    """Join the decoded RSC chunks of a Next.js page into one string."""
    return "".join(json.loads(m.group(1)) for m in _PUSH_RE.finditer(html))


def _objects_after(payload: str, key: str):
    """Yield every JSON value that follows `"key":` in the payload."""
    dec = json.JSONDecoder()
    needle = f'"{key}":'
    i = payload.find(needle)
    while i != -1:
        try:
            obj, _ = dec.raw_decode(payload, i + len(needle))
            yield obj
        except json.JSONDecodeError:
            pass
        i = payload.find(needle, i + 1)


def _campaign_objects(payload: str):
    """Yield every campaign card object in the payload.

    Campaign cards are serialised with sorted keys, so each one starts with
    `{"availableBudgetRaw":`. Matching on that catches cards in every list on
    the page (featured, GTA 6, most searched, all campaigns...).
    """
    dec = json.JSONDecoder()
    needle = '{"availableBudgetRaw":'
    i = payload.find(needle)
    while i != -1:
        try:
            obj, _ = dec.raw_decode(payload, i)
            yield obj
        except json.JSONDecodeError:
            pass
        i = payload.find(needle, i + 1)


def _unescape(s: str) -> str:
    # RSC escapes a literal leading "$" as "$$".
    return s[1:] if isinstance(s, str) and s.startswith("$$") else s


def _normalise(c: dict) -> dict:
    c = {k: _unescape(v) for k, v in c.items()}
    is_pool = c.get("type") == "pool"
    return {
        "source": "contentrewards",
        "id": c["id"],
        "url": f"{BASE}/c/campaigns/{c['id']}",
        "title": c.get("title", "").strip(),
        "brand": c.get("brand", ""),
        "category": c.get("category") or "",
        "type": c.get("type", ""),  # cpm | pool | ...
        "platforms": sorted(c.get("platforms") or []),
        "currency": "USD",
        "rate_per_1k": c.get("payoutSortRaw") or 0,  # headline CPM in dollars
        "rate_label": c.get("ratePer1kLabel") or "",
        "pool": (c.get("poolCents") or 0) / 100 if is_pool else 0,
        "budget_total": c.get("budgetTotalRaw") or 0,
        "budget_left": c.get("availableBudgetRaw") or 0,
        "creators": c.get("creatorCountRaw") or 0,
        "submissions": c.get("submissionCountRaw") or 0,
        "requires_application": bool(c.get("requiresApplication")),
        "verified": bool(c.get("isVerified")),
        "launched_ms": c.get("launchedAtMs"),
        "description": c.get("description") or "",
        "max_payout": (c.get("maxPayoutCents") or 0) / 100,
    }


def _page_campaigns(path: str, session: requests.Session) -> list[dict]:
    payload = _rsc_payload(_get(BASE + path, session))
    return [_normalise(c) for c in _campaign_objects(payload) if isinstance(c, dict) and c.get("id") and c.get("title")]


def list_campaigns(session: requests.Session | None = None, pause: float = 1.0) -> list[dict]:
    """Every live clipping campaign. The site lists 100 per numbered page, so walk the pages until one
    is empty or missing; the first two pages alone hold only about a quarter of them."""
    session = session or requests.Session()
    found: dict[str, dict] = {}
    for path in LIST_PAGES:
        try:
            for c in _page_campaigns(path, session):
                found.setdefault(c["id"], c)
        except requests.HTTPError:
            if path in LIST_PAGES[:2]:  # the two main lists must work; the hub pages are extras
                raise
        time.sleep(pause)
    for n in range(2, MAX_PAGES + 1):
        try:
            got = _page_campaigns(NUMBERED.format(n=n), session)
        except requests.HTTPError:  # past the last page
            break
        if not got:
            break
        for c in got:
            found.setdefault(c["id"], c)
        time.sleep(pause)
    return list(found.values())


def campaign_details(campaign_id: str, session: requests.Session | None = None) -> dict:
    """From the campaign page: per-platform rates and min/max payout per clip, and how its clips did so far
    ("paid", see _paid)."""
    session = session or requests.Session()
    payload = _rsc_payload(_get(f"{BASE}/c/campaigns/{campaign_id}", session))
    rates = {}
    for model in _objects_after(payload, "payoutModel"):
        if isinstance(model, list):
            for p in model:
                if isinstance(p, dict) and p.get("platform"):
                    rates[p["platform"]] = {
                        "rate_per_1k": (p.get("rate") or 0) / 100,
                        "min_payout": (p.get("minPayout") or 0) / 100,
                        "max_payout": (p.get("maxPayout") or 0) / 100,
                    }
            if rates:
                break
    return {"platform_rates": rates, "paid": _paid(payload)}


def _paid(payload: str) -> dict | None:
    """What clippers got out of a campaign so far: {"clips": approved ones, "people", "views", "spent": dollars,
    "clips_a_day": over its last seven full days (they are approved in batches), "views_a_day": over the last three,
    "on_hold": takes no clips now}. None when the page doesn't say."""
    m = next((x for x in _objects_after(payload, "metrics") if isinstance(x, dict) and "approvedSubmissionCount" in x), None)
    if not m:
        return None
    days = [d for d in m.get("chartPoints") or [] if isinstance(d, dict)][:-1]  # the last one is today, not over yet
    while days and not days[0].get("totalViews"):  # before the first clip
        days.pop(0)
    week, last = days[-7:], days[-3:]
    return {"clips": m.get("approvedSubmissionCount") or 0, "people": m.get("creatorCount") or 0, "views": m.get("totalViews") or 0,
            "spent": (m.get("budgetSpentCents") or 0) / 100,
            "clips_a_day": round(sum(d.get("approvedSubmissionCount") or 0 for d in week) / max(len(week), 1), 2),
            "views_a_day": round(sum(d.get("totalViews") or 0 for d in last) / max(len(last), 1)),
            "on_hold": next((x for x in _objects_after(payload, "submissionsOnHold")), False) is True}


def post_time(url: str) -> float | None:
    """When a TikTok, X or Instagram post was made (unix time): their post numbers contain it. YouTube's don't."""
    if m := re.search(r"tiktok\.com/.*?/(?:video|photo)/(\d{15,})", url):
        return float(int(m[1]) >> 32)
    if m := re.search(r"(?:x|twitter)\.com/.*?/status/(\d{15,})", url):
        return ((int(m[1]) >> 22) + 1288834974657) / 1000
    if m := re.search(r"instagram\.com/(?:[\w.]+/)?(?:reels?|p)/([\w-]{11})", url):
        n = 0
        for c in m[1]:
            n = n * 64 + "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_".index(c)
        return ((n >> 23) + 1314220021721) / 1000
    return None


def top_clips(campaign_id: str, session: requests.Session | None = None) -> list[dict]:
    """The campaign's best clips so far, as its page shows them (up to nine, most viewed first): views,
    title, who made it ("by"), platform, a link to the video file and when it was posted (if the link says so)."""
    payload = _rsc_payload(_get(f"{BASE}/c/campaigns/{campaign_id}", session or requests.Session()))
    best = max((x for x in _objects_after(payload, "topClips") if isinstance(x, list)), key=len, default=[])
    out = [{"views": int(c.get("totalViews") or 0), "title": _unescape(c.get("title") or "").strip(), "by": c.get("userId"),
            "platform": c.get("platform") or "", "video": c["videoUrl"], "posted": post_time(c.get("postUrl") or "")}
           for c in best if isinstance(c, dict) and str(c.get("videoUrl") or "").startswith("https://")]
    return sorted(out, key=lambda c: -c["views"])
