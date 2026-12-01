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
LIST_PAGES = ["/c/discover", "/c/discover/clipping"]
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


def list_campaigns(session: requests.Session | None = None) -> list[dict]:
    session = session or requests.Session()
    found: dict[str, dict] = {}
    for path in LIST_PAGES:
        payload = _rsc_payload(_get(BASE + path, session))
        for c in _campaign_objects(payload):
            if isinstance(c, dict) and c.get("id") and c.get("title"):
                found.setdefault(c["id"], _normalise(c))
        time.sleep(1)
    return list(found.values())


def campaign_details(campaign_id: str, session: requests.Session | None = None) -> dict:
    """Per-platform rates and min/max payout per clip from the campaign page."""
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
    return {"platform_rates": rates}
