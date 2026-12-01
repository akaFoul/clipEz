"""Read public campaign cards from Musubi (musubiclip.com), an Indian
clipping marketplace that pays in INR to UPI.

The page sits behind a Cloudflare check and renders client-side, so this
uses a headless Chromium via Playwright. If Playwright is not installed the
source is skipped and the run continues with the other sources.
"""
from __future__ import annotations

import os
import re
from pathlib import Path

# Keep Playwright's Chromium inside the project so the scheduled task and an
# interactive shell always see the same browser install.
os.environ.setdefault("PLAYWRIGHT_BROWSERS_PATH", str(Path(__file__).resolve().parent.parent / ".browsers"))

URL = "https://musubiclip.com/content/campaign/discover/?show=campaigns"
BASE = "https://musubiclip.com"
_RATE_RE = re.compile(r"₹\s*([\d,.]+)\s*/\s*1K", re.I)

_JS = """
() => [...document.querySelectorAll('a')]
  .filter(a => /\\/1K/i.test(a.innerText) && /[?&]id=/.test(a.getAttribute('href') || ''))
  .map(a => ({href: a.getAttribute('href'), text: a.innerText}))
"""


def _parse_card(href: str, text: str) -> dict | None:
    parts = [p.strip() for p in text.split("\n") if p.strip()]
    m = _RATE_RE.search(text)
    if not m or len(parts) < 3:
        return None
    cid = re.search(r"[?&]id=([^&]+)", href).group(1)
    brand = parts[0].split("·")[0].strip()
    title = parts[1]
    plat_line = next((p for p in parts if re.search(r"instagram|youtube|facebook", p, re.I)), "")
    platforms = sorted({p for p in ("instagram", "youtube", "facebook") if p in plat_line.lower()})
    used = re.search(r"(\d+)%\s*used", text)
    return {
        "source": "musubi",
        "id": cid,
        "url": BASE + href,
        "title": title,
        "brand": brand,
        "category": "",
        "type": "cpm",
        "platforms": platforms,
        "currency": "INR",
        "rate_per_1k": float(m.group(1).replace(",", "")),
        "rate_label": f"₹{m.group(1)}",
        "pool": 0,
        "budget_total": 0,
        "budget_left": 0,
        "budget_used_pct": int(used.group(1)) if used else None,
        "creators": 0,
        "submissions": 0,
        "requires_application": False,
        "verified": False,
        "launched_ms": None,
        "description": "",
        "max_payout": 0,
    }


def list_campaigns() -> list[dict]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        raise RuntimeError("Playwright not installed: pip install playwright && python -m playwright install chromium")

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=True)
        try:
            page = browser.new_page()
            page.goto(URL, wait_until="domcontentloaded", timeout=60_000)
            try:
                page.wait_for_function(
                    "() => [...document.querySelectorAll('a')].some(a => /\\/1K/i.test(a.innerText))",
                    timeout=45_000,
                )
            except Exception:
                raise RuntimeError("Musubi page did not show any campaign cards (Cloudflare check or layout change)")
            cards = page.evaluate(_JS)
        finally:
            browser.close()

    found: dict[str, dict] = {}
    for card in cards:
        c = _parse_card(card["href"], card["text"])
        if c:
            prev = found.get(c["id"])
            # The same campaign shows in several lists; keep the card with the most detail.
            if not prev or (prev["budget_used_pct"] is None and c["budget_used_pct"] is not None):
                found[c["id"]] = c
    return list(found.values())
