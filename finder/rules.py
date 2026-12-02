"""Fetch a campaign's external rules page and pull out the rules the clipper
has to follow (minimum views, audience, hashtags, deadlines, bans)."""
from __future__ import annotations

import html as htmllib
import re

import requests

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) ClipHustleCampaignFinder/1.0"
_URL_RE = re.compile(r"https?://[^\s<>\"')\]]+")
# Links in descriptions that are the streamer's channels, not a rules page.
_NOT_RULES = re.compile(
    r"(twitch\.tv|youtube\.com|youtu\.be|instagram\.com|tiktok\.com|x\.com|twitter\.com|kick\.com|"
    r"discord\.(gg|com)|spotify\.com|apple\.com|drive\.google\.com|dropbox\.com|whop\.com)",
    re.I,
)


def rules_url(description: str) -> str | None:
    for url in _URL_RE.findall(description or ""):
        url = url.rstrip(".,;:")
        if not _NOT_RULES.search(url):
            return url
    return None


def source_links(description: str) -> list[str]:
    """Streamer channels / VOD links named in the description."""
    return [u.rstrip(".,;:") for u in _URL_RE.findall(description or "") if _NOT_RULES.search(u)]


_VIDEO_RE = re.compile(
    r"https?://(?:www\.)?(?:twitch\.tv/videos/\d+|youtube\.com/(?:watch\?v=|live/|shorts/)[\w-]+|youtu\.be/[\w-]+|"
    r"kick\.com/[\w-]+/videos/[\w-]+|kick\.com/video/[\w-]+)[^\s\"'<>]*",
    re.I,
)


def video_links(text: str) -> list[str]:
    """VOD / video links (Twitch, YouTube, Kick) in order, de-duplicated."""
    seen, out = set(), []
    for u in _VIDEO_RE.findall(htmllib.unescape(text or "")):
        key = re.sub(r"[?&]t=[^&]*", "", u)
        if key not in seen:
            seen.add(key)
            out.append(u)
    return out


_DRIVE_RE = re.compile(r"https?://(?:drive|docs)\.google\.com/(?:drive/(?:u/\d+/)?folders/[\w-]+|file/d/[\w-]+|"
                       r"open\?id=[\w-]+|uc\?[^\s\"'<>]*id=[\w-]+)[^\s\"'<>]*", re.I)


def drive_links(text: str) -> list[str]:
    """Google Drive file/folder links (campaign footage), de-duplicated."""
    seen, out = set(), []
    for u in _DRIVE_RE.findall(htmllib.unescape(text or "")):
        u = u.rstrip(".,;:)")
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


def page_html(url: str) -> str:
    r = requests.get(url, headers={"User-Agent": UA}, timeout=30)
    r.raise_for_status()
    return r.text


def page_text(url: str, raw: str | None = None) -> str:
    raw = raw if raw is not None else page_html(url)
    t = re.sub(r"<(script|style|noscript)\b.*?</\1>", " ", raw, flags=re.S | re.I)
    t = re.sub(r"<(br|/p|/div|/li|/h\d)\b[^>]*>", "\n", t, flags=re.I)
    t = htmllib.unescape(re.sub(r"<[^>]+>", " ", t))
    t = re.sub(r"[ \t\r\f\v]+", " ", t)
    return re.sub(r"\n\s*\n+", "\n", t).strip()


def extract(text: str) -> dict:
    """Best-effort rule extraction. Always keep the full text for a human/LLM."""
    out: dict = {}
    m = re.search(r"(?:min(?:imum)?\s*views?(?:\s*\(MVR\))?|minimum view requirement)\D{0,25}?([\d,]{3,})", text, re.I)
    if m:
        out["min_views"] = int(m.group(1).replace(",", ""))
    m = re.search(r"(\d{2,3})\s*%[^.\n]{0,90}?(english|usa|u\.s\.|tier[- ]?1|united states)", text, re.I)
    if m:
        out["audience_rule"] = m.group(0).strip()
    elif re.search(r"english[- ]speaking|tier[- ]?1 (audience|countries)|us audience", text, re.I):
        out["audience_rule"] = "English-speaking / Tier-1 audience required"
    if re.search(r"\b(india|indian)\b", text, re.I):
        out["mentions_india"] = True
    if re.search(r"AI[- ]generated", text, re.I):
        out["no_ai_generated"] = True
    m = re.search(r"within\s+(\d+)\s*(minutes?|mins?|hours?|hrs?)\s+of\s+posting", text, re.I)
    if m:
        out["submit_within"] = f"{m.group(1)} {m.group(2)}"
    tags = sorted(set(re.findall(r"(?<![\w&])#[A-Za-z][\w]{1,40}", text)))
    if tags:
        out["hashtags"] = tags[:15]
    if re.search(r"no (logos?|watermarks?)", text, re.I):
        out["no_logos"] = True
    if re.search(r"(must|need to) (include|add|use) (the |a )?(logo|watermark)", text, re.I):
        out["needs_logo"] = True
    if re.search(r"english captions|no non-english", text, re.I):
        out["english_only"] = True
    return out


def fetch_rules(description: str) -> dict:
    url = rules_url(description)
    text = description or ""
    result: dict = {"rules_url": url, "source_links": source_links(description),
                    "video_links": video_links(description), "drive_links": drive_links(description)}
    if url:
        try:
            raw = page_html(url)
            text = text + "\n\n" + page_text(url, raw)
            result["video_links"] = video_links(description + " " + raw)
            result["drive_links"] = drive_links(description + " " + raw)
        except Exception as e:  # a dead rules link shouldn't kill the run
            result["rules_error"] = str(e)[:200]
    result.update(extract(text))
    result["text"] = text
    return result
