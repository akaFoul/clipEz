"""Fetch a campaign's external rules page and pull out the rules the clipper
has to follow (minimum views, audience, hashtags, deadlines, bans)."""
from __future__ import annotations

import datetime as dt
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


_ANCHOR = re.compile(r"<a\b[^>]*?href=\"([^\"]+)\"[^>]*>(.*?)</a>", re.S | re.I)
_CLOCK = r"\d{1,3}:\d{2}(?::\d{2})?"
_PART = re.compile(rf"({_CLOCK})\s*[-\u2013\u2014]+\s*({_CLOCK}|end)", re.I)
_TWITCH_NAME = re.compile(r"twitch\.tv/([A-Za-z0-9_]{3,25})(?![\w/])", re.I)


def _text(fragment: str) -> str:
    return re.sub(r"\s+", " ", htmllib.unescape(re.sub(r"<[^>]+>", " ", fragment))).strip()


def link_time(url: str) -> float | None:
    """The ?t= start of a video link ("5h34m2s", "20042", "1:02:03") in seconds."""
    m = re.search(r"[?&]t=([^&#]+)", url)
    if not m:
        return None
    v = m.group(1)
    if re.fullmatch(r"(?:\d+[hms])+", v):
        return float(sum(int(n) * {"h": 3600, "m": 60, "s": 1}[u] for n, u in re.findall(r"(\d+)([hms])", v)))
    if re.fullmatch(r"\d+(?::\d{2}){0,2}", v):
        return _clock(v)
    return None


def _clock(t: str, hours: bool = False) -> float:
    """"5:34:02" -> seconds. "34:00" is minutes:seconds, or hours:minutes when `hours`."""
    p = [int(x) for x in t.split(":")]
    if len(p) == 2 and hours:
        p.append(0)
    return float(sum(v * 60 ** k for k, v in enumerate(reversed(p))))


def part_of(label: str, start: float | None = None) -> tuple[float, float | None] | None:
    """The part of a VOD named next to its link: "Emiru (5:34:02 - 7:39:02)" -> (20042, 27542),
    "Sydeon (34:00 - END)" -> (2040, None). `start`: the link's own ?t= second, which settles whether
    "2:35" means minutes or hours; without it, a part under 5 minutes must have meant hours."""
    m = _PART.search(label or "")
    if not m:
        return None
    a, b = m.group(1), m.group(2)
    end = None if b.lower() == "end" else b
    short = a.count(":") == 1 and (end is None or end.count(":") == 1)
    hours = False
    if short and start is not None:
        hours = abs(_clock(a, True) - start) <= 90 < abs(_clock(a) - start)
    elif short and end is not None:
        hours = 0 <= _clock(end) - _clock(a) < 300
    x, y = _clock(a, hours), _clock(end, hours) if end else None
    return None if y is not None and y - x < 60 else (x, y)


def footage(raw: str) -> list[dict]:
    """The VODs a campaign page links, each with its label and the part that may be clipped:
    [{"url", "label", "start", "end"}] (None = from the start / to the end)."""
    out, seen = [], set()
    for href, inner in _ANCHOR.findall(raw or ""):
        found = video_links(href)
        if not found:
            continue
        url, label = found[0], _text(inner)
        key = re.sub(r"[?&]t=[^&]*", "", url)
        if key in seen:
            continue
        seen.add(key)
        t = link_time(url)
        part = part_of(label, t) or ((t, None) if t else (None, None))
        name = re.sub(r"^(?:reference|resource)s?\b[\s:]*", "", label, flags=re.I)
        name = re.sub(r"\s*\(.*$", "", name).strip(" -:|")
        out.append({"url": url, "label": name[:60], "start": part[0], "end": part[1]})
    return out


def approved_list(raw: str) -> tuple[str, list[str]]:
    """Some campaigns keep their approved streamers in a public Google Doc: (its text, Twitch names)."""
    text, names = "", []
    for href, inner in _ANCHOR.findall(raw or ""):
        m = re.match(r"https?://docs\.google\.com/document/d/([\w-]{20,})", htmllib.unescape(href))
        if not m or m.group(1) in text:
            continue
        try:
            r = requests.get(f"https://docs.google.com/document/d/{m.group(1)}/export?format=txt",
                             headers={"User-Agent": UA}, timeout=30)
        except requests.RequestException:
            continue
        r.encoding = "utf-8"
        if not r.ok or not re.search(r"approved", f"{_text(inner)} {r.text[:1500]}", re.I):
            continue
        found = [n.lower() for n in _TWITCH_NAME.findall(r.text) if n.lower() not in ("videos", "directory")]
        if found:
            text += f"\n\n{r.text[:6000]}"
            names += [n for n in dict.fromkeys(found) if n not in names]
    return text, names


_MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
_DATE = re.compile(r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?\s+(\d{1,2})(?:st|nd|rd|th)?"
                   r"(?:,?\s+(20\d\d))?(?:\s*(?:at|,|@)?\s*(\d{1,2})(?::(\d{2}))?\s*(am|pm))?", re.I)


def _date(m: re.Match, now: dt.datetime) -> dt.datetime | None:
    """A date in the text as UTC. Times are US time, so 8 hours are added (Pacific, the latest)."""
    month, day = _MONTHS[m.group(1).lower()[:3]], int(m.group(2))
    hour = int(m.group(4)) % 12 + (12 if (m.group(6) or "").lower() == "pm" else 0) if m.group(4) else 0
    try:
        d = dt.datetime(int(m.group(3) or now.year), month, day, hour, int(m.group(5) or 0), tzinfo=dt.timezone.utc)
        if not m.group(3):  # no year given: the one that lands closest to today
            d = min((d.replace(year=now.year + k) for k in (-1, 0, 1)), key=lambda x: abs(x - now))
    except ValueError:
        return None
    return d + dt.timedelta(hours=8)


def dates(text: str, now: dt.datetime | None = None) -> dict:
    """{"closes_at": unix time submissions close, "footage_date": day the allowed streams went out}."""
    now = now or dt.datetime.now(dt.timezone.utc)
    out: dict = {}
    for line in (text or "").splitlines():
        for m in _DATE.finditer(line):
            d = _date(m, now)
            if d is None:
                continue
            if re.search(r"\b(?:submissions?|campaign|entries)\b[^.]{0,40}\b(?:close|end)", line, re.I) or \
                    re.search(r"\bdeadline\b|\bset to end\b", line, re.I):
                out["closes_at"] = min(out.get("closes_at", 10**12), d.timestamp())
            elif re.search(r"\b(?:streams?|vods?|footage|broadcast|tournament|cup|event|live)\b", line, re.I) and \
                    not re.search(r"\b(?:started|ended|posted)\b", line, re.I):
                out.setdefault("footage_date", (d - dt.timedelta(hours=8)).date().isoformat())
    return out


_BANNED = re.compile(r"\b(?:no|not|never|without|prohibited|banned|forbidden|don't|do not|isn't|aren't)\b", re.I)


def bans_ai_edits(text: str) -> bool:
    """True when the rules forbid AI *editing or captions* ("No AI-generated content, AI edits, or AI
    captions/descriptions"), not only AI-generated videos. Our clips are cut and titled with AI, so
    those campaigns are off limits; real footage under "no AI-generated videos" is fine."""
    return any(re.search(r"\bAI[- ](?:assisted |made |written )?(?:edit|caption|description|title|voice)", line, re.I)
               and _BANNED.search(line) for line in re.split(r"[\n.]", text or ""))


def must_name(text: str) -> list[str]:
    """Creators the caption or on-screen text has to name, when the rules list them."""
    m = re.search(r"mention at least one of the creators?['\u2019]?s? names?\s*:?\s*([^.\n]{3,200})", text or "", re.I)
    if not m:
        return []
    return [n.strip() for n in re.split(r",|&|\band\b|\bor\b", m.group(1)) if n.strip()][:12]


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


_LOGO = re.compile(r"\b(logo|watermark|banner)s?\b", re.I)
_DUTY = re.compile(r"\b(must|have to|has to|needs? to|required?|requires|mandatory|throughout)\b|"
                   r"\b(add|include|put|place|use) (our|the|a|your)\b", re.I)
_NOT = re.compile(r"\bno\b|not allowed|\bnot\b|without|avoid|don.?t\b|never|prohibited|free of|remove", re.I)


def needs_logo(text: str) -> bool:
    """Does the campaign want its logo, watermark or banner on the video? ("Logos of any kind are not
    allowed, except the X logo" alone doesn't: that only permits it.)"""
    return any(_LOGO.search(x) and _DUTY.search(x) and not _NOT.search(re.split(r",? except", x, flags=re.I)[0])
               for x in re.split(r"\n|(?<=[.!])\s", text))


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
    if any(re.search(r"AI[- ]generated", line, re.I) and _BANNED.search(line) for line in text.splitlines()):
        out["no_ai_generated"] = True
    if bans_ai_edits(text):
        out["no_ai_edits"] = True
    if must_name(text):
        out["must_name"] = must_name(text)
    out.update(dates(text))
    m = re.search(r"within\s+(\d+)\s*(minutes?|mins?|hours?|hrs?)\s+of\s+posting", text, re.I)
    if m:
        out["submit_within"] = f"{m.group(1)} {m.group(2)}"
    tags = sorted(set(re.findall(r"(?<![\w&])#[A-Za-z][\w]{1,40}", text)))
    if tags:
        out["hashtags"] = tags[:15]
    if re.search(r"no (logos?|watermarks?)", text, re.I):
        out["no_logos"] = True
    if needs_logo(text):
        out["needs_logo"] = True
    if re.search(r"english captions|no non-english", text, re.I):
        out["english_only"] = True
    return out


def fetch_rules(description: str) -> dict:
    url = rules_url(description)
    text = description or ""
    result: dict = {"rules_url": url, "source_links": source_links(description),
                    "video_links": video_links(description), "drive_links": drive_links(description),
                    "footage": [], "approved_channels": []}
    if url:
        try:
            raw = page_html(url)
            text = text + "\n\n" + page_text(url, raw)
            result["video_links"] = video_links(description + " " + raw)
            result["drive_links"] = drive_links(description + " " + raw)
            result["footage"] = footage(raw)
            listed, result["approved_channels"] = approved_list(raw)
            text += listed
        except Exception as e:  # a dead rules link shouldn't kill the run
            result["rules_error"] = str(e)[:200]
    result.update(extract(text))
    result["text"] = text
    return result
