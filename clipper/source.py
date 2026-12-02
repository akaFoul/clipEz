"""Get VOD metadata, audio, chat replay and short video sections with yt-dlp.

Only the audio of the full VOD is downloaded (for transcription and loudness);
video is downloaded just for the chosen sections, so a 3-hour stream costs
~100 MB instead of several GB.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import yt_dlp
from yt_dlp.utils import download_range_func

from .tools import ffmpeg


def _opts(**extra) -> dict:
    return {"quiet": True, "no_warnings": True, "noprogress": True,
            "ffmpeg_location": ffmpeg(), "retries": 5, "fragment_retries": 10,
            "concurrent_fragment_downloads": 8, **extra}


def clean_url(url: str) -> str:
    return re.sub(r"[?&]t=[^&]*", "", url)


def recent_vods(channel: str, n: int = 3) -> list[str]:
    """Latest finished streams of a Twitch / YouTube / Kick channel (newest first)."""
    m = re.match(r"https?://(?:www\.)?twitch\.tv/([\w-]+)/?$", channel)
    if m:
        lists = [f"https://www.twitch.tv/{m.group(1)}/videos?filter=archives&sort=time"]
    elif re.match(r"https?://(?:www\.)?youtube\.com/(@[\w.-]+|channel/[\w-]+|c/[\w-]+)/?$", channel):
        base = channel.rstrip("/")
        lists = [base + "/streams", base + "/videos"]  # past livestreams first, then uploads
    elif re.match(r"https?://(?:www\.)?kick\.com/[\w-]+/?$", channel):
        lists = [channel.rstrip("/") + "/videos"]
    else:
        return []
    for lst in lists:
        try:
            with yt_dlp.YoutubeDL(_opts(extract_flat="in_playlist", playlistend=n * 2, skip_download=True)) as ydl:
                data = ydl.extract_info(lst, download=False)
        except Exception:
            continue
        urls = []
        for e in (data or {}).get("entries") or []:
            if e.get("live_status") in ("is_live", "is_upcoming"):
                continue
            dur = e.get("duration") or 0
            if dur and dur < 600:  # skip shorts/trailers: we need real streams or long videos
                continue
            u = e.get("url") or e.get("webpage_url")
            if u and u.startswith("http"):
                urls.append(u)
            if len(urls) >= n:
                break
        if urls:
            return urls
    return []


def info(url: str) -> dict:
    with yt_dlp.YoutubeDL(_opts(skip_download=True)) as ydl:
        i = ydl.extract_info(clean_url(url), download=False)
    return {"id": i.get("id"), "title": i.get("title") or "", "uploader": i.get("uploader") or "",
            "duration": i.get("duration") or 0, "url": clean_url(url),
            "has_chat": "rechat" in (i.get("subtitles") or {}) or "live_chat" in (i.get("subtitles") or {})}


def audio(url: str, workdir: Path) -> Path:
    """Download the full VOD's audio track (Twitch has an audio-only rendition)."""
    out = workdir / "audio.%(ext)s"
    with yt_dlp.YoutubeDL(_opts(format="bestaudio/ba/worst", outtmpl=str(out))) as ydl:
        i = ydl.extract_info(clean_url(url), download=True)
        return Path(ydl.prepare_filename(i))


def chat_times(url: str, workdir: Path) -> list[tuple[float, str]]:
    """(seconds, message) pairs from the chat replay, if the site provides one."""
    opts = _opts(skip_download=True, writesubtitles=True, subtitleslangs=["rechat", "live_chat"],
                 outtmpl=str(workdir / "chat"))
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.extract_info(clean_url(url), download=True)
    except Exception:
        return []
    msgs: list[tuple[float, str]] = []
    for f in workdir.glob("chat*.json"):
        try:
            data = json.loads(f.read_text(encoding="utf8"))
        except json.JSONDecodeError:  # live_chat is JSON lines
            data = [json.loads(l) for l in f.read_text(encoding="utf8").splitlines() if l.strip()]
        items = data.get("comments", data) if isinstance(data, dict) else data
        for c in items if isinstance(items, list) else []:
            t = c.get("content_offset_seconds")
            text = ((c.get("message") or {}).get("body")) if isinstance(c.get("message"), dict) else None
            if t is None and "replayChatItemAction" in c:  # YouTube live_chat replay
                a = c["replayChatItemAction"]
                t = int(a.get("videoOffsetTimeMsec", 0)) / 1000
                try:
                    r = a["actions"][0]["addChatItemAction"]["item"]["liveChatTextMessageRenderer"]
                    text = "".join(run.get("text", "") for run in r["message"]["runs"])
                except (KeyError, IndexError, TypeError):
                    text = ""
            if t is not None:
                msgs.append((float(t), text or ""))
    return sorted(msgs)


def section(url: str, start: float, end: float, out: Path) -> Path:
    """Download only [start, end] of the video, up to 1080p."""
    opts = _opts(
        format="bv*[height<=1080]+ba/b[height<=1080]/b",
        merge_output_format="mp4",
        download_ranges=download_range_func(None, [(start, end)]),
        force_keyframes_at_cuts=True,
        outtmpl=str(out.with_suffix(".%(ext)s")),
    )
    with yt_dlp.YoutubeDL(opts) as ydl:
        i = ydl.extract_info(clean_url(url), download=True)
        path = Path(ydl.prepare_filename(i))
    mp4 = path.with_suffix(".mp4")
    return mp4 if mp4.exists() else path
