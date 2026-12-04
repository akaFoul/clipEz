"""Get VOD metadata, audio, chat replay and short video sections with yt-dlp.

Only the audio of the full VOD is downloaded (for transcription and loudness);
video is downloaded just for the chosen sections, so a 3-hour stream costs
~100 MB instead of several GB.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import yt_dlp
from yt_dlp.utils import download_range_func

from .tools import ffmpeg, run

# ---------- Google Drive (footage that campaigns share as public Drive files/folders) ----------

DRIVE_DIR = Path(__file__).resolve().parent.parent / "work" / "drive"
VIDEO_EXT = (".mp4", ".mov", ".mkv", ".webm", ".m4v", ".avi", ".ts", ".flv")


def is_drive(url: str) -> bool:
    return bool(re.match(r"https?://(?:drive|docs)\.google\.com/", url or ""))


def _drive_id(url: str) -> tuple[str, str] | None:
    """('file' | 'folder', id) for a Drive link."""
    m = re.search(r"/folders/([\w-]{10,})", url)
    if m:
        return "folder", m.group(1)
    m = re.search(r"/file/d/([\w-]{10,})", url) or re.search(r"[?&]id=([\w-]{10,})", url)
    return ("file", m.group(1)) if m else None


def drive_videos(url: str, limit: int = 10) -> list[str]:
    """Video files behind a Drive link: the file itself, or the videos in a folder (as file links).
    Only works for links shared as "anyone with the link"."""
    kind = _drive_id(url)
    if not kind:
        return []
    if kind[0] == "file":
        return [f"https://drive.google.com/file/d/{kind[1]}/view"]
    import gdown
    try:
        files = gdown.download_folder(id=kind[1], skip_download=True, quiet=True) or []
    except Exception:
        return []
    vids = [f for f in files if str(getattr(f, "path", "")).lower().endswith(VIDEO_EXT)]
    return [f"https://drive.google.com/file/d/{f.id}/view#{Path(f.path).name}" for f in vids[:limit]]


def _drive_file(url: str) -> Path:
    """Download a Drive video once (whole file: Drive can't serve partial sections)."""
    kind = _drive_id(url)
    if not kind or kind[0] != "file":
        raise RuntimeError(f"not a Drive file link: {url}")
    folder = DRIVE_DIR / kind[1]
    have = [p for p in folder.glob("*") if p.is_file() and not p.name.endswith(".part")] if folder.exists() else []
    if have:
        return have[0]
    folder.mkdir(parents=True, exist_ok=True)
    import gdown
    try:
        path = gdown.download(id=kind[1], output=str(folder) + "/", quiet=True)
    except Exception as e:
        raise RuntimeError(f"Drive download failed (is the link shared with 'anyone with the link'?): {e}") from None
    if not path:
        raise RuntimeError("Drive download failed (private link, or Drive's daily download limit for this file)")
    return Path(path)


def _media_duration(path: Path) -> float:
    import cv2
    cap = cv2.VideoCapture(str(path))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    return float(n / fps) if n > 0 else 0.0


# ---------- yt-dlp sources (Twitch, Kick, YouTube) ----------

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


def _timestamp(i: dict) -> float | None:
    """When the stream/video went out (unix seconds), if the site says."""
    t = i.get("release_timestamp") or i.get("timestamp")
    if t:
        return float(t)
    d = i.get("release_date") or i.get("upload_date")
    if d and re.fullmatch(r"\d{8}", str(d)):
        return dt.datetime.strptime(str(d), "%Y%m%d").replace(tzinfo=dt.timezone.utc).timestamp()
    return None


_DATES = Path(__file__).resolve().parent.parent / "work" / "vod_dates.json"


def published(url: str) -> float | None:
    """Unix time a VOD went out, or None (Drive files, blocked or dead links). Cached in work/."""
    if is_drive(url):
        return None
    key = clean_url(url)
    try:
        cache = json.loads(_DATES.read_text(encoding="utf8"))
    except (OSError, ValueError):
        cache = {}
    if key in cache:
        return cache[key]
    try:
        with yt_dlp.YoutubeDL(_opts(skip_download=True)) as ydl:
            t = _timestamp(ydl.extract_info(key, download=False, process=False) or {})
    except Exception:
        return None  # don't cache failures: a home run may succeed where the cloud was blocked
    cache[key] = t
    _DATES.parent.mkdir(parents=True, exist_ok=True)
    _DATES.write_text(json.dumps(cache, indent=1), encoding="utf8")
    return t


def info(url: str) -> dict:
    if is_drive(url):
        path = _drive_file(url)
        return {"id": "gd_" + _drive_id(url)[1][:16], "title": path.stem, "uploader": "",
                "duration": _media_duration(path), "url": url, "has_chat": False, "timestamp": None}
    with yt_dlp.YoutubeDL(_opts(skip_download=True)) as ydl:
        i = ydl.extract_info(clean_url(url), download=False)
    return {"id": i.get("id"), "title": i.get("title") or "", "uploader": i.get("uploader") or "",
            "duration": i.get("duration") or 0, "url": clean_url(url), "timestamp": _timestamp(i),
            "heatmap": i.get("heatmap"),  # YouTube "most replayed" graph, when the video has one
            # Twitch: one chapter per game played (title = game name); YouTube: the uploader's category.
            "chapters": [{"start": c.get("start_time") or 0, "end": c.get("end_time"), "title": c.get("title") or ""}
                         for c in i.get("chapters") or []],
            "categories": i.get("categories") or [],
            "has_chat": "rechat" in (i.get("subtitles") or {}) or "live_chat" in (i.get("subtitles") or {})}


def audio(url: str, workdir: Path) -> Path:
    """Download the full VOD's audio track (Twitch has an audio-only rendition)."""
    if is_drive(url):  # already have the whole file; extract its audio
        out = workdir / "audio.m4a"
        run([ffmpeg(), "-y", "-v", "error", "-i", str(_drive_file(url)), "-vn", "-ac", "1",
             "-c:a", "aac", "-b:a", "96k", str(out)])
        return out
    out = workdir / "audio.%(ext)s"
    with yt_dlp.YoutubeDL(_opts(format="bestaudio/ba/worst", outtmpl=str(out))) as ydl:
        i = ydl.extract_info(clean_url(url), download=True)
        return Path(ydl.prepare_filename(i))


def chat_times(url: str, workdir: Path, duration: float = 0) -> list[tuple[float, str]]:
    """(seconds, message) pairs from the chat replay, if the site provides one."""
    if is_drive(url):
        return []
    if re.search(r"twitch\.tv/videos/", url):
        # Twitch stopped serving VOD chat replays to anything but its own website (yt-dlp gets
        # nothing, and its web API answers "failed integrity check"). Viewer clips from the
        # official API are used instead (see docs/twitch-app.md).
        return []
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
    if is_drive(url):  # cut it from the downloaded file (re-encode for frame-accurate cuts)
        mp4 = out.with_suffix(".mp4")
        run([ffmpeg(), "-y", "-v", "error", "-ss", f"{start:.2f}", "-i", str(_drive_file(url)),
             "-t", f"{end - start:.2f}", "-vf", "scale='min(1920,iw)':-2", "-c:v", "libx264",
             "-preset", "veryfast", "-crf", "17", "-c:a", "aac", "-b:a", "192k", str(mp4)])
        return mp4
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
