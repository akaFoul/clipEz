"""Fast, exact pieces of a Twitch VOD.

yt-dlp cuts a section by streaming it through ffmpeg and re-encoding it: 75 seconds of 1080p took 164
seconds on GitHub's servers. Twitch stores a VOD as small files of about 10 seconds, with their exact
lengths in a playlist. Downloading only the files that cover the wanted seconds and joining them takes
a few seconds, loses no quality, and tells us exactly which second of the VOD the piece starts at.
"""
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from urllib.parse import urljoin

import requests
import yt_dlp

from . import source
from .tools import ffmpeg, run

AUDIO = 0  # height to ask for when only the sound is needed


def supported(url: str) -> bool:
    return bool(re.search(r"twitch\.tv/videos/\d+", url or ""))


@lru_cache(maxsize=32)
def _formats(url: str) -> tuple[dict, ...]:
    """The VOD's qualities: ({"height", "fps", "tbr", "url"}, ...); height 0 = sound only."""
    with yt_dlp.YoutubeDL(source._opts(skip_download=True)) as ydl:
        i = ydl.extract_info(source.clean_url(url), download=False)
    out = []
    for f in i.get("formats") or []:
        if "m3u8" not in (f.get("protocol") or ""):
            continue
        sound_only = f.get("vcodec") == "none" or "audio" in (f.get("format_id") or "").lower()
        out.append({"height": 0 if sound_only else int(f.get("height") or 0), "fps": f.get("fps") or 30,
                    "tbr": f.get("tbr") or 0, "url": f["url"]})
    if not out:
        raise RuntimeError("this VOD has no downloadable qualities (deleted or subscribers only)")
    return tuple(out)


def _choose(formats: tuple[dict, ...], height: int) -> dict:
    """The best quality up to `height`; AUDIO: sound only, else the smallest video."""
    video = [f for f in formats if f["height"]]
    if height == AUDIO:
        sound = [f for f in formats if not f["height"]]
        return sound[0] if sound else min(video, key=lambda f: f["height"])
    fits = [f for f in video if f["height"] <= height] or video
    return max(fits, key=lambda f: (f["height"], f["tbr"]))


def _get(url: str, tries: int = 4) -> bytes:
    for k in range(tries):
        try:
            r = requests.get(url, timeout=30)
            if r.ok:
                return r.content
            err = f"HTTP {r.status_code}"
        except requests.RequestException as e:
            err = type(e).__name__
        time.sleep(1 + 2 * k)
    raise RuntimeError(f"Twitch segment download failed ({err})")


@lru_cache(maxsize=64)
def _playlist(playlist_url: str) -> tuple[tuple[tuple[float, float, str], ...], str | None]:
    """((start s, length s, file url), ...) and the header file's url when the VOD needs one."""
    segs, at, length, init = [], 0.0, None, None
    for line in _get(playlist_url).decode("utf-8", "replace").splitlines():
        line = line.strip()
        if line.startswith("#EXTINF:"):
            length = float(line[8:].split(",")[0])
        elif line.startswith("#EXT-X-MAP:"):
            m = re.search(r'URI="([^"]+)"', line)
            init = urljoin(playlist_url, m.group(1)) if m else None
        elif line and not line.startswith("#") and length is not None:
            segs.append((at, length, urljoin(playlist_url, line)))
            at += length
            length = None
    if not segs:
        raise RuntimeError("empty Twitch playlist")
    return tuple(segs), init


def piece(url: str, start: float, end: float, out: Path, height: int = 1080) -> tuple[Path, float]:
    """Seconds [start, end] of a Twitch VOD, a little wider (whole files are joined). Returns the file
    (.mp4, or .m4a for height=AUDIO) and the VOD second it starts at."""
    segs, init = _playlist(_choose(_formats(source.clean_url(url)), height)["url"])
    want = [s for s in segs if s[0] < end and s[0] + s[1] > start]
    if not want:
        raise RuntimeError(f"no footage at {start:.0f}-{end:.0f} s")
    with ThreadPoolExecutor(8) as ex:
        parts = list(ex.map(_get, ([init] if init else []) + [s[2] for s in want]))
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_suffix(".part.mp4" if init else ".part.ts")
    raw.write_bytes(b"".join(parts))
    final = out.with_suffix(".m4a" if height == AUDIO else ".mp4")
    maps = ["-map", "0:a:0"] if height == AUDIO else ["-map", "0:v:0", "-map", "0:a:0?"]
    try:
        run([ffmpeg(), "-y", "-v", "error", "-i", str(raw), *maps, "-c", "copy",
             "-avoid_negative_ts", "make_zero", "-movflags", "+faststart", str(final)])
    finally:
        raw.unlink(missing_ok=True)
    return final, want[0][0]
