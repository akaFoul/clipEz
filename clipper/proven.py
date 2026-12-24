"""Moments that already won in a campaign: the strongest clue there is.

A campaign's page shows its best clips so far (up to nine) with the views they got on YouTube, TikTok,
Instagram and X. Good moments win again and again: in the Jynxzi campaign of December 2026 four different
people got 1.8M, 1.4M, 286k and 98k views with the same minute of a five-hour stream. Viewers' clips on Twitch
only say where to look, and other clippers bend them; these views come from strangers and say what pays.

Where such a clip sits in the stream is found by its sound, the way apps recognise a song: pairs of peaks in
the spectrum survive music and effects put on top, and many equal pairs at the same distance in time mean the
same recording. An hour of stream takes about 6 seconds on GitHub's servers.
"""
from __future__ import annotations

import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from finder import contentrewards

from . import hls
from .tools import ffmpeg, hms, log

MIN_VIEWS = 10_000        # below this a clip isn't paid, so it proves nothing
RATE, FRAME, HOP = 8000, 1024, 256
FPS = RATE / HOP          # moments per second the sound is looked at
BINS = slice(10, 400)     # 80 to 3100 Hz: voices and game sounds, no rumble, no hiss
PEAKS = 30                # strongest peaks kept per second
NEXT, FAR, STEEP = 14, 64, 64  # a peak is paired with this many following ones, at most this far away in time and pitch
MIN_HITS = 14             # equal pairs at one distance that count as a piece of the clip; unrelated sound stays under 8
# What of a clip must be found in the stream to believe it: this part of its marks, and of its length. A game sound or
# a song that both have gave at most 5% and 33% (seen on 123 paid clips and 340 streams); clips really made from the
# stream had 5 to 74% and 43 to 100%, less when music was put on top.
MIN_SHARE, MIN_COVER = 0.05, 0.4
HOURS = 60                # sound listened to per campaign at most


# ---------- recognising a recording ----------

def sound(src) -> np.ndarray:
    """The sound of a file or link: 8 kHz, one channel."""
    slow = ["-rw_timeout", "20000000"] if str(src).startswith("http") else []
    p = subprocess.run([ffmpeg(), "-v", "error", *slow, "-i", str(src), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
                       capture_output=True)
    return np.frombuffer(p.stdout, np.float32)


def marks(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(marks, their times in frames): each mark is two peaks of the spectrum and the time between them."""
    n = (len(x) - FRAME) // HOP + 1
    if n < 4:
        return np.zeros(0, np.uint32), np.zeros(0, np.int32)
    window, times, pitches, strengths = np.hanning(FRAME).astype(np.float32), [], [], []
    for a in range(0, n, 8000):  # in parts, with a little of the neighbours: hours of sound don't fit in memory
        lo, hi = max(a - 8, 0), min(a + 8008, n)
        frames = np.lib.stride_tricks.sliding_window_view(x[lo * HOP:(hi - 1) * HOP + FRAME], FRAME)[::HOP] * window
        s = np.log(np.abs(np.fft.rfft(frames, axis=1)[:, BINS]) + 1e-3).astype(np.float32)
        top = cv2.dilate(s, np.ones((17, 25), np.uint8))
        t, f = np.nonzero((s == top) & (s > s.mean(1, keepdims=True) + 0.6))
        keep = (t + lo >= a) & (t + lo < a + 8000)
        times.append(t[keep] + lo)
        pitches.append(f[keep])
        strengths.append(s[t[keep], f[keep]])
    t, f, v = map(np.concatenate, (times, pitches, strengths))
    order = np.lexsort((-v, (t / FPS).astype(int)))  # second by second, strongest first
    second = (t[order] / FPS).astype(int)
    place = np.arange(len(t)) - np.searchsorted(second, second)
    keep = np.sort(order[place < PEAKS])
    t, f = t[keep], f[keep]
    order = np.lexsort((f, t))
    t, f = t[order], f[order]
    out, at = [], []
    for d in range(1, NEXT + 1):
        dt, df = t[d:] - t[:-d], f[d:] - f[:-d]
        ok = (dt >= 2) & (dt < FAR) & (np.abs(df) < STEEP)
        out.append((f[:-d][ok].astype(np.uint32) << 13) | ((df[ok] + STEEP).astype(np.uint32) << 6) | dt[ok].astype(np.uint32))
        at.append(t[:-d][ok])
    return np.concatenate(out), np.concatenate(at).astype(np.int32)


def places(stream: tuple[np.ndarray, np.ndarray], clip: tuple[np.ndarray, np.ndarray]) -> list[tuple[int, float, float, float]]:
    """Where the clip's sound is in the stream, surest first: [(equal marks, start s, end s, start s in the
    clip)]. More than one when the clip was put together from pieces. `stream`: its marks sorted by mark."""
    (sh, st), (ch, ct) = stream, clip
    lo, hi = np.searchsorted(sh, ch, "left"), np.searchsorted(sh, ch, "right")
    ok = (hi > lo) & (hi - lo <= 400)  # marks found everywhere (a hum, a menu sound) say nothing
    lo, n, ct = lo[ok], (hi - lo)[ok], ct[ok]
    if not len(lo):
        return []
    mine = np.repeat(ct, n)
    shift = st[np.repeat(lo - np.cumsum(n) + n, n) + np.arange(n.sum())] - mine
    out = []
    for _ in range(5):
        if not len(shift):
            break
        group, count = np.unique(shift // 3, return_counts=True)
        near = np.abs(shift // 3 - group[count.argmax()]) <= 1
        if near.sum() < MIN_HITS:
            break
        at = float(np.median(shift[near]))
        a, b = np.percentile(np.unique(mine[near]), [2, 98])
        out.append((int(near.sum()), round((a + at) / FPS, 1), round((b + at) / FPS, 1), round(a / FPS, 1)))
        shift, mine = shift[~near], mine[~near]
    return out


# ---------- a campaign's best clips in its streams ----------

def _covered(parts: list[tuple[float, float]]) -> float:
    """Seconds covered by these stretches, where they overlap only once."""
    total, end = 0.0, float("-inf")
    for a, b in sorted(parts):
        total += max(b - max(a, end), 0)
        end = max(end, b)
    return total


def _hours(streams: list[dict]) -> list[tuple[str, float, float]]:
    """The allowed parts of the streams in pieces of an hour, the first HOURS of them."""
    out = []
    for s in streams:
        end = min(s["end"] or s["v"]["duration"], s["v"]["duration"])
        a = s["start"]
        while end - a > 5:
            out.append((s["url"], a, min(a + 3600, end)))
            a += 3600
    if len(out) > HOURS:
        log(f"  listening to the first {HOURS} of {len(out)} hours only")
    return out[:HOURS]


def moments(cid: str | None, streams: list[dict], work: Path) -> dict[str, list[dict]]:
    """Where the campaign's best clips so far sit in its streams: {stream url: [{"t", "end", "views", "by",
    "title", "platform"}]}, most viewed first. Empty for a new campaign. This is a bonus: trouble with it
    never stops a run."""
    if not cid:
        return {}
    try:
        clips = [c for c in contentrewards.top_clips(cid) if c["views"] >= MIN_VIEWS]
    except Exception as e:
        log(f"  the campaign's best clips can't be read: {type(e).__name__}")
        return {}
    if not clips:
        log("  no clip of this campaign has earned money yet")
        return {}
    with ThreadPoolExecutor(4) as ex:
        clips = [{**c, "marks": m} for c, m in zip(clips, ex.map(lambda c: marks(sound(c["video"])), clips)) if len(m[0])]
    created = {s["url"]: s["v"]["created"] for s in streams}

    def listen(part):
        url, a, b = part
        try:
            f, at = hls.piece(url, a, b, work / f"sound_{url.rsplit('/', 1)[-1]}_{int(a)}", height=hls.AUDIO)
            h, t = marks(sound(f))
            f.unlink(missing_ok=True)
        except Exception as e:
            log(f"  no sound of {hms(a)}-{hms(b)}: {str(e)[:100]}")
            return []
        order = np.argsort(h, kind="stable")
        return [(k, n, url, at + x, at + y, z) for k, c in enumerate(clips)
                for n, x, y, z in places((h[order], t[order]), c["marks"])]
    with ThreadPoolExecutor(3) as ex:
        hits = [h for part in ex.map(listen, _hours(streams)) for h in part]
    out: dict[str, list[dict]] = {}
    for k, c in enumerate(clips):
        mine = sorted((h[1:] for h in hits if h[0] == k), reverse=True)
        if not mine:
            continue
        total, url, a, b, z = mine[0]
        parts = [(z, z + b - a)]
        for n, u, x, y, z in mine[1:]:  # the other pieces of a clip that was put together, or cut in two by the hour
            if u == url and max(b, y) - min(a, x) <= 90:
                total, a, b = total + n, min(a, x), max(b, y)
                parts.append((z, z + y - x))
        length = c["marks"][1].max() / FPS
        if total < MIN_SHARE * len(c["marks"][0]) or _covered(parts) < MIN_COVER * length:
            continue
        if c.get("posted") and c["posted"] < created[url] + a:  # posted before it happened: a song or a sound both have
            continue
        out.setdefault(url, []).append({"t": round(a, 1), "end": round(b, 1), **{x: c[x] for x in ("views", "by", "title", "platform")}})
    views = ", ".join(f"{c['views']:,}" for c in clips)
    log(f"  {len(clips)} clips of this campaign already earned money ({views} views); "
        f"{sum(map(len, out.values()))} of them are from these streams")
    return out
