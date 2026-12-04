"""Hype signals per second: audio loudness and chat activity."""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np

from .tools import ffmpeg

SR = 8000  # plenty for loudness
HYPE_WORDS = ("lul", "kekw", "omegalul", "lmao", "lmfao", "lol", "😂", "🤣", "💀", "pog", "w ", "clip",
              "no way", "holy", "wtf", "bro", "?!", "!!!", "insane", "crazy")


def loudness(audio: Path) -> np.ndarray:
    """Per-second RMS loudness in dB, streamed so long VODs stay cheap on memory."""
    cmd = [ffmpeg(), "-v", "error", "-i", str(audio), "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    out = []
    while True:
        buf = p.stdout.read(SR * 2 * 60)  # 60 s at a time
        if not buf:
            break
        x = np.frombuffer(buf, dtype=np.int16).astype(np.float32)
        n = len(x) // SR
        if n:
            sec = x[: n * SR].reshape(n, SR)
            out.append(20 * np.log10(np.sqrt((sec ** 2).mean(axis=1)) + 1e-6))
    p.wait()
    return np.concatenate(out) if out else np.zeros(0)


def chat_rate(msgs: list[tuple[float, str]], seconds: int) -> np.ndarray:
    """Messages per second, with hype words counting double."""
    r = np.zeros(max(seconds, 1), dtype=np.float32)
    for t, text in msgs:
        i = int(t)
        if 0 <= i < len(r):
            r[i] += 2.0 if any(w in (text or "").lower() for w in HYPE_WORDS) else 1.0
    return r


def _z(x: np.ndarray, win: int) -> np.ndarray:
    if len(x) == 0:
        return x
    k = np.ones(win) / win
    # Pad with the edge values: zero padding made the first/last seconds look like huge spikes
    # (loudness is negative dB, so the zeros pulled the average up).
    s = np.convolve(np.pad(x, (win // 2, win - 1 - win // 2), mode="edge"), k, mode="valid")
    sd = s.std() or 1.0
    return (s - s.mean()) / sd


def replay_curve(heatmap: list[dict] | None, seconds: int) -> np.ndarray | None:
    """YouTube's "most replayed" graph (yt-dlp `heatmap`: start_time, end_time, value 0-1) per second."""
    if not heatmap or seconds <= 0:
        return None
    r = np.zeros(seconds, dtype=np.float32)
    for h in heatmap:
        a, b = int(h.get("start_time") or 0), int(h.get("end_time") or 0)
        if a < 0.03 * seconds:  # everyone watches the start: that bar is always "most replayed"
            continue
        r[max(a, 0):min(max(b, a + 1), seconds)] = float(h.get("value") or 0)
    return r if r.any() else None


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def _near_max(x: np.ndarray, half: int) -> np.ndarray:
    """Highest value within +-half seconds of each second."""
    if len(x) == 0:
        return x
    p = np.pad(x, half, mode="edge")
    return np.lib.stride_tricks.sliding_window_view(p, 2 * half + 1).max(axis=1)


# A signal "fires" at a second when its z-score is this high within +-5 s. High on purpose: with an
# 11-second window, a lower bar fires on noise about half the time.
AGREE_Z = 2.5


def peaks(loud: np.ndarray, chat: np.ndarray | None, top: int = 25, gap: int = 90,
          replay: np.ndarray | None = None, clips: np.ndarray | None = None,
          audience_weight: float = 0.5, motion: np.ndarray | None = None) -> list[dict]:
    """Top moments by combined loudness / chat / most-replayed / viewer-clips / on-screen motion z-score,
    at least `gap` seconds apart. `audience_weight` is how much the audience signals (chat, replays,
    viewer clips) count against loudness: higher for big streamers, whose audience signals are reliable.
    Moments where several signals fire together get a bonus: loud alone may be music or an ad, chat
    alone may be spam, loud + chat + viewer clips together is a real moment."""
    n = len(loud)
    lz = _z(loud, 5)
    score = lz.copy()
    cz = rz = kz = mz = None
    if clips is not None and clips.any():
        # Viewers clipped this part themselves: the audience pointing at the moment.
        kz = _z(_fit(clips, n), 3)
        score = (1 - audience_weight) * score + audience_weight * kz
    if chat is not None and chat.sum() > 20:
        # Chat reacts a few seconds after the moment: shift it back.
        shifted = np.roll(chat[:n] if len(chat) >= n else np.pad(chat, (0, n - len(chat))), -6)
        cz = _z(shifted, 10)
        score = 0.45 * score + 0.55 * cz
    if replay is not None:
        # Viewers rewatched this part: the strongest sign that it's worth clipping. The graph is
        # coarse (100 bars per video), so loudness/chat still pick the exact second inside a bar.
        rz = _z(replay[:n] if len(replay) >= n else np.pad(replay, (0, n - len(replay))), 1)
        score = 0.55 * score + 0.45 * rz
    if motion is not None and len(motion) and motion.any():
        # On-screen action (scene changes, death/kill screens, sudden movement): a small nudge only,
        # since gameplay moves all the time; it mostly helps quiet streamers' plays surface.
        mz = _z(_fit(motion, n), 3)
        score = 0.85 * score + 0.15 * mz
    fired = [_near_max(x, 5) >= AGREE_Z for x in (lz, cz, rz, kz, mz) if x is not None]
    agree = np.sum(fired, axis=0) if fired else np.zeros(n)
    score = score + 0.25 * np.maximum(agree - 1, 0)
    order = np.argsort(score)[::-1]
    chosen: list[int] = []
    for i in order:
        if len(chosen) >= top:
            break
        if all(abs(int(i) - c) >= gap for c in chosen):
            chosen.append(int(i))
    return [{"t": c, "score": round(float(score[c]), 2),
             "loud_z": round(float(lz[c]), 2),
             "chat_z": round(float(cz[c]), 2) if cz is not None else None,
             "replay_z": round(float(rz[c]), 2) if rz is not None else None,
             "clips_z": round(float(kz[c]), 2) if kz is not None else None,
             "motion_z": round(float(mz[c]), 2) if mz is not None else None,
             "agree": int(agree[c])} for c in sorted(chosen)]


def curves(loud: np.ndarray, chat=None, replay=None, clips=None, motion=None) -> dict[str, np.ndarray]:
    """Each available signal as a z-score curve the length of the VOD (for the run chart)."""
    n = len(loud)
    out = {"loudness": _z(loud, 5)}
    for name, x, win in (("chat", chat, 10), ("viewer clips", clips, 3), ("most replayed", replay, 1),
                         ("motion", motion, 3)):
        if x is not None and len(x) and np.asarray(x).any():
            out[name] = _z(_fit(np.asarray(x, dtype=np.float32), n), win)
    return out
