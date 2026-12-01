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
    s = np.convolve(x, k, mode="same")
    sd = s.std() or 1.0
    return (s - s.mean()) / sd


def peaks(loud: np.ndarray, chat: np.ndarray | None, top: int = 25, gap: int = 90) -> list[dict]:
    """Top moments by combined loudness/chat z-score, at least `gap` seconds apart."""
    n = len(loud)
    score = _z(loud, 5)
    cz = None
    if chat is not None and chat.sum() > 20:
        # Chat reacts a few seconds after the moment: shift it back.
        shifted = np.roll(chat[:n] if len(chat) >= n else np.pad(chat, (0, n - len(chat))), -6)
        cz = _z(shifted, 10)
        score = 0.45 * score + 0.55 * cz
    order = np.argsort(score)[::-1]
    chosen: list[int] = []
    for i in order:
        if len(chosen) >= top:
            break
        if all(abs(int(i) - c) >= gap for c in chosen):
            chosen.append(int(i))
    return [{"t": c, "score": round(float(score[c]), 2),
             "loud_z": round(float(_z(loud, 5)[c]), 2),
             "chat_z": round(float(cz[c]), 2) if cz is not None else None} for c in sorted(chosen)]
