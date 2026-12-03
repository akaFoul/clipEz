"""Speech to text with faster-whisper (CPU, int8)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=2)
def _model(name: str):
    from faster_whisper import WhisperModel
    return WhisperModel(name, device="cpu", compute_type="int8")


CHUNK = 20 * 60  # seconds per piece
RATE = 16000     # Whisper's sample rate


def _samples(media: Path, start: float | None = None, length: float | None = None):
    """Decode audio with ffmpeg into what Whisper takes: 16 kHz mono float32.
    We hand Whisper samples instead of a file path because faster-whisper opens files with PyAV and
    passes an argument (metadata_errors) that newer PyAV versions removed."""
    import subprocess

    import numpy as np

    from .tools import ffmpeg
    cmd = [ffmpeg(), "-v", "error"]
    if start is not None:
        cmd += ["-ss", str(start)]
    if length is not None:
        cmd += ["-t", str(length)]
    cmd += ["-i", str(media), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "s16le", "-"]
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({p.returncode}): {p.stderr.decode('utf-8', 'replace')[-1500:]}")
    return np.frombuffer(p.stdout, np.int16).astype(np.float32) / 32768.0


def segments(audio: Path, model: str = "tiny.en", duration: float = 0, log=print) -> list[dict]:
    """Sentence-level segments for the whole VOD (used to pick moments).
    Long VODs are transcribed in 20-minute pieces: faster-whisper loads the whole file into memory,
    and a 6-hour stream ran a GitHub runner out of memory."""
    out: list[dict] = []
    k = 0
    while not duration or k * CHUNK < duration:
        piece = _samples(audio, k * CHUNK, CHUNK)
        if len(piece) < RATE:  # under 1 s left: done
            break
        segs, _ = _model(model).transcribe(piece, language="en", vad_filter=True, beam_size=1,
                                           condition_on_previous_text=False)
        out += [{"start": round(s.start + k * CHUNK, 1), "end": round(s.end + k * CHUNK, 1),
                 "text": s.text.strip()} for s in segs]
        log(f"  transcribed {(k + 1) * CHUNK // 60} min")
        k += 1
    return out


def words(media: Path, model: str = "small.en") -> list[dict]:
    """Word-level timings for one short clip (used for subtitles)."""
    segs, _ = _model(model).transcribe(_samples(media), language="en", vad_filter=True, word_timestamps=True,
                                       beam_size=5)
    out = []
    for s in segs:
        for w in s.words or []:
            t = w.word.strip()
            if t:
                out.append({"start": w.start, "end": w.end, "word": t})
    return out
