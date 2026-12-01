"""Speech to text with faster-whisper (CPU, int8)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=2)
def _model(name: str):
    from faster_whisper import WhisperModel
    return WhisperModel(name, device="cpu", compute_type="int8")


def segments(audio: Path, model: str = "tiny.en") -> list[dict]:
    """Sentence-level segments for the whole VOD (used to pick moments)."""
    segs, _ = _model(model).transcribe(str(audio), language="en", vad_filter=True, beam_size=1,
                                       condition_on_previous_text=False)
    return [{"start": round(s.start, 1), "end": round(s.end, 1), "text": s.text.strip()} for s in segs]


def words(media: Path, model: str = "small.en") -> list[dict]:
    """Word-level timings for one short clip (used for subtitles)."""
    segs, _ = _model(model).transcribe(str(media), language="en", vad_filter=True, word_timestamps=True,
                                       beam_size=5)
    out = []
    for s in segs:
        for w in s.words or []:
            t = w.word.strip()
            if t:
                out.append({"start": w.start, "end": w.end, "word": t})
    return out
