"""Speech to text with faster-whisper (CPU, int8)."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=2)
def _model(name: str):
    from faster_whisper import WhisperModel
    return WhisperModel(name, device="cpu", compute_type="int8")


CHUNK = 20 * 60  # seconds per piece


def segments(audio: Path, model: str = "tiny.en", duration: float = 0, log=print) -> list[dict]:
    """Sentence-level segments for the whole VOD (used to pick moments).
    Long VODs are transcribed in 20-minute pieces: faster-whisper loads the whole file into memory,
    and a 6-hour stream ran a GitHub runner out of memory."""
    from .tools import ffmpeg, run
    piece = audio.with_name(f"piece_{audio.stem}.wav")
    out: list[dict] = []
    k = 0
    while not duration or k * CHUNK < duration:
        run([ffmpeg(), "-y", "-v", "error", "-ss", str(k * CHUNK), "-t", str(CHUNK), "-i", str(audio),
             "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(piece)])
        if not piece.exists() or piece.stat().st_size < 16000 * 2:  # under 1 s left: done
            break
        segs, _ = _model(model).transcribe(str(piece), language="en", vad_filter=True, beam_size=1,
                                           condition_on_previous_text=False)
        out += [{"start": round(s.start + k * CHUNK, 1), "end": round(s.end + k * CHUNK, 1),
                 "text": s.text.strip()} for s in segs]
        log(f"  transcribed {(k + 1) * CHUNK // 60} min")
        k += 1
    piece.unlink(missing_ok=True)
    return out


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
