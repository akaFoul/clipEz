"""Speech to text with faster-whisper.

On a PC with a working NVIDIA GPU (the home runner's RTX 3060) it runs large-v3-turbo in float16,
which is both more accurate and faster than the small CPU models. Everywhere else (GitHub's servers)
it runs base.en / small.en on the CPU in int8. Model "auto" picks for you; a named model is used as is.
"""
from __future__ import annotations

import os
import sys
from functools import lru_cache
from pathlib import Path

CHUNK = 20 * 60  # seconds per piece
RATE = 16000     # Whisper's sample rate
GPU_MODEL = "large-v3-turbo"
CPU_MODELS = {"scan": "base.en", "subtitle": "small.en"}
_state = {"cpu_only": os.environ.get("CLIPPER_DEVICE", "").lower() == "cpu"}


def _cuda_dlls() -> None:
    """On Windows, CUDA's cuBLAS/cuDNN come from the nvidia-* pip packages (requirements-gpu.txt);
    put their DLL folders where CTranslate2 looks for them."""
    if sys.platform != "win32":
        return
    try:
        import nvidia
    except ImportError:
        return
    for base in getattr(nvidia, "__path__", []):
        for bin_dir in Path(base).glob("*/bin"):
            os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")
            try:
                os.add_dll_directory(str(bin_dir))
            except OSError:
                pass


@lru_cache(maxsize=1)
def device() -> str:
    """"cuda" when a GPU really works (a tiny test transcription succeeds), else "cpu"."""
    if _state["cpu_only"]:
        return "cpu"
    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() < 1:
            return "cpu"
        _cuda_dlls()
        import numpy as np
        from faster_whisper import WhisperModel
        test = WhisperModel("tiny.en", device="cuda", compute_type="float16")
        list(test.transcribe(np.zeros(RATE * 2, np.float32), language="en")[0])
        del test
        return "cuda"
    except Exception as e:  # missing CUDA libraries, old driver, ...: CPU still works
        print(f"GPU not usable for Whisper ({str(e)[:200]}); using the CPU", flush=True)
        return "cpu"


def _dev() -> str:
    return "cpu" if _state["cpu_only"] else device()


def resolve(model: str, kind: str) -> str:
    """The real model name for "auto" (kind: "scan" or "subtitle")."""
    if model != "auto":
        return model
    return GPU_MODEL if _dev() == "cuda" else CPU_MODELS[kind]


def describe(model: str, kind: str) -> str:
    return f"{resolve(model, kind)} on {'GPU' if _dev() == 'cuda' else 'CPU'}"


@lru_cache(maxsize=4)
def _model(name: str, dev: str):
    from faster_whisper import WhisperModel
    if dev == "cuda":
        return WhisperModel(name, device="cuda", compute_type="float16")
    return WhisperModel(name, device="cpu", compute_type="int8")


def _to_cpu(e: Exception, log=print) -> None:
    """A GPU error mid-run (out of memory, driver hiccup): finish the run on the CPU."""
    log(f"GPU transcription failed ({str(e)[:160]}); switching to the CPU")
    _state["cpu_only"] = True
    _model.cache_clear()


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


def _scan_piece(piece, model: str) -> list:
    name, dev = resolve(model, "scan"), _dev()
    m = _model(name, dev)
    if dev == "cuda":
        try:  # batched decoding keeps the GPU busy: several times faster on long audio
            from faster_whisper import BatchedInferencePipeline
            segs, _ = BatchedInferencePipeline(model=m).transcribe(
                piece, language="en", vad_filter=True, beam_size=1, batch_size=8,
                condition_on_previous_text=False)
            return list(segs)
        except ImportError:
            pass
    segs, _ = m.transcribe(piece, language="en", vad_filter=True, beam_size=1,
                           condition_on_previous_text=False)
    return list(segs)


def segments(audio: Path, model: str = "auto", duration: float = 0, log=print, begin: float = 0.0) -> list[dict]:
    """Sentence-level segments for the VOD (used to pick moments): `duration` seconds from `begin`
    (the whole VOD by default; a campaign's part of it otherwise), times in VOD seconds.
    Long VODs are transcribed in 20-minute pieces: faster-whisper loads the whole file into memory,
    and a 6-hour stream ran a GitHub runner out of memory."""
    out: list[dict] = []
    k = 0
    while not duration or k * CHUNK < duration:
        size = min(CHUNK, duration - k * CHUNK) if duration else CHUNK
        piece = _samples(audio, begin + k * CHUNK, size)
        if len(piece) < RATE:  # under 1 s left: done
            break
        try:
            segs = _scan_piece(piece, model)
        except Exception as e:
            if _dev() != "cuda":
                raise
            _to_cpu(e, log)
            segs = _scan_piece(piece, model)
        off = begin + k * CHUNK
        out += [{"start": round(s.start + off, 1), "end": round(s.end + off, 1),
                 "text": s.text.strip()} for s in segs]
        log(f"  transcribed {int(k * CHUNK + size) // 60} min")
        k += 1
    return out


def _word_list(media: Path, model: str, hint: str = "", **settings) -> list[dict]:
    # hotwords: names from the stream title / viewer clip titles, so Whisper spells them right.
    segs, _ = _model(resolve(model, "subtitle"), _dev()).transcribe(_samples(media), **{
        "language": "en", "vad_filter": True, "word_timestamps": True, "beam_size": 5, "hotwords": hint or None, **settings})
    out = []
    for s in segs:
        for w in s.words or []:
            t = w.word.strip()
            if t:
                out.append({"start": round(float(w.start), 2), "end": round(float(w.end), 2), "word": t})
    return out


def words(media: Path, model: str = "auto", hint: str = "") -> list[dict]:
    """Word-level timings for one short clip (used for subtitles). `hint`: names to expect."""
    settings = [{}, {"vad_filter": False}, {"vad_filter": False, "beam_size": 1, "hotwords": None}]
    while True:
        try:
            return _word_list(media, model, hint, **settings[0])
        except IndexError:  # faster-whisper trips over some clips with hardly any speech; other settings get through
            settings.pop(0)
            if not settings:
                raise
        except Exception as e:
            if _dev() != "cuda":
                raise
            _to_cpu(e)
