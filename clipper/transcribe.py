"""Speech to text with faster-whisper.

On a PC with a working NVIDIA GPU (the home runner's RTX 3060) it runs large-v3-turbo in float16,
which is both more accurate and faster than the small CPU models. Everywhere else (GitHub's servers)
it runs base.en / small.en on the CPU in int8. Model "auto" picks for you; a named model is used as is.
"""
from __future__ import annotations

import os
import re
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


def said(media: Path, at: float = 0.0, model: str = "auto") -> list[dict]:
    """Everything said in an hour or two of sound, as short lines [{"start", "end", "text"}] with `at` added to
    their times. Several pieces are decoded together, which makes it very fast: two hours take a minute and a
    half on GitHub's servers with base.en."""
    from faster_whisper import BatchedInferencePipeline
    def go():
        name, dev = resolve(model, "scan"), _dev()
        segs, _ = BatchedInferencePipeline(model=_model(name, dev)).transcribe(
            sound, language="en", vad_filter=True, beam_size=1, batch_size=8, condition_on_previous_text=False,
            without_timestamps=False)
        return [{"start": round(at + s.start, 1), "end": round(at + s.end, 1), "text": s.text.strip()} for s in segs if s.text.strip()]
    sound = _samples(media)
    try:
        return go()
    except Exception as e:
        if _dev() != "cuda":
            raise
        _to_cpu(e)
        return go()


def _word_list(media: Path, model: str, hint: str = "", silence: float = 0, part: tuple[float, float] | None = None,
               **settings) -> list[dict]:
    """`silence`: seconds of it to put behind the sound."""
    at = part[0] if part else 0.0
    sound = _samples(media, at, part[1] - at) if part else _samples(media)
    if silence:
        import numpy as np
        sound = np.concatenate([sound, np.zeros(int(silence * RATE), sound.dtype)])
    # hotwords: the text it has "written" before, with the names in it, so Whisper spells them right.
    segs, _ = _model(resolve(model, "subtitle"), _dev()).transcribe(sound, **{
        "language": "en", "vad_filter": True, "word_timestamps": True, "beam_size": 5, "hotwords": hint or None, **settings})
    out = []
    for s in segs:
        for w in s.words or []:
            t = w.word.strip()
            if t:
                out.append({"start": round(at + float(w.start), 2), "end": round(at + float(w.end), 2), "word": t,
                            "p": round(float(w.probability), 2)})  # how sure it is
    return out


def _stuck(ws: list[dict]) -> bool:
    """Whisper got caught in a loop: the same one to four words again and again, faster than anybody talks or without
    end, in place of what was really said ("chill, chill" became 90 of them in 3 seconds)."""
    said = [re.sub(r"\W", "", w["word"].lower()) for w in ws]
    for n in (1, 2, 3, 4):
        run = 0
        for i in range(n, len(ws)):
            run = run + 1 if said[i] == said[i - n] else 0
            if run >= 8 and (run >= 30 or ws[i]["end"] - ws[i - run]["start"] < 0.12 * (run + 1)):
                return True
    return False


def words(media: Path, model: str = "auto", hint: str = "", fresh: bool = False,
          part: tuple[float, float] | None = None) -> list[dict]:
    """Word-level timings for one short clip (used for subtitles). `hint`: names to expect. `fresh`: every half minute is
    heard by itself, without a look at the text before it. `part`: only from this second to that one."""
    # faster-whisper trips where almost no sound is left for its last look (about 1 in 200 pieces, also with the other
    # settings): a second of silence behind it helps. The other settings are for when it is caught in a loop.
    again = {"vad_filter": False, "condition_on_previous_text": False, "no_repeat_ngram_size": 4}
    begin = {"condition_on_previous_text": False} if fresh else {}
    only = {"part": part} if part else {}
    tries, got, error = [begin, again, {**again, "beam_size": 1, "hotwords": None}], None, None
    while tries:
        now = tries.pop(0)
        try:
            got = _word_list(media, model, hint, **now, **only)
        except IndexError as e:
            error = e
            if not now.get("silence"):
                tries.insert(0, {**now, "silence": 1.0})
        except Exception as e:
            if _dev() != "cuda":
                raise
            _to_cpu(e)
            tries.insert(0, now)
        else:
            if not _stuck(got):
                return got
    if got is None:
        raise error
    return got
