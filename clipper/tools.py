"""Shared helpers: ffmpeg location, subprocess, time formatting."""
from __future__ import annotations

import datetime as dt
import os
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:  # pip-installed static build (handy on Windows)
        import imageio_ffmpeg
        src = Path(imageio_ffmpeg.get_ffmpeg_exe())
    except ImportError:
        raise RuntimeError("ffmpeg not found: install it or `pip install imageio-ffmpeg`")
    # yt-dlp only recognises a binary literally named ffmpeg(.exe), so keep a renamed copy.
    dst = Path(__file__).resolve().parent.parent / ".bin" / ("ffmpeg" + src.suffix)
    if not dst.exists():
        dst.parent.mkdir(exist_ok=True)
        shutil.copy2(src, dst)
    # yt-dlp's partial-download check only looks on PATH.
    os.environ["PATH"] = str(dst.parent) + os.pathsep + os.environ.get("PATH", "")
    return str(dst)


@lru_cache(maxsize=1)
def nvenc() -> bool:
    """True when this ffmpeg can encode H.264 on an NVIDIA GPU (the home PC's RTX 3060).
    Tested with a real tiny encode, because a build can list h264_nvenc without a usable GPU.
    CLIPPER_NVENC=0 turns it off."""
    if os.environ.get("CLIPPER_NVENC", "1") == "0":
        return False
    p = subprocess.run([ffmpeg(), "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=256x256:d=0.2",
                        "-c:v", "h264_nvenc", "-f", "null", "-"], capture_output=True)
    return p.returncode == 0


def h264(quality: int, speed: str = "medium") -> list[str]:
    """ffmpeg video-encoder arguments: NVENC on the GPU when it works, else libx264 on the CPU.
    `quality` is x264's CRF scale (lower = better); NVENC's CQ is matched to it."""
    if nvenc():
        preset = {"veryfast": "p3", "medium": "p5"}.get(speed, "p5")
        return ["-c:v", "h264_nvenc", "-preset", preset, "-tune", "hq", "-rc", "vbr",
                "-cq", str(quality + 2), "-b:v", "0", "-pix_fmt", "yuv420p"]
    return ["-c:v", "libx264", "-preset", speed, "-crf", str(quality), "-pix_fmt", "yuv420p"]


def run(cmd: list[str], cwd: str | None = None) -> None:
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({p.returncode}): {p.stderr[-1500:]}")


def hms(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def short(text, n: int) -> str:
    """At most n characters of a text, ending on a whole word."""
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[:n - 1].rsplit(" ", 1)[0].rstrip(" ,;:.-") + "…"


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)
