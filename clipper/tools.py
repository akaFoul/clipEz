"""Shared helpers: ffmpeg location, subprocess, time formatting."""
from __future__ import annotations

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


def run(cmd: list[str], cwd: str | None = None) -> None:
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({p.returncode}): {p.stderr[-1500:]}")


def hms(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"
