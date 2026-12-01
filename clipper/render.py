"""Turn a 16:9 stream section into a 1080x1920 clip with burned-in subtitles.

Layouts (picked automatically from face detection on sampled frames):
- split:  small face cam found -> face cam on top (1080x640), gameplay below (1080x1280)
- crop:   big face (just-chatting / IRL) -> 9:16 crop that follows the face
- fit:    no face -> full frame centred on a blurred copy of itself
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .tools import ffmpeg, run

W, H = 1080, 1920
TOP_H = 640  # face cam band in split layout
FONT = "DejaVu Sans"


# ---------- layout ----------

def _faces(video: Path, samples: int = 12) -> tuple[list[tuple[int, int, int, int]], int, int]:
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    det = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    found = []
    for k in range(samples):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(n * (k + 0.5) / samples))
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        fs = det.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(max(24, fh // 40),) * 2)
        if len(fs):
            found.append(tuple(int(v) for v in max(fs, key=lambda f: f[2] * f[3])))
    cap.release()
    return found, fw, fh


def layout(video: Path) -> dict:
    faces, fw, fh = _faces(video)
    if not fw or not fh:
        raise RuntimeError("could not read video")
    if len(faces) < 4:
        return {"kind": "fit", "fw": fw, "fh": fh}
    arr = np.array(faces)
    x, y, w, h = (int(v) for v in np.median(arr, axis=0))
    cx = x + w / 2
    if w > fw * 0.12:  # face fills a lot of the frame: camera-only content
        cw = int(fh * W / H) // 2 * 2
        left = int(min(max(cx - cw / 2, 0), fw - cw))
        return {"kind": "crop", "fw": fw, "fh": fh, "crop": (cw, fh, left, 0)}
    # Small face = face cam overlay. Box it generously, at the top band's aspect.
    bw = int(min(fw, w * 2.7)) // 2 * 2
    bh = int(min(fh, bw * TOP_H / W)) // 2 * 2
    bx = int(min(max(cx - bw / 2, 0), fw - bw))
    by = int(min(max(y + h / 2 - bh * 0.45, 0), fh - bh))
    gw = int(fh * W / (H - TOP_H)) // 2 * 2  # gameplay crop for the 1080x1280 band
    gw = min(gw, fw)
    gx = (fw - gw) // 2
    return {"kind": "split", "fw": fw, "fh": fh, "cam": (bw, bh, bx, by), "game": (gw, fh, gx, 0)}


def _filter(lay: dict) -> tuple[str, int]:
    """ffmpeg filtergraph producing [base]; returns (graph, subtitle_y)."""
    if lay["kind"] == "split":
        bw, bh, bx, by = lay["cam"]
        gw, gh, gx, gy = lay["game"]
        g = (f"[0:v]crop={bw}:{bh}:{bx}:{by},scale={W}:{TOP_H}:force_original_aspect_ratio=increase,"
             f"crop={W}:{TOP_H}[top];"
             f"[0:v]crop={gw}:{gh}:{gx}:{gy},scale={W}:{H - TOP_H}:force_original_aspect_ratio=increase,"
             f"crop={W}:{H - TOP_H}[bot];[top][bot]vstack=inputs=2[base]")
        return g, TOP_H + 260
    if lay["kind"] == "crop":
        cw, ch, cx, cy = lay["crop"]
        return f"[0:v]crop={cw}:{ch}:{cx}:{cy},scale={W}:{H}[base]", 1380
    return (f"[0:v]split=2[a][b];[a]scale={W}:{H}:force_original_aspect_ratio=increase,crop={W}:{H},"
            f"boxblur=30:3,eq=brightness=-0.12[bg];[b]scale={W}:-2[fg];"
            f"[bg][fg]overlay=(W-w)/2:(H-h)/2[base]"), 1450


# ---------- subtitles ----------

def _ts(t: float) -> str:
    t = max(t, 0)
    return f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{t % 60:05.2f}"


def _esc(s: str) -> str:
    return s.replace("\\", "").replace("{", "(").replace("}", ")")


def write_ass(words: list[dict], hook: str, sub_y: int, path: Path) -> None:
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,{FONT},86,&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,7,2,5,60,60,0,1
Style: Hook,{FONT},64,&H00000000,&H00000000,&H00FFFFFF,&H00FFFFFF,-1,0,0,0,100,100,0,0,3,18,0,8,70,70,90,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    if hook:
        ev.append(f"Dialogue: 1,{_ts(0)},{_ts(3.2)},Hook,,0,0,0,,{{\\fad(0,250)}}{_esc(hook.upper())}")
    # Group words into short chunks (max 3 words / 16 chars); highlight the word being said.
    chunks, cur = [], []
    for w in words:
        if cur and (len(cur) >= 3 or len(" ".join(x["word"] for x in cur + [w])) > 16
                    or w["start"] - cur[-1]["end"] > 0.6):
            chunks.append(cur)
            cur = []
        cur.append(w)
    if cur:
        chunks.append(cur)
    for ch in chunks:
        for i, w in enumerate(ch):
            end = ch[i + 1]["start"] if i + 1 < len(ch) else w["end"] + 0.15
            text = " ".join(
                ("{\\c&H00E5FF&\\fscx108\\fscy108}" + _esc(x["word"].upper()) + "{\\r}") if j == i
                else _esc(x["word"].upper()) for j, x in enumerate(ch))
            ev.append(f"Dialogue: 0,{_ts(w['start'])},{_ts(end)},Sub,,0,0,0,,{{\\pos({W // 2},{sub_y})}}{text}")
    path.write_text(head + "\n".join(ev) + "\n", encoding="utf8")


# ---------- render ----------

def render(src: Path, words: list[dict], hook: str, out: Path) -> dict:
    lay = layout(src)
    graph, sub_y = _filter(lay)
    ass = out.with_suffix(".ass")
    write_ass(words, hook, sub_y, ass)
    # Run from the clip's folder so the ass= path needs no Windows drive-letter escaping.
    graph += f";[base]ass={ass.name}[v]"
    run([ffmpeg(), "-y", "-v", "error", "-i", str(src.resolve()), "-filter_complex", graph,
         "-map", "[v]", "-map", "0:a:0?", "-c:v", "libx264", "-preset", "medium", "-crf", "21",
         "-pix_fmt", "yuv420p", "-r", "30", "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
         "-movflags", "+faststart", out.name], cwd=str(out.parent))
    return {k: v for k, v in lay.items() if k in ("kind", "cam", "game", "crop")}
