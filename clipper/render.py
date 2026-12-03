"""Turn a 16:9 stream section into a 1080x1920 clip with burned-in subtitles.

Layouts (picked automatically from face detection on sampled frames):
- split:  a face cam that stays in one place -> face cam on top (1080x576), gameplay below (1080x1344)
- crop:   a big, steady face (just-chatting / IRL) -> 9:16 crop centred on it
- fill:   no reliable face cam (e.g. a VTuber avatar) -> 9:16 crop of the gameplay that fills
          the whole phone screen
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import cv2
import numpy as np

from . import tools
from .tools import ffmpeg, h264, run

W, H = 1080, 1920
TOP_H = 576  # face cam band in split layout (10% smaller than the first version)
FONT = "DejaVu Sans"
ROOT = Path(__file__).resolve().parent.parent
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")


# ---------- face detection ----------

def _yunet():
    model = ROOT / ".models" / "face_detection_yunet_2023mar.onnx"
    if not model.exists():
        model.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(YUNET_URL, model)
    return cv2.FaceDetectorYN.create(str(model), "", (320, 320), score_threshold=0.75, nms_threshold=0.3)


def _faces(video: Path, ss: float, to: float | None, samples: int = 24):
    """Best real-face box per sampled frame (None where no face)."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    a = int(ss * fps)
    b = min(n, int(to * fps)) if to else n
    det = _yunet()
    scale = 640 / max(fw, 1)  # detect on a 640-wide copy: fast and plenty for face cams
    sw, sh = int(fw * scale), int(fh * scale)
    det.setInputSize((sw, sh))
    boxes = []
    for k in range(samples):
        cap.set(cv2.CAP_PROP_POS_FRAMES, a + int((b - a) * (k + 0.5) / samples))
        ok, frame = cap.read()
        if not ok:
            boxes.append(None)
            continue
        _, faces = det.detect(cv2.resize(frame, (sw, sh)))
        if faces is None or not len(faces):
            boxes.append(None)
            continue
        x, y, w, h = (faces[np.argmax(faces[:, 2] * faces[:, 3])][:4] / scale).tolist()
        boxes.append((x, y, w, h))
    cap.release()
    return boxes, fw, fh


def _duration(video: Path) -> float:
    cap = cv2.VideoCapture(str(video))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    return float(n / fps) if n > 0 else 0.0


def layout(video: Path, ss: float = 0, to: float | None = None) -> dict:
    boxes, fw, fh = _faces(video, ss, to)
    if not fw or not fh:
        raise RuntimeError("could not read video")
    found = np.array([b for b in boxes if b is not None])
    if len(found) < len(boxes) * 0.5:
        return {"kind": "fill", "fw": fw, "fh": fh, "cx": fw / 2, "why": f"face in {len(found)}/{len(boxes)} frames"}
    cx_all = found[:, 0] + found[:, 2] / 2
    cy_all = found[:, 1] + found[:, 3] / 2
    mx, my = np.median(cx_all), np.median(cy_all)
    # Full-screen camera (just chatting / IRL): a big face, or one near the middle of the frame.
    # Measured: full camera ~11% of frame width at x=0.50; face cam overlay ~8% in a corner.
    w_med = np.median(found[:, 2])
    centred = 0.3 < mx / fw < 0.7 and 0.15 < my / fh < 0.75
    if w_med >= fw * 0.095 or centred:
        cw = int(fh * W / H) // 2 * 2
        left = int(min(max(mx - cw / 2, 0), fw - cw))
        inside = ((cx_all > left + cw * 0.12) & (cx_all < left + cw * 0.88)).mean()
        if inside < 0.7:  # person moves too much for one fixed crop
            return {"kind": "fill", "fw": fw, "fh": fh, "cx": float(mx), "why": "full camera, subject moves a lot"}
        return {"kind": "crop", "fw": fw, "fh": fh, "crop": (cw, fh, left, 0)}
    # Otherwise a face cam overlay: it sits still, so most detections must be near the median.
    steady = (np.abs(cx_all - mx) < fw * 0.06) & (np.abs(cy_all - my) < fh * 0.08)
    if steady.sum() < len(boxes) * 0.5:
        return {"kind": "fill", "fw": fw, "fh": fh, "cx": fw / 2, "why": "face moves around (not a face cam)"}
    w, h = np.median(found[steady, 2]), np.median(found[steady, 3])
    # Small steady face = face cam overlay. Box it at the top band's aspect.
    # Leave room around the head: the box is at least 1.6x the face height (and 3x its width).
    bh = max(h * 1.6, w * 3.0 * TOP_H / W)
    bw = int(min(fw, bh * W / TOP_H)) // 2 * 2
    bh = int(min(fh, bw * TOP_H / W)) // 2 * 2
    bx = int(min(max(mx - bw / 2, 0), fw - bw))
    by = int(min(max(my - bh * 0.45, 0), fh - bh))
    gw = min(int(fh * W / (H - TOP_H)) // 2 * 2, fw)  # gameplay crop for the bottom band
    gx = (fw - gw) // 2
    return {"kind": "split", "fw": fw, "fh": fh, "cam": (bw, bh, bx, by), "game": (gw, fh, gx, 0)}


def _filter(lay: dict) -> tuple[str, int]:
    """ffmpeg filtergraph producing [base]; returns (graph, subtitle_y). The hook title goes on the
    seam between the bands in split layout (so it doesn't cover the face), at the top otherwise."""
    if lay["kind"] == "split":
        bw, bh, bx, by = lay["cam"]
        gw, gh, gx, gy = lay["game"]
        g = (f"[0:v]crop={bw}:{bh}:{bx}:{by},scale={W}:{TOP_H}:force_original_aspect_ratio=increase,"
             f"crop={W}:{TOP_H}[top];"
             f"[0:v]crop={gw}:{gh}:{gx}:{gy},scale={W}:{H - TOP_H}:force_original_aspect_ratio=increase,"
             f"crop={W}:{H - TOP_H}[bot];[top][bot]vstack=inputs=2[base]")
        return g, TOP_H + 280
    if lay["kind"] == "crop":
        cw, ch, cx, cy = lay["crop"]
        return f"[0:v]crop={cw}:{ch}:{cx}:{cy},scale={W}:{H}[base]", 1380
    # No usable face cam: fill the whole phone screen with a 9:16 crop of the gameplay
    # (centred, where the action and crosshair usually are).
    fw, fh = lay["fw"], lay["fh"]
    cw = min(fw, int(fh * W / H) // 2 * 2)
    left = int(min(max(lay.get("cx", fw / 2) - cw / 2, 0), fw - cw))
    return f"[0:v]crop={cw}:{fh}:{left}:0,scale={W}:{H}[base]", 1380


# ---------- subtitles ----------

def _ts(t: float) -> str:
    t = max(t, 0)
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _esc(s: str) -> str:
    return s.replace("\\", "").replace("{", "(").replace("}", ")")


def wrap_hook(hook: str) -> tuple[str, int]:
    """Break the title into lines that fit the frame (WrapStyle 2 never wraps on its own).
    Returns (text with ASS line breaks, font size); long titles get a smaller font."""
    words = [_esc(w) for w in hook.upper().split()]
    for size, per_line in ((64, 20), (56, 23), (50, 26)):
        lines, cur = [], ""
        for w in words:
            if cur and len(cur) + 1 + len(w) > per_line:
                lines.append(cur)
                cur = w
            else:
                cur = f"{cur} {w}".strip()
        if cur:
            lines.append(cur)
        if len(lines) <= 3:
            break
    return r"\N".join(_balance(words, len(lines))), size


def _balance(words: list[str], n: int) -> list[str]:
    """Split words into n lines with the longest line as short as possible (no lone last word)."""
    from itertools import combinations
    if n <= 1 or len(words) <= n:
        return [" ".join(words)] if n <= 1 else words
    best = None
    for cuts in combinations(range(1, len(words)), n - 1):
        b = (0, *cuts, len(words))
        lines = [" ".join(words[b[i]:b[i + 1]]) for i in range(n)]
        if best is None or max(map(len, lines)) < max(map(len, best)):
            best = lines
    return best


def write_ass(words: list[dict], hook: str, sub_y: int, path: Path, hook_y: int | None = None,
              duration: float = 0, pop: bool = True) -> None:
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
    if hook:  # title bar for the whole clip, wrapped to fit the frame
        pos = f"\\an5\\pos({W // 2},{hook_y})" if hook_y else ""
        text, size = wrap_hook(hook)
        end = max(duration, max((w["end"] for w in words), default=0) + 0.5, 3.2)
        ev.append(f"Dialogue: 1,{_ts(0)},{_ts(end)},Hook,,0,0,0,,{{{pos}\\fs{size}}}{text}")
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
    # One event per spoken word; every event ends exactly when the next one starts, so two
    # subtitle lines are never on screen together (no lingering previous sentence).
    subs = []
    for ch in chunks:
        for i, w in enumerate(ch):
            on = ("{\\c&H00E5FF&\\fscx85\\fscy85\\t(0,90,\\fscx112\\fscy112)}" if pop
                  else "{\\c&H00E5FF&\\fscx108\\fscy108}")
            text = " ".join(
                (on + _esc(x["word"].upper()) + "{\\r}") if j == i
                else _esc(x["word"].upper()) for j, x in enumerate(ch))
            end = ch[i + 1]["start"] if i + 1 < len(ch) else w["end"] + 0.12
            subs.append([w["start"], end, text])
    for k in range(len(subs) - 1):
        subs[k][1] = min(subs[k][1], subs[k + 1][0])
    for s, e, text in subs:
        if e - s >= 0.02:
            ev.append(f"Dialogue: 0,{_ts(s)},{_ts(e)},Sub,,0,0,0,,{{\\pos({W // 2},{sub_y})}}{text}")
    path.write_text(head + "\n".join(ev) + "\n", encoding="utf8")


# ---------- render ----------

def _encode(args_before: list[str], quality: int, speed: str, args_after: list[str], cwd: str | None = None) -> None:
    """Run ffmpeg with the GPU encoder when available; if that fails, once more on the CPU."""
    try:
        run([*args_before, *h264(quality, speed), *args_after], cwd=cwd)
    except RuntimeError:
        if not tools.nvenc():
            raise
        tools.nvenc.cache_clear()
        import os
        os.environ["CLIPPER_NVENC"] = "0"
        run([*args_before, *h264(quality, speed), *args_after], cwd=cwd)


def render(src: Path, words: list[dict], hook: str, out: Path, ss: float = 0, to: float | None = None,
           pop: bool = True) -> dict:
    """Render [ss, to] of src. `words` must already be relative to ss."""
    lay = layout(src, ss, to)
    graph, sub_y = _filter(lay)
    ass = out.with_suffix(".ass")
    write_ass(words, hook, sub_y, ass, hook_y=TOP_H if lay["kind"] == "split" else None,
              duration=(to - ss) if to else _duration(src) - ss, pop=pop)
    # Run from the clip's folder so the ass= path needs no Windows drive-letter escaping.
    graph += f";[base]ass={ass.name}[v]"
    trim = ["-ss", f"{ss:.2f}"] + (["-to", f"{to:.2f}"] if to else [])
    _encode([ffmpeg(), "-y", "-v", "error", *trim, "-i", str(src.resolve()), "-filter_complex", graph,
             "-map", "[v]", "-map", "0:a:0?"], 21, "medium",
            ["-r", "30", "-c:a", "aac", "-b:a", "160k", "-ar", "48000", "-movflags", "+faststart", out.name],
            cwd=str(out.parent))
    return {k: v for k, v in lay.items() if k in ("kind", "cam", "game", "crop", "why")}


TALK_TYPES = ("hot_take", "advice", "story", "rant")


def tighten(src: Path, words: list[dict], ss: float, to: float, out: Path,
            max_gap: float = 0.5, keep: float = 0.15) -> tuple[Path, list[dict], float]:
    """Cut the pauses out of a talking clip (jump cuts): every silence between words longer than
    `max_gap` s is shortened to `keep` s on each side. `words` are relative to ss.
    Returns (new source, words relative to its start, seconds removed); the original if little would change."""
    length = to - ss
    ws = [w for w in words if 0 <= w["start"] < length]
    if len(ws) < 2:
        return src, words, 0.0
    segs = [[0.0 if ws[0]["start"] <= max_gap else ws[0]["start"] - keep, None]]
    for a, b in zip(ws, ws[1:]):
        if b["start"] - a["end"] > max_gap:
            segs[-1][1] = a["end"] + keep
            segs.append([b["start"] - keep, None])
    segs[-1][1] = length
    cut = length - sum(b - a for a, b in segs)
    if cut < 0.8:
        return src, words, 0.0
    parts, labels, offset, new_words = [], "", 0.0, []
    for i, (a, b) in enumerate(segs):
        d = b - a
        fade = f",afade=t=in:d=0.01,afade=t=out:st={max(d - 0.01, 0):.3f}:d=0.01"
        parts.append(f"[0:v]trim=start={a:.3f}:end={b:.3f},setpts=PTS-STARTPTS[v{i}];"
                     f"[0:a]atrim=start={a:.3f}:end={b:.3f},asetpts=PTS-STARTPTS{fade}[a{i}]")
        labels += f"[v{i}][a{i}]"
        new_words += [{**w, "start": w["start"] - a + offset, "end": min(w["end"], b) - a + offset}
                      for w in ws if a <= w["start"] < b]
        offset += d
    graph = ";".join(parts) + f";{labels}concat=n={len(segs)}:v=1:a=1[v][a]"
    _encode([ffmpeg(), "-y", "-v", "error", "-ss", f"{ss:.2f}", "-t", f"{length:.2f}", "-i", str(src.resolve()),
             "-filter_complex", graph, "-map", "[v]", "-map", "[a]"], 16, "veryfast",
            ["-c:a", "aac", "-b:a", "192k", str(out.resolve())])
    return out, new_words, round(cut, 1)


def frames(src: Path, times: list[float], outdir: Path) -> list[Path]:
    """960px JPEG frames at the given times (s into src), for Claude to look at. 960 px keeps
    in-game dialogue boxes, subtitles and chat overlays readable."""
    outdir.mkdir(parents=True, exist_ok=True)
    paths = []
    for k, t in enumerate(times):
        p = outdir / f"f{k}.jpg"
        run([ffmpeg(), "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", str(src.resolve()), "-frames:v", "1",
             "-vf", "scale=960:-2", "-q:v", "4", str(p.resolve())])
        paths.append(p)
    return paths
