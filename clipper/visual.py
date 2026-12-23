"""What the picture shows, cheaply.

- motion(): one pass over a tiny (160p) copy of the whole VOD -> on-screen action per second (scene
  changes, death/kill screens, sudden movement). Catches plays a quiet streamer doesn't react to.
- reactions(): the streamer's face in a candidate's footage -> where they laugh, look shocked or rage,
  from a small emotion model (FER+, MIT licence, ~34 MB, downloaded once into .models/).
"""
from __future__ import annotations

import subprocess
import urllib.request
from pathlib import Path

import numpy as np
import yt_dlp
from yt_dlp.utils import download_range_func

from . import source
from .tools import ffmpeg

ROOT = Path(__file__).resolve().parent.parent
FPS = 2           # frames per second looked at in the motion scan
SMALL = (64, 36)  # frame size for the motion scan: enough to see a scene change or a flash
FERPLUS_URL = ("https://github.com/onnx/models/raw/main/validated/vision/body_analysis/emotion_ferplus/"
               "model/emotion-ferplus-8.onnx")
EMOTIONS = ["neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt"]
# How much each emotion says "this is a reaction worth clipping" (laughs and shock most of all).
REACT_WEIGHT = {"happiness": 1.0, "surprise": 1.0, "fear": 0.8, "anger": 0.7, "disgust": 0.4}
LABEL = {"happiness": "big laugh/smile", "surprise": "shocked face", "fear": "scared face",
         "anger": "angry/rage face", "disgust": "disgusted face"}


# ---------- motion over the whole VOD ----------

def _tiny_video(url: str, work: Path, upto: float | None = None) -> Path:
    """The lowest-quality video of the VOD (Twitch 160p is ~100 MB per hour); `upto`: only the first
    that many seconds (test runs with --max-minutes)."""
    if source.is_drive(url):
        return source._drive_file(url)
    have = next((p for p in work.glob("tiny.*") if not p.name.endswith(".part")), None)
    if have:
        return have
    extra = {"download_ranges": download_range_func(None, [(0, upto)])} if upto else {}
    opts = source._opts(format="worstvideo[height>=120]/worst[height>=120]/worstvideo/worst",
                        outtmpl=str(work / "tiny.%(ext)s"), **extra)
    with yt_dlp.YoutubeDL(opts) as ydl:
        i = ydl.extract_info(source.clean_url(url), download=True)
        return Path(ydl.prepare_filename(i))


def motion(url: str, work: Path, seconds: int, log=print, partial: bool = False) -> np.ndarray | None:
    """On-screen change per second over the whole VOD (mean pixel change between frames, plus extra
    weight for hard cuts / flashes). Cached in work/. None if the video can't be fetched.
    partial: only the first `seconds` of the VOD are wanted (download just that)."""
    cache = work / "motion.npy"
    if cache.exists():
        return np.load(cache)
    try:
        vid = _tiny_video(url, work, upto=seconds if partial else None)
    except Exception as e:  # a bonus signal: never block clipping
        log(f"motion scan skipped: {str(e).splitlines()[0][:150]}")
        return None
    w, h = SMALL
    cmd = [ffmpeg(), "-v", "error", "-i", str(vid), "-an", "-vf", f"fps={FPS},scale={w}:{h},format=gray",
           "-f", "rawvideo", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    per = w * h
    diffs, prev = [], None
    while True:
        buf = p.stdout.read(per * FPS * 600)  # 10 min at a time
        if not buf:
            break
        fr = np.frombuffer(buf[: len(buf) // per * per], dtype=np.uint8).reshape(-1, h, w).astype(np.int16)
        if prev is not None:
            fr = np.concatenate([prev[None], fr])
        d = np.abs(np.diff(fr, axis=0)).mean(axis=(1, 2))
        diffs.append(d if prev is not None else np.concatenate([[0.0], d]))
        prev = fr[-1]
    p.wait()
    if not diffs:
        return None
    d = np.concatenate(diffs).astype(np.float32)
    n = len(d) // FPS
    sec = d[: n * FPS].reshape(n, FPS)
    # Mean change = sustained action; max change = a cut, flash or death screen (counted half).
    out = sec.mean(axis=1) + 0.5 * sec.max(axis=1)
    out = out[:seconds] if len(out) >= seconds else np.pad(out, (0, seconds - len(out)))
    np.save(cache, out)
    return out


def peek(url: str, work: Path, times: list[float], outdir: Path) -> list[tuple[Path, float]]:
    """Small frames at the given VOD times from the tiny copy (for the "is this gameplay?" check)."""
    import cv2
    try:
        vid = _tiny_video(url, work)
    except Exception:
        return []
    outdir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(vid))
    out = []
    for k, t in enumerate(times):
        cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = cap.read()
        if not ok:
            continue
        if frame.shape[0] < 360:  # upscale a little so text and HUDs are easier to read
            frame = cv2.resize(frame, None, fx=360 / frame.shape[0], fy=360 / frame.shape[0])
        p = outdir / f"p{k:02d}.jpg"
        cv2.imwrite(str(p), frame)
        out.append((p, t))
    cap.release()
    return out


def cleanup(url: str, work: Path) -> None:
    """Delete the tiny copy (only the motion curve and peek frames are needed afterwards)."""
    if source.is_drive(url):
        return
    for p in work.glob("tiny.*"):
        try:
            p.unlink(missing_ok=True)
        except OSError:  # Windows keeps a file that is still open; the work folder is deleted later anyway
            pass


# ---------- facecam reactions in a candidate ----------

def _ferplus():
    import cv2
    model = ROOT / ".models" / "emotion-ferplus-8.onnx"
    if not model.exists():
        model.parent.mkdir(exist_ok=True)
        tmp = model.with_suffix(".part")
        urllib.request.urlretrieve(FERPLUS_URL, tmp)
        tmp.replace(model)
    return cv2.dnn.readNetFromONNX(str(model))


def reactions(video: Path, fps: float = 3.0, top: int = 3) -> list[dict]:
    """The streamer's strongest facial reactions in this footage: [{"t": s, "label", "score"}], best
    first, at least 3 s apart. Empty when there is no face for most of it (no facecam, VTuber)."""
    import cv2

    from .render import _yunet
    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if not total or not fw:
        cap.release()
        return []
    det = _yunet()
    scale = 640 / fw
    sw, sh = int(fw * scale), int(fh * scale)
    det.setInputSize((sw, sh))
    net = _ferplus()
    step = max(1, int(round(vfps / fps)))
    rows = []  # (t, per-emotion probabilities)
    seen = looked = 0
    for k in range(total):
        if not cap.grab():  # decode in order (fast); only look at every `step`-th frame
            break
        if k % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        looked += 1
        _, faces = det.detect(cv2.resize(frame, (sw, sh)))
        if faces is None or not len(faces):
            continue
        x, y, w, h = (faces[np.argmax(faces[:, 2] * faces[:, 3])][:4] / scale).astype(int).tolist()
        if w < 24:
            continue
        seen += 1
        pad = int(0.15 * w)
        face = frame[max(y - pad, 0):y + h + pad, max(x - pad, 0):x + w + pad]
        if face.size == 0:
            continue
        g = cv2.resize(cv2.cvtColor(face, cv2.COLOR_BGR2GRAY), (64, 64)).astype(np.float32)
        net.setInput(g[None, None])
        z = net.forward().reshape(-1)
        prob = np.exp(z - z.max())
        rows.append((k / vfps, prob / prob.sum()))
    cap.release()
    if looked == 0 or seen < looked * 0.4 or len(rows) < 4:
        return []
    out = []
    for t, prob in rows:
        best = max(REACT_WEIGHT, key=lambda e: REACT_WEIGHT[e] * prob[EMOTIONS.index(e)])
        s = REACT_WEIGHT[best] * float(prob[EMOTIONS.index(best)])
        if s >= 0.45:
            out.append({"t": round(t, 1), "label": LABEL[best], "score": round(s, 2)})
    chosen: list[dict] = []
    for r in sorted(out, key=lambda r: -r["score"]):
        if all(abs(r["t"] - c["t"]) >= 3 for c in chosen):
            chosen.append(r)
        if len(chosen) >= top:
            break
    return chosen
