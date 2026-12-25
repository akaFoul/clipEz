"""Turn a 16:9 stream section into a 1080x1920 clip with burned-in subtitles.

The look copies what the best-paid clips of these campaigns have in common (55 of them measured,
December 2026): the streamer's camera fills the top 40%, the game the rest, a title sits on the seam,
and the subtitles run just under it. The title goes after 7 seconds (the channel owner wants it that way).

Layouts (picked automatically from face detection on sampled frames):
- split:  a face cam that stays in one place -> the camera on top, gameplay below. Two webcams of about the same
          size (somebody watching a tournament and the player) -> both side by side on top
- crop:   a big, steady face (just-chatting / IRL) -> 9:16 crop centred on it
- fill:   no reliable face cam (e.g. a VTuber avatar) -> 9:16 crop of the gameplay that fills
          the whole phone screen
- stack:  a broadcast that shows the screens of two players side by side -> one above the other; with a
          face cam, it goes on top of them (a "split" with "screens")
- fit:    only on request (plain=True), when a check found the picture badly cropped -> the whole
          original picture in the middle, over a blurred copy of itself
When the picture changes during the clip (a broadcast goes from the game to the commentators, a streamer
switches scenes), each part gets its own of these ("shots").
"""
from __future__ import annotations

import shutil
import subprocess
import urllib.request
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

from . import cam, tools
from .tools import ffmpeg, h264, run

W, H, FPS = 1080, 1920, 30
TOP_H = 768        # face cam band in split layout: 40% of the screen, like the clips that win
SUB_GAP = 105      # from the title's lower edge to the middle of the subtitles (split layout)
SUB_LOW = 1430     # middle of the subtitles in the other layouts: above the app's own buttons and text
TITLE_TOP = 230    # top of the title in the other layouts: below the app's search bar
TITLE_SECONDS = 7  # how long the title shows, fading out at the end (the owner's choice: keep it)
AD_SECONDS = 4     # how long the "#ad" label shows
FIT_Y = 520        # "fit" layout: top of the picture, which is 1080 x 608
TITLE_FONTS = ["C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/segoeuib.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
               "/System/Library/Fonts/Supplemental/Arial Bold.ttf"]
ROOT = Path(__file__).resolve().parent.parent
YUNET_URL = ("https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
             "face_detection_yunet_2023mar.onnx")
# Shorts/Reels play everything at about this loudness; quiet streams get turned up, loud ones down.
LOUDNORM = "loudnorm=I=-14:TP=-1.5:LRA=11,aresample=48000"

# Swear words are masked in the burned-in text (f***), so platforms don't limit the clip's reach.
# The audio is not changed.
import re as _re
_SWEAR = _re.compile(r"\b(motherf\w*|f+u+c+k\w*|fk|fck\w*|sh+i+t\w*|bullshit\w*|b+i+t+c+h\w*|cunt\w*|"
                     r"puss(?:y|ies)|dick(?:s|head\w*)?|ass(?:hole|holes)|n+i+g+g+\w*|fag\w*|retard\w*|"
                     r"whore\w*|slut\w*)\b", _re.I)


@lru_cache(maxsize=1)
def _font() -> tuple[str, str | None]:
    """(family name for the subtitles, font file for the title). Montserrat where it is installed (the
    cloud workflows install it), else a bold font every machine has."""
    exe = shutil.which("fc-match")
    if exe:
        try:
            out = subprocess.run([exe, "-f", "%{family}|%{file}", "Montserrat:weight=205"], capture_output=True,
                                 text=True, timeout=30).stdout
            family, _, file = out.partition("|")
            if "montserrat" in family.lower() and Path(file).exists():
                return "Montserrat", file
        except (OSError, subprocess.SubprocessError):
            pass
    file = next((f for f in TITLE_FONTS if Path(f).exists()), None)
    return ("DejaVu Sans" if file and "DejaVu" in file else "Arial"), file


def mask_swears(text: str) -> str:
    """"fucking hell" -> "f******* hell" (first letter kept so it still reads)."""
    return _SWEAR.sub(lambda m: m.group(0)[0] + "*" * (len(m.group(0)) - 1), text or "")


# ---------- face detection ----------

def _yunet():
    model = ROOT / ".models" / "face_detection_yunet_2023mar.onnx"
    if not model.exists():
        model.parent.mkdir(exist_ok=True)
        urllib.request.urlretrieve(YUNET_URL, model)
    return cv2.FaceDetectorYN.create(str(model), "", (320, 320), score_threshold=0.75, nms_threshold=0.3)


GRAY = (960, 540)   # size of the frames the camera-box search looks at
FACE_W = 960        # faces are looked for on a copy this wide; at 640 the small webcams of co-streams were missed
SMALL_FPS = 2
CLEAR_BOX = 0.78      # a teammate's camera counts when its box is found this clearly (cam.find's score)
BOX_AROUND = 15.0   # look this many seconds beyond the clip for the camera box: more game movement
PEOPLE = 0.055      # a face this wide (part of the picture), not in a webcam: the picture shows people, not a game
SHOT = 1.5          # the picture has to change for this many seconds to get its own framing
AWAY = 8            # for this many sampled frames (4 s) a webcam may look different without being gone


@lru_cache(maxsize=2)
def _small(video: str, stamp: float) -> tuple[list[np.ndarray], list[np.ndarray], int, int]:
    """The whole footage at 2 frames a second, small: (colour, grey, real width, real height). Read in one
    go, because jumping to single frames of 1080p60 video takes about a second each."""
    cap = cv2.VideoCapture(video)
    fw, fh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if not fw or not fh:
        raise RuntimeError("could not read video")
    w, h = GRAY
    p = subprocess.Popen([ffmpeg(), "-v", "error", "-i", video, "-an", "-vf", f"fps={SMALL_FPS},scale={w}:{h}",
                          "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    colour, grey = [], []
    size = (FACE_W, int(fh * FACE_W / fw))
    while True:
        buf = p.stdout.read(w * h * 3)
        if len(buf) < w * h * 3:
            break
        frame = np.frombuffer(buf, np.uint8).reshape(h, w, 3)
        colour.append(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
        grey.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    p.stdout.close()
    p.wait()
    if not colour:
        raise RuntimeError("could not read video")
    return colour, grey, fw, fh


def _frames_at(video: Path, times: list[float], grey: bool = False) -> tuple[list[np.ndarray], int, int]:
    """The small frames nearest to these times (s into the footage), and the footage's real size."""
    colour, gray, fw, fh = _small(str(video), video.stat().st_mtime)
    pool = gray if grey else colour
    return [pool[min(max(int(t * SMALL_FPS), 0), len(pool) - 1)] for t in times], fw, fh


def _all_faces(video: Path, ss: float, to: float | None, samples: int = 24) -> tuple[list[list[tuple]], int, int]:
    """Every real face in each sampled frame as (x, y, w, h), largest first."""
    end = to or _duration(video)
    frames, fw, fh = _frames_at(video, [ss + (end - ss) * (k + 0.5) / samples for k in range(samples)])
    det = _yunet()
    scale = FACE_W / fw
    det.setInputSize((frames[0].shape[1], frames[0].shape[0]))
    out, seen = [], {}
    for frame in frames:
        if id(frame) not in seen:  # a short clip asks for some frames twice
            _, faces = det.detect(frame)
            seen[id(frame)] = [] if faces is None else \
                sorted((tuple((f[:4] / scale).tolist()) for f in faces), key=lambda b: -b[2] * b[3])
        out.append(seen[id(frame)])
    return out, fw, fh


def _faces(video: Path, ss: float, to: float | None, samples: int = 24):
    """The largest real face in each sampled frame (None where there is none)."""
    every, fw, fh = _all_faces(video, ss, to, samples)
    return [f[0] if f else None for f in every], fw, fh


def _duration(video: Path) -> float:
    cap = cv2.VideoCapture(str(video))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS) or 30
    cap.release()
    return n / fps if n > 0 else 0.0


def _camera_there(seen: list[bool], grays: list[np.ndarray], box: tuple | None) -> list[bool]:
    """For each sampled frame: is the camera picture there? Streamers switch scenes, and then the top half of
    the clip would show a piece of the game. `seen`: a face is in it. When the face is hidden or turned away,
    the outline of the camera's `box` tells, and the room in it; a streamer cut out over the game has none, so
    only the face counts. Somebody who bends down hides the room too, but not for long, the outline stays, and there
    is no cut: one of the two is enough in the middle of the clip."""
    if not box or all(seen) or not any(seen):
        return list(seen)
    now = np.stack(grays)
    line, room, same = cam.outline(now, box), cam.same_room(now, box, seen), _same_shot(now)
    usual = float(np.median(line[np.array(seen)]))
    there = [bool(s or (v >= 0.6 * usual and r)) for s, v, r in zip(seen, line, room)]
    for on, a, b in _runs(there, 1):
        if not on and b - a <= AWAY:
            signs = [line[a:b].min() >= 0.8 * usual, all(same[k] for k in (a, b) if 0 < k < len(there))]
            if all(signs) or (any(signs) and 0 < a and b < len(there)):
                there[a:b] = [True] * (b - a)
    return there


def _spots(every: list[list[tuple]], fw: int, fh: int) -> list[dict]:
    """Faces that stay in one place: [{"face": its middle (x, y, w, h), "at": {frame number: face}}]."""
    spots: list[dict] = []
    for k, faces in enumerate(every):
        for f in faces:
            x, y = f[0] + f[2] / 2, f[1] + f[3] / 2
            for s in spots:
                a = s["face"]
                if k not in s["at"] and abs(a[0] + a[2] / 2 - x) < fw * 0.05 and abs(a[1] + a[3] / 2 - y) < fh * 0.08:
                    s["at"][k] = f
                    s["face"] = tuple(float(np.median([v[j] for v in s["at"].values()])) for j in range(4))
                    break
            else:
                spots.append({"face": tuple(map(float, f)), "at": {k: f}})
    return spots


def _own_camera(every: list[list[tuple]], edges: tuple, fw: int, fh: int,
                now: np.ndarray | None = None) -> tuple[str, dict | None, list[dict]]:
    """Squad streams show the teammates' webcams too, and a teammate may sit closer to the camera than the streamer.
    The streamer's own webcam is the biggest one, or the streamer is cut out over the game without a box.
    ("usual", None, webcams): the biggest face is the right one. ("own", spot with its "box" and "score", webcams):
    this face is. ("unclear", None, webcams): can't tell. `now`: the grey frames the faces were looked for in."""
    kx, ky, n = fw / GRAY[0], fh / GRAY[1], len(every)
    spots = [s for s in _spots(every, fw, fh) if len(s["at"]) >= n * 0.12]
    for s in spots:
        x, y, w, h = s["small"] = tuple(v / k for v, k in zip(s["face"], (kx, ky, kx, ky)))
        s["mid"] = (x + w / 2, y + h / 2)
        s["wins"] = sum(every[k][0] == f for k, f in s["at"].items())  # how often it is the biggest face
    spots.sort(key=lambda s: -s["wins"])
    # Two people are seen at the same time. A face that is now here, now there is one person who moves.
    together = lambda a, b: len(a["at"].keys() & b["at"].keys()) >= 0.2 * min(len(a["at"]), len(b["at"]))
    holds = lambda box, p: bool(box) and box[0] <= p[0] <= box[2] and box[1] <= p[1] <= box[3]
    cams: list[dict] = []
    for s in spots:
        if any(holds(c["both"], s["mid"]) for c in cams):
            continue  # a second face in a camera we have: a logo on the chair, a poster, a friend on the couch
        others = [o["mid"] for o in spots if o is not s and together(o, s)]
        got, whole = cam.find(edges, s["small"], others), cam.find(edges, s["small"])
        if now is not None and max(got[1] if got else 0, whole[1] if whole else 0) < CLEAR_BOX and 6 <= len(s["at"]) <= n * 0.8:
            # There for a part of the clip: its border lasts in the frames that show it.
            got, whole = cam.find(cam.lines(now[sorted(s["at"])]), s["small"], others), None
        s["both"] = whole[0] if whole and whole[1] > (got[1] if got else 0) + 0.15 else None
        s["box"], s["score"] = (whole if s["both"] else got) or (None, 0.0)
        s["area"] = (s["box"][2] - s["box"][0]) * (s["box"][3] - s["box"][1]) / (GRAY[0] * GRAY[1]) if s["box"] else 0.0
        s["centred"] = 0.3 < s["mid"][0] / GRAY[0] < 0.7 and 0.15 < s["mid"][1] / GRAY[1] < 0.75
        if s["area"] > 0.3 or (s["centred"] and (s["score"] < 0.85 or s["area"] > 0.12)):
            s["box"], s["area"] = None, 0.0  # a full-screen camera, or something in the game
        moved = next((c for c in cams if not together(c, s) and (holds(c["box"], s["mid"]) or holds(s["box"], c["mid"]))), None)
        if moved:  # the same person in another place of the webcam: the box that holds both places is all of it
            if s["score"] >= CLEAR_BOX and not holds(moved["box"], s["mid"]):
                moved.update({k: s[k] for k in ("box", "score", "area")})
            moved["at"], moved["wins"], moved["moves"] = {**s["at"], **moved["at"]}, moved["wins"] + s["wins"], True
            continue
        cams.append(s)
    others = [s for s in cams[1:] if s["box"] and s["score"] >= CLEAR_BOX]
    if not others or (not cams[0]["box"] and cams[0]["centred"]):
        return "usual", None, cams
    main, best = cams[0], max(others, key=lambda s: s["area"])
    if not main["box"]:
        return ("usual" if main["face"][2] >= 1.3 * max(s["face"][2] for s in others) else "unclear"), None, cams
    if best["area"] <= 1.2 * main["area"]:
        return "usual", None, cams
    return ("own", best, cams) if best["area"] >= 2 * main["area"] and len(best["at"]) >= n * 0.5 else ("unclear", None, cams)


def _webcams(cams: list[dict], every: list[list[tuple]], now: np.ndarray, fw: int, fh: int) -> list[dict]:
    """The clearly framed webcams, biggest first, each with its "px" (box in the real picture) and, for every sampled
    frame, whether it is "there"."""
    kx, ky, out = fw / GRAY[0], fh / GRAY[1], []
    for s in cams:
        if s["box"] and s["score"] >= CLEAR_BOX:
            x0, y0, x1, y1 = s["box"]
            s["px"] = (x0 * kx, y0 * ky, x1 * kx, y1 * ky)
            s["there"] = _camera_there([any(_in(f, s["px"]) for f in fs) for fs in every], now, s["box"])
            out.append(s)
    return sorted(out, key=lambda s: -s["area"])


def _in(face: tuple, box: tuple, slack: float = 0.0) -> bool:
    """Is the middle of this face in the box? `slack`: how much larger the box is taken, as a part of its size."""
    dx, dy = (box[2] - box[0]) * slack, (box[3] - box[1]) * slack
    return box[0] - dx <= face[0] + face[2] / 2 <= box[2] + dx and box[1] - dy <= face[1] + face[3] / 2 <= box[3] + dy


def _apart(a: tuple, b: tuple) -> bool:
    """Are these two boxes different places? They may touch a little."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return w <= 0 or h <= 0 or w * h < 0.1 * min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


def _at_once(a: tuple, b: tuple, every: list[list[tuple]]) -> bool:
    """Are there faces in both boxes at the same time? When there never are, it is one person who moves about, and
    the boxes are two halves of one webcam."""
    seen = [(any(_in(f, a) for f in fs), any(_in(f, b) for f in fs)) for fs in every]
    return sum(x and y for x, y in seen) >= 0.2 * max(min(sum(x for x, _ in seen), sum(y for _, y in seen)), 1)


def _stays(there: list[bool]) -> bool:
    """On screen (almost) all through the clip. The player's webcam in a tournament broadcast comes and goes with the
    picture; the one of the streamer who watches it stays."""
    return there.count(False) < len(there) * 0.12 and any(there[:2])


def _aim(faces: list[tuple], box: tuple | None, aspect: float) -> tuple:
    """The face that a webcam is cropped around: where it usually is. When somebody leans over for a while, the crop goes
    to the middle of all those places, if it can hold them."""
    usual = tuple(float(np.median([f[j] for f in faces])) for j in range(4))
    if not box:
        return usual
    high = min(box[3] - box[1], (box[2] - box[0]) / aspect)
    wide = high * aspect * min(1.0, usual[3] / cam.FACE_SHARE / high)
    left, right = np.percentile([f[0] for f in faces], 4), np.percentile([f[0] + f[2] for f in faces], 96)
    return (float(left + right - usual[2]) / 2, *usual[1:]) if right - left <= wide * 0.96 else usual


def _split(cams: list[tuple[tuple, tuple]], fw: int, fh: int, why: str) -> dict:
    """The "split" layout with one webcam on top, or two side by side: [(its box, the face in it)]."""
    aspect = W / len(cams) / TOP_H
    bands = [cam.crop(box, face, aspect) if box else cam.around(face, aspect, fw, fh) for box, face in cams]
    gw = min(int(fh * W / (H - TOP_H)) // 2 * 2, fw)  # gameplay crop for the bottom band
    gx = (fw - gw) / 2
    # Slide the game crop off the camera when a small move does it, so the face isn't on screen twice.
    for x0, x1 in [(box[0], box[2]) if box else (b[2], b[2] + b[0]) for (box, _), b in zip(cams, bands)]:
        if x0 < fw / 2 and gx < x1 <= gx + fw * 0.1:
            gx = min(x1, fw - gw)
        elif x0 >= fw / 2 and gx + gw - fw * 0.1 <= x0 < gx + gw:
            gx = max(x0 - gw, 0)
    return {"kind": "split", "fw": fw, "fh": fh, "cam": bands[0], **({"cam2": bands[1]} if len(bands) > 1 else {}),
            "game": (gw, fh, int(gx), 0), "why": why}


def layout(video: Path, ss: float = 0, to: float | None = None) -> dict:
    """How [ss, to] of the footage is shown on a phone (see the top of this file)."""
    length = _duration(video)
    end = to or length
    n = int(min(max((end - ss) * SMALL_FPS, 24), 130))
    every, fw, fh = _all_faces(video, ss, end, n)
    a, b = max(0.0, ss - BOX_AROUND), min(length, end + BOX_AROUND)
    edges = cam.lines(np.stack(_frames_at(video, [a + (b - a) * (k + 0.5) / 24 for k in range(24)], grey=True)[0]))
    now = np.stack(_frames_at(video, [ss + (end - ss) * (k + 0.5) / n for k in range(n)], grey=True)[0])
    whose, own, cams = _own_camera(every, edges, fw, fh, now)
    webcams = _webcams(cams, every, now, fw, fh)
    lay, shown = _whole(video, ss, to, every, edges, now, whose, own, cams, webcams, fw, fh)
    return _by_shot(video, ss, end, lay, shown, webcams, every, now, fw, fh) or lay


def _two_screens(now: np.ndarray, fw: int, fh: int) -> tuple[list[bool], list[tuple]]:
    """A broadcast shows two players' screens side by side when it follows both at once: whether each sampled frame
    does, and where the two are in the real picture."""
    lines, stays, found, a = cam.divider(now), cam.middle_stays(now), [], 0
    for b in range(1, len(now) + 1):
        if b < len(now) and stays[b]:
            continue
        part = [k for k in range(a, b) if lines[k]]  # one scene: a game right after it may make such lines for a moment
        pair = cam.twins(now[part[::max(1, len(part) // 12)]]) if len(part) >= 3 else None
        if pair and cam.live(now[part], *pair[1:]):
            found.append((*pair, part))
        a = b
    if not found:
        return [False] * len(now), []
    _, left, right, part = max(found)
    kx, ky = fw / GRAY[0], fh / GRAY[1]
    return cam.shows_twins(now, left, right, [k in part for k in range(len(now))]), [
        (x0 * kx, y0 * ky, x1 * kx, y1 * ky) for x0, y0, x1, y1 in (left, right)]


def _screen(box: tuple, aspect: float) -> tuple[int, int, int, int]:
    """The middle of one of the two screens in this shape (width / height), without its border: (w, h, x, y)."""
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * 0.006 + 1, (y1 - y0) * 0.006 + 1
    w, h = x1 - x0 - 2 * dx, y1 - y0 - 2 * dy
    cw, ch = min(w, h * aspect), min(h, w / aspect)
    return int(cw) // 2 * 2, int(ch) // 2 * 2, int(x0 + dx + (w - cw) / 2), int(y0 + dy + (h - ch) / 2)


def _whole(video: Path, ss: float, to: float | None, every: list[list[tuple]], edges: tuple, now: np.ndarray, whose: str,
           own: dict | None, cams: list[dict], webcams: list[dict], fw: int, fh: int) -> tuple[dict, list[dict]]:
    """One framing for all of the clip, and the webcams it shows on top: [{"px": box or None, "face", "there"}]."""
    n, kx, ky = len(every), fw / GRAY[0], fh / GRAY[1]
    stay: list[dict] = []
    for s in webcams:
        if _stays(s["there"]) and all(_at_once(s["px"], t["px"], every) for t in stay):
            stay.append(s)

    def staying(most: int, why: str) -> tuple[dict, list[dict]] | None:
        """When the usual choice doesn't work: up to `most` webcams that are there all through the clip."""
        best = sorted(stay[:most], key=lambda s: (round(s["box"][0] / GRAY[0] * 8), s["box"][1]))  # left to right, or from the top
        return (_split([(s["px"], s["face"]) for s in best], fw, fh,
                       f"{why}: {'both shown' if len(best) > 1 else 'the one that stays'}"), best) if best else None

    # Two webcams of about the same size, there all the time: somebody watches a tournament and the player, or two
    # friends play together. The one who talks can be either, so both are shown.
    two = whose == "usual" and len(stay) > 1 and stay[1]["area"] >= 0.5 * stay[0]["area"] and any(s is cams[0] for s in stay[:2])
    if whose == "unclear" or two:
        why = "two webcams of about the same size" if two else "several webcams, not clear which is the streamer's"
        return staying(2, why) or ({**_plain({"fw": fw, "fh": fh}), "why": why}, [])
    boxes = [own["at"].get(k) for k in range(n)] if own else [f[0] if f else None for f in every]
    found = np.array([b for b in boxes if b is not None])
    if len(found) < n * 0.5:
        why = f"face in {len(found)}/{n} frames"
        return staying(1, why) or ({"kind": "fill", "fw": fw, "fh": fh, "cx": fw / 2, "why": why}, [])
    cx_all = found[:, 0] + found[:, 2] / 2
    cy_all = found[:, 1] + found[:, 3] / 2
    mx, my = np.median(cx_all), np.median(cy_all)
    # Full-screen camera (just chatting / IRL): a big face, or one near the middle of the frame.
    # Measured: full camera ~11% of frame width at x=0.50; face cam overlay ~8% in a corner.
    # A big face can also be a close-up camera overlay, so look for its box first.
    w_med = np.median(found[:, 2])
    face = tuple(float(np.median(found[:, k])) for k in range(4))
    known = own or next((s for s in cams[:1] if s.get("moves") and s["box"]), None)
    got = (known["box"], known["score"]) if known else \
        cam.find(edges, (face[0] / kx, face[1] / ky, face[2] / kx, face[3] / ky))
    share = (got[0][2] - got[0][0]) * (got[0][3] - got[0][1]) / (GRAY[0] * GRAY[1]) if got else 0
    centred = 0.3 < mx / fw < 0.7 and 0.15 < my / fh < 0.75
    # Mid-screen, only a clear and small box counts: shelves and screens in the room make boxes too.
    if share > 0.3 or (centred and got and (got[1] < 0.85 or share > 0.12)):
        got = None
    if (centred or w_med >= fw * 0.16 or (w_med >= fw * 0.095 and 0.25 < mx / fw < 0.75)) and not got:
        # Somebody watches a broadcast that shows a player's camera or the commentators: the streamer goes on top. A
        # small face in a frame behind one person who is there all the time is a poster or a photo.
        large = [[f for f in fs if f[2] >= fw * PEOPLE] or fs[:1] for fs in every]
        if max(len(s["at"]) for s in _spots(large, fw, fh)) < n * 0.8:
            both = staying(1, "a camera in full screen behind the streamer's own")
            if both:
                return both
        cw = int(fh * W / H) // 2 * 2
        left = int(min(max(mx - cw / 2, 0), fw - cw))
        inside = ((cx_all > left + cw * 0.12) & (cx_all < left + cw * 0.88)).mean()
        track = _crop_track(video, ss, to, fw, cw)
        if len(track) > 1:  # several camera shots (podcast cutting between people): follow each shot
            return {"kind": "crop", "fw": fw, "fh": fh, "crop": (cw, fh, track[0][1], 0), "track": track,
                    "why": f"{len(track)} camera shots, crop follows each"}, []
        if inside < 0.7:  # person moves too much for one fixed crop
            return {"kind": "fill", "fw": fw, "fh": fh, "cx": float(mx), "why": "full camera, subject moves a lot"}, []
        return {"kind": "crop", "fw": fw, "fh": fh, "crop": (cw, fh, left, 0)}, []
    # Otherwise a face cam overlay: it sits still, so most detections must be near the median.
    steady = (np.abs(cx_all - mx) < fw * 0.06) & (np.abs(cy_all - my) < fh * 0.08)
    if steady.sum() < n * 0.5:
        why = "face moves around (not a face cam)"
        return staying(1, why) or ({"kind": "fill", "fw": fw, "fh": fh, "cx": fw / 2, "why": why}, [])
    face = tuple(float(np.median(found[steady, k])) for k in range(4))
    if got:
        (x0, y0, x1, y1), score = got
        box = (x0 * kx, y0 * ky, x1 * kx, y1 * ky)
        aim = _aim([tuple(f) for f in found if _in(f, box)] or [face], box, W / TOP_H)
        lay = _split([(box, aim)], fw, fh, f"camera box found ({score:.2f})" + (", the biggest of several webcams" if own else ""))
    else:  # cut out over the game with a green screen, or no clear border
        lay = _split([(None, face)], fw, fh, "no camera box: framed around the face")
        w, h, x, y = lay["cam"]
        box = (x, y, x + w, y + h)
    there = _camera_there([any(_in(f, box) for f in fs) for fs in every], now, got and got[0])
    top = {"px": box if got else None, "face": face, "there": there, "area": share, "region": box}
    if there.count(False) >= n * (0.12 if got else 0.34) or not any(there[:2 if got else 4]):
        why = f"camera picture missing in {there.count(False)}/{n} frames"
        return staying(1, why) or ({**_plain(lay), "why": why}, [top])
    return lay, [top]


# ---------- a framing for each part of the clip ----------

def _same_shot(now: np.ndarray) -> list[bool]:
    """For each sampled frame: does it go on from the one before it, without a cut? Judged on the parts of the picture
    that change during the clip; a webcam or a web page around the video looks the same all the time."""
    small = now[:, ::15, ::15].astype(np.float32).reshape(len(now), -1)
    spread = small.std(0)
    small = small[:, spread >= np.median(spread)]
    z = (small - small.mean(1, keepdims=True)) / (small.std(1, keepdims=True) + 1e-3)
    return [False] + [bool(v > 0.75) for v in (z[1:] * z[:-1]).mean(1)]


def _runs(states: list, least: int) -> list[list]:
    """[[state, first frame, the one after its last], ...]. What lasts less than `least` frames goes to its longer neighbour."""
    runs: list[list] = []
    for k, st in enumerate(states):
        if runs and runs[-1][0] == st:
            runs[-1][2] = k + 1
        else:
            runs.append([st, k, k + 1])
    size = lambda r: r[2] - r[1]
    while len(runs) > 1 and size(min(runs, key=size)) < least:
        i = min(range(len(runs)), key=lambda j: size(runs[j]))
        near = [j for j in (i - 1, i + 1) if 0 <= j < len(runs)]
        runs[i][0] = runs[max(near, key=lambda j: size(runs[j]))][0]
        joined = [runs[0]]
        for r in runs[1:]:
            if r[0] == joined[-1][0]:
                joined[-1][2] = r[2]
            else:
                joined.append(r)
        runs = joined
    return runs


def _window(faces: list[tuple], width: float, fw: int) -> int:
    """Where to crop `width` out of the picture so that it shows these people: as many whole faces as fit, in the middle."""
    faces = sorted(faces)
    groups = [faces[i:j] for i in range(len(faces)) for j in range(i + 1, len(faces) + 1)]
    fits = [g for g in groups if max(f[0] + 1.3 * f[2] for f in g) - min(f[0] - 0.3 * f[2] for f in g) <= width] or \
        [[max(faces, key=lambda f: f[2])]]
    g = max(fits, key=lambda g: sum(f[2] * f[3] for f in g))
    mid = (min(f[0] for f in g) + max(f[0] + f[2] for f in g)) / 2
    return int(min(max(mid - width / 2, 0), fw - width))


def _by_shot(video: Path, ss: float, end: float, lay: dict, shown: list[dict], webcams: list[dict], every: list[list[tuple]],
             now: np.ndarray, fw: int, fh: int) -> dict | None:
    """A framing for each part of the clip when the picture changes in it. None when one framing fits all of it."""
    n = len(every)
    step = (end - ss) / n
    least = max(2, int(np.ceil(SHOT / step)))
    tops = [dict(t) for t in shown]
    for t in tops:
        if not t["px"]:  # cut out over the game: only the face tells, and it may be turned away for a while
            t["there"] = [any(t["there"][max(k - 2 * least, 0):k + 2 * least + 1]) for k in range(n)]
    known = [t["px"] or t["region"] for t in tops] + [s["px"] for s in webcams]
    rest = [s for s in webcams if all(_apart(s["px"], t["px"] or t["region"]) for t in tops)]
    shows = lambda t, k: t["there"][k]
    # Another webcam that is there when the usual one isn't: the streamer switched scenes.
    instead = [s for s in rest if sum(s["there"]) >= least
               and sum(s["there"][k] and any(shows(t, k) for t in tops) for k in range(n)) < 0.2 * sum(s["there"])]
    # The player's webcam under the one of the streamer who watches: shown next to it while it is there.
    second = next((s for s in rest if len(tops) == 1 and tops[0]["px"] and _stays(tops[0]["there"]) and sum(s["there"]) >= least
                   and 0.5 <= s["area"] / max(tops[0]["area"], 1e-6) <= 2 and s not in instead
                   and _at_once(s["px"], tops[0]["px"], every)), None)
    big = [[f for f in fs if f[2] >= fw * PEOPLE and not any(_in(f, b, 0.15) for b in known)] for fs in every]
    people, same = [bool(b) for b in big], _same_shot(now)
    screens, boxes = _two_screens(now, fw, fh)
    for order in (range(1, n), range(n - 1, 0, -1)):  # a face turned away or out of the picture: still the same shot
        for k in order:
            a, b = (k - 1, k) if order.step > 0 else (k, k - 1)
            if people[a] and not people[b] and same[k]:
                people[b] = True
    states = []
    for k in range(n):
        on = [i for i, t in enumerate(tops) if shows(t, k)]
        if not on:
            on = next(([len(tops) + rest.index(s)] for s in instead if shows(s, k)), [])
        elif second and shows(second, k):
            on = [0, len(tops) + rest.index(second)]
        states.append((tuple(on), people[k], screens[k] and not people[k]))
    if all(people) and all(st[0] for st in states):
        states = [(st[0], False, False) for st in states]  # not a change of scene: a teammate's large camera
    runs = _runs(states, least)
    if len(runs) == 1 and lay["kind"] != "fit" and not runs[0][0][2]:
        return None
    pool, parts = [*tops, *rest], []
    for (on, folk, twin), first, last in runs:
        seen = [f for k in range(first, last) for f in big[k]]
        spots = [s["face"] for s in _spots([big[k] for k in range(first, last)], fw, fh) if len(s["at"]) >= 0.4 * (last - first)]
        faces = spots or ([tuple(float(np.median([f[j] for f in seen])) for j in range(4))] if seen else [])
        if on:
            cams, box = [], lambda t: t["px"] or t["region"]
            for t in sorted((pool[i] for i in on), key=lambda t: (round(box(t)[0] / fw * 8), box(t)[1])):  # left to right, or from the top
                here = [f for k in range(first, last) for f in every[k] if _in(f, box(t))]
                cams.append((t["px"], _aim(here, t["px"], W / len(on) / TOP_H) if len(here) >= 3 else t["face"]))
            one = _split(cams, fw, fh, "webcam" + ("s" if len(cams) > 1 else ""))
            if folk and faces:
                gw = one["game"][0]
                one["game"], one["why"] = (gw, fh, _window(faces, gw, fw), 0), one["why"] + " over the people"
            elif twin:
                one["screens"] = [_screen(b, W / ((H - TOP_H) / 2)) for b in boxes]
                one["why"] += " over the screens of two players"
        elif folk and faces:
            cw = int(fh * W / H) // 2 * 2
            one = {"kind": "crop", "fw": fw, "fh": fh, "crop": (cw, fh, _window(faces, cw, fw), 0), "why": "people"}
        elif twin:
            one = {"kind": "stack", "fw": fw, "fh": fh, "screens": [_screen(b, W / (H / 2)) for b in boxes], "why": "the screens of two players"}
        else:
            one = {"kind": "fill", "fw": fw, "fh": fh, "cx": fw / 2, "why": "game"}
        if parts and _alike(parts[-1][1], one, fw):
            continue
        # A webcam that comes or goes shows the moment of the change best; else all of the picture does.
        changed = [pool[i]["px"] for i in set(on) ^ set(parts[-1][2]) if pool[i]["px"]] if parts else []
        parts.append((first, one, on, tuple(v / fw for v in changed[0]) if changed else None))
    if len(parts) == 1:
        return {**parts[0][1], "why": f"{lay.get('why')}: {parts[0][1]['why']}"} if lay["kind"] == "fit" or parts[0][1].get("screens") else None
    tiny, shots = _tiny(video, ss, end), [(0, parts[0][1])]
    taken = lambda k: int(((int((ss + (k + 0.5) * step) * SMALL_FPS) + 0.5) / SMALL_FPS - ss) * FPS) if k < n else len(tiny)
    for i, (first, one, _, where) in enumerate(parts[1:], 1):
        stop = taken(parts[i + 1][0]) - FPS // SMALL_FPS if i + 1 < len(parts) else len(tiny)
        shots.append((max(_change(tiny, shots[-1][0], taken(first), stop, where), shots[-1][0] + 1), one))
    # The title is placed for the part it is on longest.
    ends = [f for f, _ in shots[1:]] + [len(tiny)]
    main = max(zip(shots, ends), key=lambda x: min(x[1], TITLE_SECONDS * FPS) - x[0][0])[0][1]
    return {**main, "shots": shots, "why": f"{len(shots)} shots: " + ", ".join(
        f"{one['kind']} ({one['why']}) from {first / FPS:.1f} s" for first, one in shots)}


def _alike(a: dict, b: dict, fw: int) -> bool:
    """Do two framings look the same, so that a switch between them would only be a jump?"""
    if a["kind"] != b["kind"] or any(bool(a.get(k)) != bool(b.get(k)) for k in ("cam2", "screens")):
        return False
    near = lambda p, q: all(abs(x - y) < fw * 0.03 for x, y in zip(p, q))
    if a["kind"] == "split":
        return all(near(a[k], b[k]) for k in ("cam", "cam2", "game") if a.get(k))
    return a["kind"] != "crop" or near(a["crop"], b["crop"])


def _tiny(video: Path, ss: float, end: float) -> np.ndarray:
    """Every frame of the finished clip, 64 x 36 and grey: made the way render() does it, so the numbers are the same."""
    p = subprocess.run([ffmpeg(), "-v", "error", "-ss", f"{ss:.2f}", "-to", f"{end:.2f}", "-i", str(video), "-an",
                        "-vf", f"fps={FPS},scale=64:36", "-pix_fmt", "gray", "-f", "rawvideo", "-"], capture_output=True, check=True)
    return np.frombuffer(p.stdout, np.uint8).reshape(-1, 36, 64).astype(np.int16)


def _change(tiny: np.ndarray, begin: int, first: int, stop: int, where: tuple | None = None) -> int:
    """The first frame of the new picture. It was first seen near frame `first`; the old picture began at `begin`, the new
    one lasts until `stop`. Fast gameplay jumps as much as a cut does, so this looks for the frame from which on the
    picture is like the new one and no longer like the old one. `where`: look only there (parts of the picture's width)."""
    if where:
        x0, y0, x1, y1 = (int(round(v * tiny.shape[2])) for v in where)
        tiny = tiny[:, y0:max(y1, y0 + 2), x0:max(x1, x0 + 2)]
    around = int(0.4 * FPS)
    lo = max(first - FPS // SMALL_FPS - around, begin + 1, 1)
    hi = min(first + around, stop, len(tiny))
    if hi - lo < 2:
        return min(max(first, 1), len(tiny) - 1)
    before = tiny[max(begin, lo - 5 * FPS):lo]
    after = tiny[hi:min(stop, hi + 5 * FPS)] if hi < min(stop, len(tiny)) else tiny[hi - 1:hi]
    old, new = np.median(before, 0), np.median(after, 0)
    turned = np.abs(tiny[lo:hi] - old).mean((1, 2)) - np.abs(tiny[lo:hi] - new).mean((1, 2))  # grows at the change
    n, total = len(turned), np.cumsum(turned)
    c = np.arange(1, n)
    gain = ((total[-1] - total[:-1]) / (n - c) - total[:-1] / c) * np.sqrt(c * (n - c))
    return lo + 1 + int(gain.argmax())


def _cut_time(video: Path, t0: float, t1: float) -> float:
    """The exact moment of the camera cut between t0 and t1 (s into the video): the biggest jump
    between two consecutive frames."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(t0 * fps))
    prev, best, best_t = None, -1.0, (t0 + t1) / 2
    for k in range(int((t1 - t0) * fps) + 2):
        ok, frame = cap.read()
        if not ok:
            break
        small = cv2.cvtColor(cv2.resize(frame, (160, 90)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        if prev is not None:
            d = float(np.abs(small - prev).mean())
            if d > best:
                best, best_t = d, t0 + k / fps
        prev = small
    cap.release()
    return best_t


def _crop_track(video: Path, ss: float, to: float | None, fw: int, cw: int,
                step: float = 0.5) -> list[tuple[float, int]]:
    """For footage that cuts between camera shots (a podcast showing whoever talks): where the 9:16
    crop should sit in each shot, as [(start s from ss, crop left x)]. One entry = a single shot."""
    dur = ((to or _duration(video)) - ss)
    n = int(min(360, max(dur / step, 1)))
    boxes, _, _ = _faces(video, ss, to, n)
    pts = [(dur * (k + 0.5) / n, b[0] + b[2] / 2) for k, b in enumerate(boxes) if b is not None]
    if not pts:
        return []
    shots = [[0.0, [pts[0][1]]]]  # [start, face centres seen in this shot]
    pending: list[tuple[float, float]] = []
    for t, x in pts[1:]:
        cur = float(np.median(shots[-1][1]))
        if abs(x - cur) <= fw * 0.12:
            shots[-1][1].append(x)
            pending = []
            continue
        pending.append((t, x))
        # A new shot needs its face in the new place for 2 samples in a row (not a quick head turn).
        if len(pending) >= 2 and abs(pending[-1][1] - pending[0][1]) <= fw * 0.06:
            prev_t = max(pending[0][0] - dur / n, 0.0)
            start = _cut_time(video, ss + prev_t, ss + pending[0][0]) - ss
            shots.append([max(start, 0.0), [x for _, x in pending]])
            pending = []
    track = []
    for start, xs in shots:
        left = int(min(max(float(np.median(xs)) - cw / 2, 0), fw - cw)) // 2 * 2
        if track and abs(left - track[-1][1]) < fw * 0.05:
            continue  # same place as the previous shot: keep one crop
        track.append((round(start, 2), left))
    return track


def _x_expr(track: list[tuple[float, int]]) -> str:
    """ffmpeg crop x that jumps to each shot's position at its cut (commas escaped for the graph)."""
    expr = str(track[-1][1])
    for (t, left), (t_next, _) in reversed(list(zip(track, track[1:]))):
        expr = f"if(lt(t\\,{t_next:.2f})\\,{left}\\,{expr})"
    return expr


def _stacked(screens: list[tuple], height: int) -> str:
    """ffmpeg filters that put two screens one above the other, `height` in all, with a thin line between them."""
    each = height // 2
    return "split[a0][a1];" + "".join(
        f"[a{k}]crop={w}:{h}:{x}:{y},scale={W}:{each}:force_original_aspect_ratio=increase,crop={W}:{each}[b{k}];"
        for k, (w, h, x, y) in enumerate(screens)) + f"[b0][b1]vstack=inputs=2,drawbox=x=0:y={each - 3}:w={W}:h=6:color=white:t=fill"


def _filter(lay: dict, at: float | None = None) -> tuple[str, int]:
    """ffmpeg filtergraph producing [base]; returns (graph, subtitle_y). The title goes on the seam
    between the bands in split layout (so it doesn't cover the face), near the top otherwise.
    `at`: build it for a single frame at that time (s from the clip start), for the cover image."""
    if lay.get("shots"):
        shots = lay["shots"]
        if at is not None:
            return _filter(next(one for first, one in reversed(shots) if first <= max(at, 0) * FPS), at)
        graph, sub_y = f"[0:v]fps={FPS},split={len(shots)}" + "".join(f"[i{k}]" for k in range(len(shots))), SUB_LOW
        for k, (first, one) in enumerate(shots):
            g, y = _filter(one)
            g = g.removeprefix(f"[0:v]fps={FPS},").removesuffix("[base]") + ",setsar=1[base]"
            stop = f":end_frame={shots[k + 1][0]}" if k + 1 < len(shots) else ""
            graph += f";[i{k}]trim=start_frame={first}{stop},setpts=PTS-STARTPTS," + _re.sub(r"\[(\w+)\]", rf"[\1_{k}]", g)
            sub_y = min(sub_y, y)  # the subtitles stay in one place
        return graph + ";" + "".join(f"[base_{k}]" for k in range(len(shots))) + f"concat=n={len(shots)}:v=1:a=0[base]", sub_y
    if lay["kind"] == "split":
        bw, bh, bx, by = lay["cam"]
        gw, gh, gx, gy = lay["game"]
        if lay.get("cam2"):  # two webcams side by side, a thin line between them
            half, line, w2 = W // 2, 6, lay["cam2"]
            top = ("[s0]split[c0][c1];" + "".join(
                f"[c{k}]crop={w}:{h}:{x}:{y},scale={half}:{TOP_H}:force_original_aspect_ratio=increase,crop={half}:{TOP_H}[h{k}];"
                for k, (w, h, x, y) in enumerate((lay["cam"], w2)))
                + f"[h0][h1]hstack=inputs=2,drawbox=x={half - line // 2}:y=0:w={line}:h={TOP_H}:color=white:t=fill[top];")
        elif bw / bh < W / TOP_H * 0.95:  # portrait camera: its sides are filled with a blurred copy
            top = (f"[s0]crop={bw}:{bh}:{bx}:{by},split[c0][c1];"
                   f"[c0]scale={W}:{TOP_H}:force_original_aspect_ratio=increase,crop={W}:{TOP_H},gblur=sigma=36,"
                   f"eq=brightness=-0.06[side];[c1]scale=-2:{TOP_H}[face];[side][face]overlay=(W-w)/2:0[top];")
        else:
            top = (f"[s0]crop={bw}:{bh}:{bx}:{by},scale={W}:{TOP_H}:force_original_aspect_ratio=increase,"
                   f"crop={W}:{TOP_H}[top];")
        bottom = _stacked(lay["screens"], H - TOP_H) if lay.get("screens") else \
            f"crop={gw}:{gh}:{gx}:{gy},scale={W}:{H - TOP_H}:force_original_aspect_ratio=increase,crop={W}:{H - TOP_H}"
        return f"[0:v]fps={FPS},split[s0][s1];{top}[s1]{bottom}[bot];[top][bot]vstack=inputs=2[base]", TOP_H + 2 * SUB_GAP
    if lay["kind"] == "stack":
        return f"[0:v]fps={FPS},{_stacked(lay['screens'], H)}[base]", SUB_LOW
    if lay["kind"] == "crop":
        cw, ch, cx, cy = lay["crop"]
        if lay.get("track") and at is not None:  # one frame: the crop of the shot showing then
            x = next((left for t, left in reversed(lay["track"]) if t <= at), lay["track"][0][1])
        else:
            x = _x_expr(lay["track"]) if lay.get("track") else cx
        return f"[0:v]fps={FPS},crop={cw}:{ch}:{x}:{cy},scale={W}:{H}[base]", SUB_LOW
    if lay["kind"] == "fit":
        return (f"[0:v]fps={FPS},split[b0][f0];[b0]scale=-2:{H},crop={W}:{H},gblur=sigma=36,eq=brightness=-0.12[bg];"
                f"[f0]scale={W}:-2[fg];[bg][fg]overlay=0:{FIT_Y}[base]"), FIT_Y + W * lay["fh"] // lay["fw"] + SUB_GAP
    # No usable face cam: fill the whole phone screen with a 9:16 crop of the gameplay
    # (centred, where the action and crosshair usually are).
    fw, fh = lay["fw"], lay["fh"]
    cw = min(fw, int(fh * W / H) // 2 * 2)
    left = int(min(max(lay.get("cx", fw / 2) - cw / 2, 0), fw - cw))
    return f"[0:v]fps={FPS},crop={cw}:{fh}:{left}:0,scale={W}:{H}[base]", SUB_LOW


# ---------- subtitles ----------

def _ts(t: float) -> str:
    t = max(t, 0)
    cs = int(round(t * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _esc(s: str) -> str:
    return s.replace("\\", "").replace("{", "(").replace("}", ")")


TITLE_WIDTH = W - 200  # widest title line; the app's buttons and the screen edges stay clear


def _balance(words: list[str], n: int, measure=len) -> list[str]:
    """Split words into n lines with the longest line as short as possible (no lone last word)."""
    from itertools import combinations
    if n <= 1 or len(words) <= n:
        return [" ".join(words)] if n <= 1 else words
    best, best_w = [], None
    for cuts in combinations(range(1, len(words)), n - 1):
        b = (0, *cuts, len(words))
        lines = [" ".join(words[b[i]:b[i + 1]]) for i in range(n)]
        w = max(map(measure, lines))
        if best_w is None or w < best_w:
            best, best_w = lines, w
    return best


def title_png(hook: str, path: Path) -> tuple[int, int] | None:
    """The on-screen title as a PNG: black bold text on white boxes with rounded corners, one box per
    line hugging it (the look nearly every winning clip uses). As few lines as fit, then as big as
    fits. None when Pillow or a bold font isn't available."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return None
    font_file, words = _font()[1], hook.split()
    if not font_file or not words:
        return None
    for n, size in ((1, 66), (2, 66), (2, 60), (2, 54), (3, 60), (3, 54), (3, 48), (4, 44)):
        font = ImageFont.truetype(font_file, size)
        lines = _balance(words, n, font.getlength)
        if max(map(font.getlength, lines)) <= TITLE_WIDTH:
            break
    pad_x, pad_y, radius = 30, 13, 26
    asc, desc = font.getmetrics()
    line_h = asc + desc + pad_y * 2
    widths = [min(int(font.getlength(ln)) + pad_x * 2, W - 60) for ln in lines]
    w, h = max(widths), line_h * len(lines)
    img = Image.new("RGBA", (w + 8, h + 8), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    for i, lw in enumerate(widths):
        x0, y0 = 4 + (w - lw) // 2, 4 + i * line_h
        # Boxes overlap a little so the lines read as one shape.
        d.rounded_rectangle((x0, y0 - (6 if i else 0), x0 + lw, y0 + line_h + (6 if i < len(lines) - 1 else 0)),
                            radius=radius, fill=(255, 255, 255, 255))
    for i, ln in enumerate(lines):
        d.text((4 + w / 2, 4 + i * line_h + pad_y), ln, font=font, fill=(0, 0, 0, 255), anchor="ma")
    img.save(path)
    return img.size


# Subtitle looks. Colours are ASS &HBBGGRR (blue-green-red). The word being said is "active"; punch
# words (the 2-5 words that carry the moment, picked by Claude) are coloured all the time and grow more.
YELLOW, GREEN, RED, WHITE = "&H00E5FF&", "&H5AFF2E&", "&H3B3BFF&", "&HFFFFFF&"
SUB_STYLES = {
    # the original look: 3 words, yellow active word; punch words green
    "classic": {"size": 86, "outline": 7, "per": 3, "chars": 16, "active": YELLOW, "punch": GREEN,
                "grow": 112, "punch_grow": 125},
    # 2 words at a time, bigger; white text, yellow active word, punch words green and much bigger
    "hormozi": {"size": 96, "outline": 8, "per": 2, "chars": 14, "active": YELLOW, "punch": GREEN,
                "grow": 115, "punch_grow": 135},
    # one big word at a time; punch words red and bigger
    "bold": {"size": 124, "outline": 10, "per": 1, "chars": 99, "active": WHITE, "punch": RED,
             "grow": 118, "punch_grow": 140},
}


def _punch_index(words: list[dict], punch) -> set[int]:
    """Indexes of the words that are part of a punch word/phrase."""
    import re
    norm = [" ".join(re.findall(r"[a-z0-9']+", w["word"].lower())) for w in words]
    hot: set[int] = set()
    for p in punch or []:
        toks = re.findall(r"[a-z0-9']+", str(p).lower())
        n = len(toks)
        for i in range(len(words) - n + 1):
            if n and norm[i:i + n] == toks:
                hot.update(range(i, i + n))
    return hot


def write_ass(words: list[dict], hook: str, sub_y: int, path: Path, hook_y: int | None = None,
              duration: float = 0, pop: bool = True, style: str = "classic", punch=(), mask: bool = False) -> None:
    st = SUB_STYLES.get(style) or SUB_STYLES["classic"]
    font = _font()[0]
    hot = _punch_index(words, punch)  # before masking, so punch words still match
    if mask:
        words = [{**w, "word": mask_swears(w["word"])} for w in words]
        hook = mask_swears(hook)
    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {W}
PlayResY: {H}
WrapStyle: 2

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Sub,{font},{st['size']},&H00FFFFFF,&H00FFFFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,{st['outline']},2,5,60,60,0,1
Style: Hook,{font},64,&H00000000,&H00000000,&H00FFFFFF,&H00FFFFFF,-1,0,0,0,100,100,0,0,3,18,0,8,70,70,90,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    if hook:  # title bar for the first seconds, wrapped to fit the frame
        pos = f"\\an5\\pos({W // 2},{hook_y})" if hook_y else ""
        lines = next((ls for n in (1, 2, 3, 4) if max(map(len, ls := _balance(_esc(hook).split(), n))) <= 26), ls)
        text, size = r"\N".join(lines), 56
        end = min(max(duration, max((w["end"] for w in words), default=0) + 0.5, 3.2), TITLE_SECONDS)
        ev.append(f"Dialogue: 1,{_ts(0)},{_ts(end)},Hook,,0,0,0,,{{{pos}\\fs{size}\\fad(0,400)}}{text}")
    # Group words into short chunks (style's max words / chars), never across the end of a sentence; highlight the word
    # being said. Commas and full stops only tell where to split: on screen they would be clutter.
    ends = [bool(_re.search(r"[.!?…]$", w["word"])) for w in words]
    words = [{**w, "word": _re.sub(r"[.,;:…]+$", "", w["word"]) or w["word"]} for w in words]
    chunks, cur = [], []
    for k, w in enumerate(words):
        if cur and (len(cur) >= st["per"] or len(" ".join(words[x]["word"] for x in cur + [k])) > st["chars"]
                    or w["start"] - words[cur[-1]]["end"] > 0.6 or ends[cur[-1]]):
            chunks.append(cur)
            cur = []
        cur.append(k)
    if cur:
        chunks.append(cur)

    def active(k: int) -> str:
        colour, grow = (st["punch"], st["punch_grow"]) if k in hot else (st["active"], st["grow"])
        if pop:
            return f"{{\\c{colour}\\fscx85\\fscy85\\t(0,90,\\fscx{grow}\\fscy{grow})}}"
        return f"{{\\c{colour}\\fscx{grow}\\fscy{grow}}}"

    # One event per spoken word; every event ends exactly when the next one starts, so two
    # subtitle lines are never on screen together (no lingering previous sentence).
    subs = []
    for ch in chunks:
        for i, k in enumerate(ch):
            w = words[k]
            text = " ".join(
                (active(x) + _esc(words[x]["word"].upper()) + "{\\r}") if j == i
                else (f"{{\\c{st['punch']}}}" + _esc(words[x]["word"].upper()) + "{\\r}") if x in hot
                else _esc(words[x]["word"].upper()) for j, x in enumerate(ch))
            end = words[ch[i + 1]]["start"] if i + 1 < len(ch) else w["end"] + 0.12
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


def label_png(text: str, path: Path) -> tuple[int, int] | None:
    """A small label ("#ad") as a PNG: white on a see-through dark pill."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError:
        return None
    font_file = _font()[1]
    if not font_file or not text.strip():
        return None
    font = ImageFont.truetype(font_file, 34)
    asc, desc = font.getmetrics()
    w, h = int(font.getlength(text)) + 36, asc + desc + 14
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((0, 0, w - 1, h - 1), radius=h // 2, fill=(0, 0, 0, 150))
    d.text((w / 2, 7), text, font=font, fill=(255, 255, 255, 255), anchor="ma")
    img.save(path)
    return img.size


def render(src: Path, words: list[dict], hook: str, out: Path, ss: float = 0, to: float | None = None,
           pop: bool = True, style: str = "classic", punch=(), mask: bool = True,
           cover_at: float | None = None, label: str = "", plain: bool = False,
           max_mb: float = 46, lay: dict | None = None) -> dict:
    """Render [ss, to] of src. `words` must already be relative to ss. `hook`: the title, on screen for
    the first TITLE_SECONDS. `style`: a SUB_STYLES name; `punch`: words/phrases to highlight in the subtitles;
    `mask`: hide swear words in the text; `label`: small text in the corner for the first seconds
    ("#ad"); `plain`: the safe "fit" framing; `max_mb`: Telegram takes 50 MB at most, so long clips get
    a lower bitrate; `lay`: the layout() when it is already known. `cover_at` (s from ss): also save a cover image (that frame + the title) as <out>.jpg."""
    lay = lay or layout(src, ss, to)
    if plain:
        lay = _plain(lay)
    graph, sub_y = _filter(lay)
    ass = out.with_suffix(".ass")
    png, tag = out.with_name(out.stem + "_title.png"), out.with_name(out.stem + "_label.png")
    if mask:
        hook = mask_swears(hook)
    size = title_png(hook, png)
    split = lay["kind"] == "split"
    if split and size:
        sub_y = TOP_H + size[1] // 2 + SUB_GAP
    write_ass(words, "" if size else hook, sub_y, ass, hook_y=TOP_H if split else None,
              duration=(to - ss) if to else _duration(src) - ss, pop=pop, style=style, punch=punch, mask=mask)
    # Run from the clip's folder so the ass= path needs no Windows drive-letter escaping.
    graph += f";[base]ass={ass.name}[v0]"
    inputs: list[str] = []
    last = 0
    for path, dims, x, y, stay in (
            (png, size, "(W-w)/2", TOP_H - size[1] // 2 if split and size else TITLE_TOP, TITLE_SECONDS),
            (tag, label_png(label, tag) if label else None, "36", 150, AD_SECONDS)):
        if dims:  # a still picture shown for `stay` seconds, fading out at the end
            inputs += ["-loop", "1", "-framerate", str(FPS), "-t", str(stay), "-i", path.name]
            last += 1
            graph += (f";[{last}:v]format=rgba,fade=t=out:st={stay - 0.4:.1f}:d=0.4:alpha=1[p{last}]"
                      f";[v{last - 1}][p{last}]overlay=x={x}:y={y}:eof_action=pass[v{last}]")
    trim = ["-ss", f"{ss:.2f}"] + (["-to", f"{to:.2f}"] if to else [])
    seconds = max((to or _duration(src)) - ss, 1)
    kbps = int(min(max_mb * 8000 / seconds - 200, 14000))
    _encode([ffmpeg(), "-y", "-v", "error", *trim, "-i", str(src.resolve()), *inputs, "-filter_complex", graph,
             "-map", f"[v{last}]", "-map", "0:a:0?"], 21, "medium",
            ["-maxrate", f"{kbps}k", "-bufsize", f"{kbps * 2}k", "-r", str(FPS), "-g", str(2 * FPS), "-af", LOUDNORM, "-c:a", "aac", "-b:a", "160k", "-ar", "48000",
             "-movflags", "+faststart", out.name],
            cwd=str(out.parent))
    info = {k: v for k, v in lay.items() if k in ("kind", "cam", "cam2", "game", "screens", "crop", "track", "why")}
    if cover_at is not None:
        try:
            info["cover"] = str(cover(src, lay, ss + cover_at, cover_at, png if size else None,
                                      out.with_suffix(".jpg")))
        except Exception as e:  # a cover is a bonus: never lose the clip over it
            info["cover_error"] = str(e)[:200]
    for f in (png, tag, ass):
        f.unlink(missing_ok=True)
    return info


def _plain(lay: dict) -> dict:
    """The "fit" layout for this footage: all of the picture, nothing cut off."""
    return {"kind": "fit", "fw": lay["fw"], "fh": lay["fh"], "why": "safe framing asked for"}


def look(lay: dict) -> str:
    """How a clip with this framing is meant to look, in words for the last check."""
    if lay.get("shots"):
        return "The framing changes with the picture. " + " ".join(
            f"From second {first / FPS:.0f}: {look(one)[0].lower()}{look(one)[1:]}" for first, one in lay["shots"])
    below = "the screens of the two players the broadcast follows, one above the other" if lay.get("screens") else "the main picture"
    return {"split": f"Two webcams side by side on top (the streamer, and the player or friend on screen), {below} below."
                     if lay.get("cam2") else f"The streamer's webcam on top, {below} below.",
            "stack": "The screens of the two players the broadcast follows, one above the other.",
            "crop": "The person on camera fills the screen.",
            "fill": "The game fills the screen, because no webcam is on screen here.",
            "fit": "The whole picture of the stream in the middle, blurred above and below."}[lay["kind"]]


def _sharpness(path: Path) -> float:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    return float(cv2.Laplacian(img, cv2.CV_64F).var()) if img is not None else -1.0


def cover(src: Path, lay: dict, t_src: float, t_clip: float, title: Path | None, out: Path) -> Path:
    """A 1080x1920 cover: the sharpest of a few frames around t (same framing as the clip), with the
    title box in the upper third. For the Reels grid / Shorts thumbnail."""
    best, best_s = None, -1.0
    tmp = []
    for k, d in enumerate((-0.6, -0.3, 0.0, 0.3, 0.6)):
        t = max(t_src + d, 0.0)
        p = out.with_name(f"{out.stem}_c{k}.jpg")
        graph, _ = _filter(lay, at=max(t_clip + d, 0.0))
        run([ffmpeg(), "-y", "-v", "error", "-ss", f"{t:.2f}", "-i", str(src.resolve()), "-frames:v", "1",
             "-filter_complex", graph, "-map", "[base]", "-q:v", "3", str(p.resolve())])
        tmp.append(p)
        s = _sharpness(p)
        if s > best_s:
            best, best_s = p, s
    if title is not None:
        run([ffmpeg(), "-y", "-v", "error", "-i", str(best.resolve()), "-i", str(title.resolve()),
             "-filter_complex", f"[0:v][1:v]overlay=x=(W-w)/2:y={H // 4}-h/2", "-q:v", "2",
             str(out.resolve())])
    else:
        best.replace(out)
    for p in tmp:
        p.unlink(missing_ok=True)
    return out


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
