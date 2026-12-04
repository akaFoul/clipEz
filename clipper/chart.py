"""One picture per VOD: every signal over the whole stream, with the chosen clips marked, so a glance
in Telegram shows why each clip was picked (and what loud parts were passed over)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .tools import hms

W, H = 1400, 640
PAD_L, PAD_R, PAD_T, PAD_B = 60, 20, 60, 60
COLOURS = {"loudness": (150, 150, 150), "chat": (66, 133, 244), "viewer clips": (255, 140, 0),
           "most replayed": (171, 71, 188), "motion": (52, 168, 83)}


def _font(size: int):
    from PIL import ImageFont
    for f in ("C:/Windows/Fonts/arialbd.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
              "/System/Library/Fonts/Supplemental/Arial Bold.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw(curves: dict[str, np.ndarray], clips: list[dict], title: str, out: Path) -> Path | None:
    """curves: name -> z-score per second (signals.curves). clips: dicts with absolute start/end and a
    score. None when Pillow is missing or there is nothing to draw."""
    try:
        from PIL import Image, ImageDraw
    except ImportError:
        return None
    n = max((len(v) for v in curves.values()), default=0)
    if n < 60:
        return None
    img = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(img)
    pw, ph = W - PAD_L - PAD_R, H - PAD_T - PAD_B
    lo, hi = -1.5, 5.0

    def x(sec: float) -> float:
        return PAD_L + pw * sec / n

    def y(z: float) -> float:
        return PAD_T + ph * (1 - (min(max(z, lo), hi) - lo) / (hi - lo))

    for k, c in enumerate(clips, 1):  # chosen clips: shaded bands, numbered like the Telegram messages
        x0, x1 = x(c["start"]), max(x(c["end"]), x(c["start"]) + 3)
        d.rectangle((x0, PAD_T, x1, PAD_T + ph), fill=(255, 236, 179))
        d.text((x0, PAD_T - 22), f"#{k}", fill=(180, 90, 0), font=_font(16))
    d.line((PAD_L, y(0), PAD_L + pw, y(0)), fill=(220, 220, 220))
    bins = pw // 2  # one point per 2 px: the max within that slice, so short spikes stay visible
    smooth = max(5, n // bins)  # seconds averaged first, so second-to-second noise doesn't fill the chart
    for name, v in curves.items():
        v = np.asarray(v, dtype=np.float32)
        v = np.convolve(np.pad(v, (smooth // 2, smooth - 1 - smooth // 2), mode="edge"),
                        np.ones(smooth) / smooth, mode="valid")
        edges = np.linspace(0, len(v), bins + 1).astype(int)
        pts = [(PAD_L + 2 * i, y(float(v[a:max(b, a + 1)].max()))) for i, (a, b) in enumerate(zip(edges, edges[1:]))
               if a < len(v)]
        if len(pts) > 1:
            d.line(pts, fill=COLOURS.get(name, (0, 0, 0)), width=2 if name != "loudness" else 1)
    for k in range(5):  # time axis
        sec = n * k / 4
        d.text((x(sec) - 25, PAD_T + ph + 10), hms(sec), fill=(80, 80, 80), font=_font(15))
    d.text((PAD_L, 14), title[:110], fill=(20, 20, 20), font=_font(20))
    lx = PAD_L
    for name in curves:  # legend
        d.rectangle((lx, H - 24, lx + 14, H - 10), fill=COLOURS.get(name, (0, 0, 0)))
        d.text((lx + 20, H - 27), name, fill=(60, 60, 60), font=_font(15))
        lx += 30 + int(d.textlength(name, font=_font(15)))
    d.rectangle((lx, H - 24, lx + 14, H - 10), fill=(255, 236, 179))
    d.text((lx + 20, H - 27), "chosen clips", fill=(60, 60, 60), font=_font(15))
    img.save(out)
    return out
