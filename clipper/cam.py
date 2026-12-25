"""Find the streamer's camera box on a gameplay stream.

A camera overlay is a rectangle whose edges stay in exactly the same place while the game behind it
keeps changing. So: look at frames spread over the clip, keep the edges that are there in most of them,
and pick the rectangle around the face whose four sides are best covered by such edges. Streamers cut
out with a green screen have no box; then the caller frames the face itself.
"""
from __future__ import annotations

import numpy as np

EDGE = 7.0        # brightness step (0-255) that counts as an edge
KEEP = 0.35       # an edge must be there in at least 65% of the frames
MIN_SCORE = 0.58  # how much of the outline must be covered by lasting edges
FRAME_SIDE = 0.8  # a side that is the edge of the video itself: no line to see, but a likely place


def _lasting(gray: np.ndarray, axis: int) -> np.ndarray:
    """1 where a brightness step along `axis` is present in most frames. gray: (frames, h, w)."""
    g = gray.astype(np.int16)
    # Step over 2 pixels: overlays are scaled, so their border is often blurred across two.
    d = np.abs(g[:, :, 2:] - g[:, :, :-2]) if axis == 2 else np.abs(g[:, 2:, :] - g[:, :-2, :])
    kept = np.quantile(d, KEEP, axis=0) >= EDGE
    out = np.zeros(gray.shape[1:], np.float32)
    if axis == 2:
        out[:, 1:-1] = kept
    else:
        out[1:-1, :] = kept
    return out


def _widen(m: np.ndarray, axis: int) -> np.ndarray:
    """A line may sit one pixel to either side (compression, rounding)."""
    out = m.copy()
    a, b = [slice(None)] * 2, [slice(None)] * 2
    a[axis], b[axis] = slice(1, None), slice(None, -1)
    out[tuple(a)] = np.maximum(out[tuple(a)], m[tuple(b)])
    out[tuple(b)] = np.maximum(out[tuple(b)], m[tuple(a)])
    return out


def _best_lines(cover: np.ndarray, lo: int, hi: int, n: int = 14) -> list[int]:
    """The `n` best-covered positions in [lo, hi), at least 3 apart."""
    if hi <= lo:
        return []
    c, out = cover[lo:hi].copy(), []
    while len(out) < n and c.max(initial=0) > 0.25:
        k = int(c.argmax())
        out.append(lo + k)
        c[max(0, k - 2):k + 3] = 0
    return out


def lines(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The lasting vertical and horizontal edges of these frames (frames, h, w)."""
    return _widen(_lasting(gray, 2), 1), _widen(_lasting(gray, 1), 0)


def find(edges: tuple[np.ndarray, np.ndarray], face: tuple[float, float, float, float],
         others: list[tuple[float, float]] | None = None) -> tuple[tuple[int, int, int, int], float] | None:
    """edges: from `lines`, face: (x, y, w, h) in the same pixels.
    Returns ((x0, y0, x1, y1), score) of the camera box around the face, or None.
    `others` (when cameras are compared by size): the middles of the other faces. No box may hold one of those, and
    of boxes that fit about equally well the largest counts: a tree or shelf in the room also makes a line."""
    vert, horiz = edges
    H, W = vert.shape
    fx, fy, fw, fh = face
    cx, cy = fx + fw / 2, fy + fh / 2
    # Coverage of candidate lines, measured next to the face (every side of the box passes it).
    y0, y1 = int(max(0, fy)), int(min(H, fy + fh))
    x0, x1 = int(max(0, fx)), int(min(W, fx + fw))
    if y1 - y0 < 4 or x1 - x0 < 4:
        return None
    cols, rows = vert[y0:y1].mean(0), horiz[:, x0:x1].mean(1)
    reach_x, reach_y = int(min(W * 0.45, fw * 7)), int(min(H * 0.6, fh * 6))
    L = _best_lines(cols, max(1, int(cx - reach_x)), int(fx + fw * 0.1))
    R = _best_lines(cols, int(fx + fw * 0.9), min(W - 1, int(cx + reach_x)))
    T = _best_lines(rows, max(1, int(cy - reach_y)), int(fy + fh * 0.15))
    B = _best_lines(rows, int(fy + fh * 0.9), min(H - 1, int(cy + reach_y)))
    L += [0] if cx - reach_x <= 1 else []
    T += [0] if cy - reach_y <= 1 else []
    R += [W] if cx + reach_x >= W - 1 else []
    B += [H] if cy + reach_y >= H - 1 else []
    # Summed-area tables make each side's coverage a subtraction.
    sv = np.vstack([np.zeros((1, W), np.float32), np.cumsum(vert, 0)])
    sh = np.hstack([np.zeros((H, 1), np.float32), np.cumsum(horiz, 1)])
    best, fits = None, []
    for t in T:
        for b in B:
            h = b - t
            if not (fh * 1.5 <= h <= H * 0.75):
                continue
            left = {l: FRAME_SIDE if l == 0 else float(sv[b, l] - sv[t, l]) / h for l in L}
            right = {r: FRAME_SIDE if r == W else float(sv[b, r] - sv[t, r]) / h for r in R}
            for l, sl in left.items():
                for r, sr in right.items():
                    w = r - l
                    if not (fw * 1.5 <= w <= W * 0.6 and 0.45 <= w / h <= 2.4):
                        continue
                    st = FRAME_SIDE if t == 0 else float(sh[t, r] - sh[t, l]) / w
                    sb = FRAME_SIDE if b == H else float(sh[b, r] - sh[b, l]) / w
                    sides = (sl, sr, st, sb)
                    # Every side must be real: a shelf in the room covers one or two sides, not four.
                    score = 0.6 * sum(sides) / 4 + 0.4 * min(sides)
                    # A box hugging the face is usually a poster or window behind the streamer.
                    score -= 0.05 * (w < fw * 2) + 0.05 * (h < fh * 1.9)
                    if others is not None:
                        if any(l < x < r and t < y < b for x, y in others):
                            continue
                        fits.append(((l, t, r, b), score))
                    if best is None or score > best[1]:
                        best = ((l, t, r, b), score)
    if not best or best[1] < MIN_SCORE:
        return None
    if others is None:
        return best
    good = [f for f in fits if f[1] >= max(best[1] - 0.05, MIN_SCORE)]
    size = lambda f: (f[0][2] - f[0][0]) * (f[0][3] - f[0][1])
    # Of the boxes about as large as the largest, the clearest: else a strip of the game or a banner comes along.
    return max((f for f in good if size(f) >= 0.85 * max(map(size, good))), key=lambda f: f[1])


def outline(gray: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """For each frame, how much of the box's outline (0-1) shows as a line. gray: (frames, h, w).
    When the streamer switches to a scene without the camera, the outline goes with it."""
    _, H, W = gray.shape
    x0, y0, x1, y1 = box
    g, sides = gray.astype(np.int16), []
    for x in (x0, x1):
        if 3 <= x <= W - 4:
            strip = g[:, y0:y1, x - 3:x + 4]
            sides.append((np.abs(strip[:, :, 2:] - strip[:, :, :-2]).max(2) >= EDGE).mean(1))
    for y in (y0, y1):
        if 3 <= y <= H - 4:
            strip = g[:, y - 3:y + 4, x0:x1]
            sides.append((np.abs(strip[:, 2:, :] - strip[:, :-2, :]).max(1) >= EDGE).mean(1))
    return np.mean(sides, axis=0) if sides else np.ones(len(gray))


def same_room(gray: np.ndarray, box: tuple[int, int, int, int], seen: list[bool]) -> list[bool]:
    """For each frame: does the picture in the box look like in the frames where its face was `seen`? A streamer moves,
    but the room behind doesn't; a web page or the game in the same place looks different, whatever lines it has."""
    x0, y0, x1, y1 = box
    small = gray[:, y0:y1:4, x0:x1:4].astype(np.float32)
    usual = np.median(small[np.array(seen)], axis=0)
    near = np.abs(small - usual).mean((1, 2)) < 12
    a, b = small - small.mean((1, 2), keepdims=True), usual - usual.mean()
    alike = (a * b).mean((1, 2)) / (small.std((1, 2)) * usual.std() + 1e-3) > 0.5
    return (near | alike).tolist()


# ---------- two screens side by side ----------

STRIP = 8  # the strip between them is at least this wide (12 and 17 pixels of 960 on the streams we saw)
STILL = 6  # and changes by less than this from one frame to the next (1 to 4 on those streams, 11 or more elsewhere)


def divider(gray: np.ndarray) -> np.ndarray:
    """For each frame: does a strip run down the middle of the picture, with a straight line on either side?"""
    _, H, W = gray.shape
    x0, x1 = int(W * 0.42), int(W * 0.58)
    g = gray[:, int(H * 0.34):int(H * 0.66), x0 - 1:x1 + 1].astype(np.int16)
    cover = (np.abs(g[:, :, 2:] - g[:, :, :-2]) >= EDGE).mean(1)  # (frames, columns)
    out = []
    for c in cover:
        at = np.flatnonzero(c >= 0.75)
        out.append(any(STRIP <= b - a <= W * 0.06 for i, a in enumerate(at) for b in at[i + 1:]))
    return np.array(out, bool)


def middle_stays(gray: np.ndarray) -> list[bool]:
    """For each frame: does the very middle of the picture look as in the frame before? The strip between two screens
    does, until the scene changes."""
    _, H, W = gray.shape
    middle = gray[:, int(H * 0.34):int(H * 0.66), W // 2 - 2:W // 2 + 3].astype(np.int16)
    return [False] + (np.abs(np.diff(middle, axis=0)).mean((1, 2)) <= STILL).tolist()


def twins(gray: np.ndarray) -> tuple[float, tuple[int, int, int, int], tuple[int, int, int, int]] | None:
    """The two pictures of the same size that a broadcast shows side by side when it follows two players at once:
    (how clear they are, left box, right box). gray: frames that show them. A webcam may cover a part of either.
    Shelves and brick walls make such lines too, when a player stands still. But the two screens fill the width of the
    picture, with the same margin left and right, and the strip between them is smooth."""
    vert, horiz = lines(gray)
    H, W = vert.shape
    lo, hi = int(W * 0.42), int(W * 0.58)
    sv = np.vstack([np.zeros((1, W), np.float32), np.cumsum(vert, 0)])
    sh = np.hstack([np.zeros((H, 1), np.float32), np.cumsum(horiz, 1)])
    rows = np.maximum(horiz[:, int(W * 0.1):lo].mean(1), horiz[:, hi:int(W * 0.9)].mean(1))
    rows[[0, -1]] = FRAME_SIDE
    best = None
    for t in [y for y in [0, *_best_lines(rows, 1, int(H * 0.45), 8)] if rows[y] >= 0.5]:
        for b in [y for y in [H - 1, *_best_lines(rows, int(H * 0.55), H - 1, 8)] if rows[y] >= 0.5]:
            cols = (sv[b] - sv[t]) / (b - t)
            cols[[0, 1, -2, -1]] = FRAME_SIDE
            inner = [x for x in _best_lines(cols, lo, hi, 8) if cols[x] >= 0.6]
            for r1, l2 in ((x, y) for x in inner for y in inner if STRIP <= y - x <= W * 0.06):
                if abs((r1 + l2) / 2 - W / 2) > W * 0.012 or horiz[t + 4:b - 4, r1 + 3:l2 - 2].max(1, initial=0).mean() > 0.3:
                    continue
                w = np.arange(int((b - t) * 1.6), int((b - t) * 1.95) + 1)  # two 16:9 pictures
                w = w[(w <= r1) & (w < W - l2) & (w >= W * 0.45)]
                if not len(w):
                    continue
                left, right = cols[r1 - w], cols[l2 + w]
                flat = [np.maximum(sh[y, r1] - sh[y, r1 - w], sh[y, l2 + w] - sh[y, l2]) / w if 0 < y < H - 1 else
                        np.full(len(w), FRAME_SIDE) for y in (t, b)]
                sides = np.stack([np.full(len(w), cols[r1]), np.full(len(w), cols[l2]), np.maximum(left, right), *flat])
                score = 0.6 * sides.mean(0) + 0.4 * sides.min(0) + 0.05 * np.minimum(left, right)
                k = int(score.argmax())
                if best is None or score[k] > best[0]:
                    best = float(score[k]), (int(r1 - w[k]), t, int(r1), b), (int(l2), t, int(l2 + w[k]), b)
    return best if best and best[0] >= 0.85 else None


def live(gray: np.ndarray, left: tuple, right: tuple) -> bool:
    """Do both pictures move while the strip between them stands still? gray: frames that follow each other. A player in
    the middle of one picture, or a menu with two columns, makes the same lines as two screens. But there the strip moves
    with the rest, or the pictures hardly move (by 8 at most, in real ones by 20 or more)."""
    moves = np.abs(np.diff(gray.astype(np.int16), axis=0))
    moves = moves[moves.any((1, 2)), left[1] + 4:left[3] - 4]  # a short clip is sampled so densely that frames come twice
    part = lambda x0, x1: float(np.median(moves[:, :, x0:x1].mean((1, 2))))
    return len(moves) > 0 and part(left[2] + 3, right[0] - 2) <= STILL and min(part(left[0], left[2]), part(right[0], right[2])) >= 12


def shows_twins(gray: np.ndarray, left: tuple, right: tuple, sure: list[bool]) -> list[bool]:
    """For each frame: are the two pictures there? Then the strip between them looks as it does in the frames where they
    are for `sure`, and there are lines on both sides of it or along the top and bottom."""
    (x0, y0, x1, y1), (x2, _, x3, _), sides = left, right, []
    g = gray.astype(np.int16)
    for x in (x1, x2):
        strip = g[:, y0:y1, max(x - 3, 0):x + 4]
        sides.append((np.abs(strip[:, :, 2:] - strip[:, :, :-2]).max(2) >= EDGE).mean(1))
    for y in (y0, y1):
        if 3 <= y <= gray.shape[1] - 4:
            line = np.abs(g[:, y - 1:y + 4] - g[:, y - 3:y + 2]).max(1) >= EDGE
            sides.append(np.maximum(line[:, x0:x1].mean(1), line[:, x2:x3].mean(1)))
    between = g[:, y0 + 4:y1 - 4:4, x1 + 3:x2 - 2].astype(np.float32)
    alike = np.abs(between - np.median(between[np.array(sure)], axis=0)).mean((1, 2)) < 12
    return (alike & (np.mean(sides, axis=0) >= 0.5)).tolist()


FACE_SHARE = 0.27  # the face fills at least this much of the crop's height


def crop(box: tuple[float, float, float, float], face: tuple[float, float, float, float], aspect: float,
         inset: float = 0.012) -> tuple[int, int, int, int]:
    """The largest crop of `aspect` (width / height) inside the camera box that still shows the face big
    enough to read its reaction: (w, h, x, y). `inset` trims a sliver off each side (borders). It is
    narrower than `aspect` when a portrait camera would otherwise cut off the head."""
    x0, y0, x1, y1 = box
    dx, dy = (x1 - x0) * inset + 1, (y1 - y0) * inset + 1
    x0, x1, y0, y1 = x0 + dx, x1 - dx, y0 + dy, y1 - dy
    w, h = x1 - x0, y1 - y0
    if w / h > aspect:
        cw, ch = h * aspect, h
    else:
        cw, ch = w, w / aspect
    fx, fy, fw, fh = face
    zoom = min(1.0, fh / FACE_SHARE / ch)
    cw, ch = cw * zoom, ch * zoom
    ch = max(ch, min(h, fh * 1.55))  # narrow camera, close face: keep the whole head (the sides get blurred)
    x = min(max(fx + fw / 2 - cw / 2, x0), x1 - cw)
    y = min(max(fy + fh / 2 - ch * 0.46, y0), y1 - ch)
    return int(cw) // 2 * 2, int(ch) // 2 * 2, int(x), int(y)


def around(face: tuple[float, float, float, float], aspect: float, W: int, H: int) -> tuple[int, int, int, int]:
    """No box (a streamer cut out over the game): head and shoulders, as (w, h, x, y)."""
    fx, fy, fw, fh = face
    ch = min(max(fh * 2.1, fw * 2.4 / aspect), H)
    cw = min(ch * aspect, W)
    ch = cw / aspect
    x, y = min(max(fx + fw / 2 - cw / 2, 0), W - cw), min(max(fy + fh / 2 - ch * 0.46, 0), H - ch)
    return int(cw) // 2 * 2, int(ch) // 2 * 2, int(x), int(y)
