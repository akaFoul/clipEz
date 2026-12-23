"""The scenes live viewers clipped themselves: where the clipper looks first.

Measured in December 2026 on 7 campaign streams and the 25 best-paid clips made from them (17k-1.8M views),
leaving out random viewer clips to see what holds: the scene clipped by the most people held one of those
moments in 5 of 7 streams, one of the first three in 6 of 7 (any three minutes: about 1 in 19). Its most-kept
seconds were often the winning clip itself. Loudness, the main signal before, had 1 of 19 moments in its first 20.
"""
from __future__ import annotations

import math

SPAN = 180  # a scene is at most this long (s): viewers clip a little early or late, the editor finds the best part


def scenes(clips: list[dict], begin: float = 0, end: float | None = None) -> list[dict]:
    """Viewer clips (twitch.viewer_clips) of one VOD, grouped into scenes inside [begin, end]:
    [{"a", "b", "n", "people", "views", "core", "clips"}], most clipped first. `core`: the seconds
    the most clips cover, where the moment most likely is.
    The best three minutes of the stream are taken out first, then the best of what is left, and so on.
    (Joining neighbouring clips from the start of the stream instead could cut a crowd in two.)"""
    stop = float("inf") if end is None else end
    left = sorted((c for c in clips if c["end"] > begin + 3 and c["t"] < stop - 3), key=lambda c: (c["t"], c["end"]))
    out = []
    while left:
        best = None
        for i, first in enumerate(left):
            inside = []
            for c in left[i:]:
                if c["t"] > first["t"] + SPAN:
                    break
                if c["end"] <= first["t"] + SPAN:
                    inside.append(c)
            g = {"clips": inside or [first], "n": len(inside) or 1, "views": sum(c["views"] for c in inside or [first]),
                 "people": len({c.get("by") or k for k, c in enumerate(inside or [first])})}
            if best is None or rank(g) > rank(best):
                best = g
        taken = {id(c) for c in best["clips"]}
        left = [c for c in left if id(c) not in taken]
        best["a"] = max(min(c["t"] for c in best["clips"]), begin)
        best["b"] = min(max(c["end"] for c in best["clips"]), stop)
        best["core"] = _core(best)
        out.append(best)
    return sorted(out, key=rank, reverse=True)


def rank(g: dict) -> float:
    """How strongly live viewers point at a scene: how many different people clipped it. The same person
    clipping it again counts a little, people who clipped the moment from another player's stream half, and
    the views of the clips only decide between equals."""
    return g["people"] + 0.3 * (g["n"] - g["people"]) + 0.5 * g.get("elsewhere", 0) + math.log1p(g["views"]) / 100


def _core(g: dict) -> tuple[float, float]:
    """The stretch covered by at least 60% as many clips as the most-covered second."""
    n = max(int(g["b"] - g["a"]), 1)
    cover = [0] * n
    for c in g["clips"]:
        for k in range(max(int(c["t"] - g["a"]), 0), min(int(c["end"] - g["a"]), n)):
            cover[k] += 1
    top = max(cover)
    k = cover.index(top)
    i = j = k
    while i > 0 and cover[i - 1] >= 0.6 * top:
        i -= 1
    while j < n - 1 and cover[j + 1] >= 0.6 * top:
        j += 1
    return g["a"] + i, g["a"] + j + 1


def link_views(found: list[dict]) -> None:
    """Streamers playing together get clipped at the same moment from each one's side. For scenes that
    carry "clock" (unix time of their VOD's first second), "vod" and "key", note how many viewers clipped
    the same moment elsewhere ("elsewhere") and in which scenes ("same_as": their keys)."""
    for g in found:
        g["elsewhere"], g["same_as"] = 0, []
    for g in found:
        for o in found:
            if o["vod"] == g["vod"]:
                continue
            a, b = g["clock"] + g["a"], g["clock"] + g["b"]
            c, d = o["clock"] + o["a"], o["clock"] + o["b"]
            if min(b, d) - max(a, c) >= 0.5 * min(b - a, d - c):
                g["elsewhere"] += o["people"]
                g["same_as"].append(o["key"])
