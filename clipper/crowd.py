"""The scenes worth a look: where a clip already earned money, where a story is told that already won, and what live
viewers clipped themselves. This file puts those pointers together into scenes; the last kind was checked like this:

Measured in December 2026 on 7 campaign streams and the 25 best-paid clips made from them (17k-1.8M views),
leaving out random viewer clips to see what holds: the scene clipped by the most people held one of those
moments in 5 of 7 streams, one of the first three in 6 of 7 (any three minutes: about 1 in 19). Its most-kept
seconds were often the winning clip itself. Loudness, the main signal before, had 1 of 19 moments in its first 20.
"""
from __future__ import annotations

import math

SPAN = 180  # a scene is at most this long (s): viewers clip a little early or late, the editor finds the best part


def scenes(clips: list[dict], begin: float = 0, end: float | None = None) -> list[dict]:
    """Viewer clips (twitch.viewer_clips) of one VOD, clips of it that already earned money (proven.moments, marked
    "proven") and moments found by reading (stories.moments, marked "told", with "points"), grouped into scenes inside
    [begin, end]: [{"a", "b", "n", "people", "views", "core", "clips", "proven", "told"}], strongest first. `core`: the
    seconds the most clips cover, where the moment most likely is.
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
            inside = inside or [first]
            viewers = [c for c in inside if not c.get("proven") and not c.get("told")]
            g = {"clips": viewers, "n": len(viewers), "views": sum(c["views"] for c in viewers),
                 "people": len({c.get("by") or k for k, c in enumerate(viewers)}),
                 "proven": [c for c in inside if c.get("proven")], "told": [c for c in inside if c.get("told")]}
            if best is None or rank(g) > rank(best):
                best = g
        every = best["clips"] + best["proven"] + best["told"]
        taken = {id(c) for c in every}
        left = [c for c in left if id(c) not in taken]
        best["a"] = max(min(c["t"] for c in every), begin)
        best["b"] = min(max(c["end"] for c in every), stop)
        best["core"] = _core(best)
        out.append(best)
    return sorted(out, key=rank, reverse=True)


def rank(g: dict) -> float:
    """How strongly a scene is pointed at, counted in viewers who clipped it: `crowd`, plus what clips of it already
    earned elsewhere (worth), plus 9 or 6 for a story that already won. A moment that only reads well is worth 2 at most."""
    return (crowd(g) + worth(g.get("proven") or [])
            + max((3 * max(m["points"], 0) + m["score"] / 50 for m in g.get("told") or []), default=0))


def crowd(g: dict) -> float:
    """How many different viewers clipped a scene. The same person clipping it again counts a little, people who
    clipped the moment from another player's stream half, and the views on Twitch only decide between equals."""
    return g["people"] + 0.3 * (g["n"] - g["people"]) + 0.5 * g.get("elsewhere", 0) + math.log1p(g["views"]) / 100


def worth(proven: list[dict]) -> float:
    """Clips of a scene that already earned money, counted in viewers: one with 10,000 views is worth 10 of
    them, one with a million 30. The same person's clip on two platforms counts once."""
    best: dict = {}
    for k, c in enumerate(proven):
        who = c.get("by") or k
        best[who] = max(best.get(who, 0), c["views"])
    return sum(10 * math.log10(max(v, 1000) / 1000) for v in best.values())


def _core(g: dict) -> tuple[float, float]:
    """The stretch covered by at least 60% as many clips as the most-covered second. Where a clip already
    earned money, the seconds it used; where few viewers clipped, those of the moment found by reading."""
    first = max(g["proven"], key=lambda c: c["views"]) if g["proven"] else \
        max(g["told"], key=lambda m: (m["points"], m["score"])) if g["told"] and g["people"] < 3 else None
    if first:
        return max(first["t"], g["a"]), min(first["end"], g["b"])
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
