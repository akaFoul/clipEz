"""The same moment on several streams.

A tournament is on many streams at once: its own broadcast, the players, and everybody who watches along. Claude finds a
moment on one of them. The other streams that show it are found here by their sound (see proven.py; who watches the
broadcast plays its sound too), so that Claude can compare them and take the one that looks best on a phone.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import hls, proven
from .tools import log

LAG = 20         # seconds somebody who watches along may be behind the broadcast (3 to 16 in 24 moments of a Fortnite cup)
AROUND = 30      # the sound is looked for this many seconds before and after the moment
MIN_COVER = 0.4  # part of the moment whose sound must be found on the other stream

NOTE = """THE SAME MOMENTS ON SEVERAL STREAMS. These {n} moments are already chosen. Each one is shown as seen on two or three
streams at the same time: a tournament's own broadcast, and streamers who play in it or watch it along. READ says where
the moment is. Return every moment exactly once, from the stream where a scrolling stranger enjoys it most, cut and titled
on that stream's own words. Best is where the game is large and clear all through the clip, a face reacts to what happens,
and the talk fits it and is easy to follow. The plain broadcast beats a calm or hidden face, a small or covered game, and
somebody who talks over it about something else.
"""


def _sound(url: str, a: float, b: float, out: Path) -> tuple[np.ndarray, float]:
    """The sound of these seconds of a stream, and the second it starts at."""
    f, at = hls.piece(url, a, b, out, height=hls.AUDIO)
    try:
        x = proven.sound(f)
    finally:
        f.unlink(missing_ok=True)
    first = max(a, at)
    return x[round((first - at) * proven.RATE):round((b - at) * proven.RATE)], first


def _known(p: dict) -> dict:
    """The winning story this pick tells, if any, with the points it gives."""
    best = max(p["told"], key=lambda m: m["points"], default=None)
    return {"story": best["story"], "points": best["points"]} if best else {"story": None, "points": 0}


def own(p: dict) -> dict:
    """The pick as a scene to be compared with the others."""
    chosen = {"t": p["start"], "end": p["end"], "what": p["what"], "title": p["title"], "score": 0, **_known(p)}
    return {**p, "star": False, "told": [chosen]}


def others(p: dict, streams: list[dict], clips: dict[str, list[dict]], work: Path, most: int) -> list[dict]:
    """Up to `most` scenes of other streams that show this pick's moment, first those whose viewers clipped it. Trouble
    with one of them only leaves it out."""
    begin, length = p["clock"] + p["at"] + p["start"], p["end"] - p["start"]
    near = []
    for s in streams:
        t, stop = begin - s["v"]["created"], s["end"] or s["v"]["duration"]
        if s["v"]["id"] != p["vod"] and s["start"] <= t and t + length + LAG <= stop:
            near.append((s, t, stop))
    if not near:
        return []
    try:
        mine = proven.marks(_sound(p["url"], p["at"] + p["start"], p["at"] + p["end"], work / f"mine_{p['key']}")[0])
    except Exception as e:
        log(f"  no sound of {p['who']}'s moment to compare: {str(e)[:100]}")
        return []

    def find(x) -> dict | None:
        s, t, stop = x
        v = s["v"]
        try:
            sound, at = _sound(s["url"], max(t - AROUND, s["start"]), min(t + length + AROUND, stop), work / f"near_{v['id']}_{p['key']}")
            h, when = proven.marks(sound)
        except Exception as e:
            log(f"  no sound of {v['name']}'s stream to compare: {str(e)[:100]}")
            return None
        order = np.argsort(h, kind="stable")
        got = proven.places((h[order], when[order]), mine)
        if not got or got[0][2] - got[0][1] < MIN_COVER * length:
            return None
        a = at + got[0][1] - got[0][3]  # where the moment begins on this stream
        if a < s["start"] or a + length > stop:
            return None
        here = [c for c in clips.get(s["url"], []) if c["end"] > a and c["t"] < a + length + 5]
        return {"key": f"{v['id']}_{int(a)}", "vod": v["id"], "url": s["url"], "who": v["name"], "clock": v["created"], "v": v,
                "limits": (s["start"], stop), "a": a, "b": a + length + 4, "core": (a, a + length), "clips": here, "n": len(here),
                "people": len({c.get("by") or k for k, c in enumerate(here)}), "views": sum(c["views"] for c in here),
                "place": 0, "of": 0, "proven": [], "star": False, "bonus": p["bonus"], "elsewhere": p["people"], "same_as": [p["key"]],
                "told": [{"t": a, "end": a + length, "what": p["what"], "title": p["title"], "score": 0, **_known(p)}]}
    with ThreadPoolExecutor(4) as ex:
        found = [g for g in ex.map(find, near) if g]
    fans = {s["v"]["id"]: len(clips.get(s["url"], [])) for s, _, _ in near}
    return sorted(found, key=lambda g: (-g["people"], -fans[g["vod"]]))[:most]
