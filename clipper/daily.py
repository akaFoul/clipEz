"""Finished clips from a campaign's Twitch streams, ready to post.

    campaign -> its streams -> the moments that already earned money there (proven), the stories that already
                won for other clippers (stories), the scenes viewers clipped most (crowd)
             -> short, small footage of those scenes: words + pictures
             -> one Claude call picks and cuts the few good moments (judge.edit)
             -> each in full quality with the look winning clips have (render)
             -> Claude checks the finished clip for mistakes: pass, one better cut or title, or drop (judge.review)
             -> Telegram: the best few of all campaigns, best first, with everything to copy and paste

Only the wanted seconds are downloaded, so a 6-hour stream costs minutes, not hours, on GitHub's servers.
"""
from __future__ import annotations

import datetime as dt
import re
import shutil
import time
import traceback
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

from finder import telegram
from finder.__main__ import load_env, load_json, save_json

from . import campaigns, crowd, hls, judge, pick, proven, render, source, stories, transcribe, twitch, views
from .campaigns import CLIPPED, ROOT
from .tools import hms, log, short

WORK = ROOT / "work"
OUT = ROOT / "out"
# Settings of this path; a "clipper" section in config.json overrides them.
CFG = {"campaigns_per_run": 3, "clips_per_campaign": 2, "picks_per_campaign": 4,
       "scenes_per_round": 9, "scene_rounds": 2,      # scenes shown to Claude at once; more when they gave too few clips
       "other_views": 2,                              # other streams showing a pick's moment that Claude compares (0: none)
       "min_score": 7, "min_review": 5,               # out of 10: editor's score + bonus, the last check's score (see finish)
       "min_len": 7, "max_len": 65,                   # seconds; most winning clips run 10-20
       "read_model": "sonnet",                        # sorts the campaign's Shorts into stories and finds them in the streams
       "read_hours": 12,                              # hours of streams read a day for the first campaign, half for others
       "scene_model": "auto", "final_model": "large-v3-turbo",  # Whisper: judging scenes, final subtitles
       "limit_wait_hours": 4,                         # Claude plan used up: how long a run may wait for its reset
       "ad_label": "#ad",                             # paid posts must say so (US rules and the campaigns')
       "clip_campaigns_that_ban_ai_edits": False}
BEFORE, AFTER = 15, 8     # footage around a scene: the set-up is often just before the first viewer's clip
EDGE_A, EDGE_B = 15, 14   # footage around a finished clip: room for the reviewer's better cut
SCENE_HEIGHT = 480        # quality the scenes are judged in
CROWD = {1: 2, 2: 1, 3: 1, 4: 1}  # points for being the most clipped scene of a stream, or 2nd to 4th (see crowd.py)
STAR = 3                  # viewers who must have clipped a scene before their vote counts
PROVEN = 3                # points for a moment that already earned money as somebody else's clip (see proven.py)
# 170 Shorts of three campaigns, December 2026: posted 12-16 UTC 58% passed 10,000 views, at any other time 32%.
BEST_TIME = "Best time to post: 5:30-9:30 in the evening (India). America is waking up then."
MOST_POINTS = 4           # points a scene can get in all; a story that already won gives 2 or 3 (stories.points)
PER_STORY = 2             # scenes of one story shown to Claude: it is told once a day, more would only take others' places

# Twitch categories that aren't a game being played.
NON_GAMES = {"just chatting", "irl", "talk shows & podcasts", "music", "art", "asmr", "pools, hot tubs, and beaches",
             "special events", "travel & outdoors", "food & drink", "sports", "makers & crafting",
             "science & technology", "software and game development", "fitness & health", "politics",
             "watch party", "chess", "slots", "virtual casino", "co-working & studying", "animals, aquariums, and zoos"}


def _names_in(titles: list[str]) -> list[str]:
    """Words that viewers wrote with a capital in the middle of an ordinary line: names, mostly."""
    found = Counter()
    for t in titles:
        rest = re.findall(r"[A-Za-z][A-Za-z0-9-]+", t.replace("'s", ""))[1:]
        big = [w for w in rest if w[0].isupper()]
        if len(big) <= len(rest) / 2:  # else Every Word Has One
            found.update(w for w in big if len(w) > 2 and not w.isupper())
    return [w for w, _ in found.most_common(10)]


def vocab_hint(people: list[str], camp: dict | None, clips: list[dict]) -> str:
    """What Whisper reads before it listens: the names it will hear, in ordinary sentences. It spells names as it has seen
    them, and it writes like the text before it. A list of words from titles ("NEW SPOT DROPS GET HERE") stood here before:
    with the names of the campaign's stories instead, measured on 46 scenes, it caught 95 % of the words instead of 92 %,
    got 40 % more names right and marked the ends of sentences in every scene, not in 1 of 4."""
    camp = camp or {}
    about = re.sub(r"\$[\d.,]+[kKmM]?|\b(clipping|clips?|campaign|gaming|content)\b|[^\w' &:,-]", " ", camp.get("title") or "", flags=re.I)
    known = set(re.findall(r"\w+", about.lower()))
    known.add("".join(re.findall(r"\w+", about.lower())))
    told = load_json(stories.STORIES / f"{camp.get('id')}.json", {}).get("stories") or []
    names: dict[str, str] = {}
    for n in [*people, *(camp.get("must_name") or []), *(w for s in told for w in s.get("who") or []),
              *_names_in([c["title"] for c in clips[:30] if c.get("title")])]:
        n = re.sub(r"[^\w' -]", "", n).strip()
        if n and n.lower() not in known and len(", ".join(names.values())) + len(n) < 400:  # it reads about 220 tokens
            names.setdefault(n.lower(), n)
    return (f"Welcome to {' '.join(about.split()) or 'the stream'}! Today we watch {', '.join(names.values()) or 'a game'}. "
            "Who is she fighting? Oh my god, let's go!")


def _line(e: Exception) -> str:
    return (str(e).strip() or type(e).__name__).splitlines()[0][:150]


# ---------- finding the scenes ----------

def _not_a_game(url: str) -> list[tuple[float, float]]:
    """Parts of the stream in a category like Just Chatting. Empty when Twitch doesn't say."""
    try:
        chapters = source.info(url).get("chapters") or []
    except Exception as e:  # only saves work: the editor checks the pictures anyway
        log(f"  no category info: {_line(e)}")
        return []
    return [(c["start"], c["end"] or float("inf")) for c in chapters
            if (c.get("title") or "").strip().lower() in NON_GAMES]


def _done(state: dict, url: str) -> list[tuple[float, float]]:
    e = state.get(source.clean_url(url)) or {}
    return [(c["start"], c["end"]) for c in e.get("clips") or []] + [tuple(x) for x in e.get("judged") or []]


def scenes_of(streams: list[dict], state: dict, clips: dict[str, list[dict]], won: dict[str, list[dict]] | None = None,
              told: dict[str, list[dict]] | None = None) -> list[dict]:
    """Scenes worth a look in these streams. First those holding a clip that already earned money (`won`, from
    proven.moments), then those that tell a story that already won (`told`, from stories.moments), then what viewers
    clipped (`clips`): every stream's most clipped scene, the second ones and so on; last what only reads well. Without
    those used or turned down before (from any player's side). "star": the editor should find a clip in it. "bonus":
    points this evidence adds to the editor's score."""
    found, used = [], []
    for s in streams:
        v, url = s["v"], s["url"]
        used += [(v["created"] + a, v["created"] + b, v["id"]) for a, b in _done(state, url)]
        chatting = _not_a_game(url)
        got = crowd.scenes(clips.get(url, []) + [{**c, "proven": True} for c in (won or {}).get(url, [])]
                           + [{**m, "told": True, "points": stories.points(m["story"])} for m in (told or {}).get(url, [])],
                           s["start"], s["end"])
        keep = [g for g in got if not any(a <= sum(g["core"]) / 2 < b for a, b in chatting)]
        for k, g in enumerate(sorted(keep, key=lambda g: -crowd.crowd(g)), 1):
            counts = g["people"] >= STAR
            points = [m["points"] for m in g["told"]]
            story = max(points, default=0) or min(points, default=0)  # below 0: tried by many and hardly watched
            g.update(place=k, of=len(keep), star=bool(g["proven"]) or story >= 2 or (k == 1 and counts),
                     bonus=min((max(PROVEN, story) if g["proven"] else story) + (CROWD.get(k, 0) if counts else 0), MOST_POINTS))
        log(f"  {v['name']}: {len(clips.get(url, []))} viewer clips, {len(got)} scenes in {hms(s['start'])}-"
            f"{hms(s['end'] or v['duration'])}" + (f", {len(got) - len(keep)} not while gaming" if len(got) > len(keep) else ""))
        found += [{**g, "key": f"{v['id']}_{int(g['a'])}", "vod": v["id"], "url": url, "who": v["name"],
                   "clock": v["created"], "limits": (s["start"], s["end"] or v["duration"]), "v": v} for g in keep]
    crowd.link_views(found)
    fresh = []
    for g in found:
        mid = g["clock"] + sum(g["core"]) / 2
        # Somebody who watches along shows the same moment a few seconds later.
        if not any(a <= mid <= b or (vod != g["vod"] and a - views.LAG <= mid <= b + views.LAG) for a, b, vod in used):
            fresh.append(g)
    fresh.sort(key=lambda g: (-crowd.worth(g["proven"]), -max((m["points"] for m in g["told"]), default=0),
                              g["people"] < STAR, g["place"] if g["people"] >= STAR else 0, -crowd.rank(g)))
    first, rest, told_by = [], [], Counter()
    for g in fresh:
        name = _story(g)
        told_by[name] += 1
        (rest if name and not g["proven"] and told_by[name] > PER_STORY else first).append(g)
    return first + rest


def prepare(scenes: list[dict], work: Path, cfg: dict, hint: str, name: str = "scene") -> list[dict]:
    """Small footage, words and a contact sheet for each scene; its times become seconds in that footage. `name`: what
    the contact sheets are called."""
    def fetch(s):
        a, b = max(s["a"] - BEFORE, s["limits"][0]), min(s["b"] + AFTER, s["limits"][1])
        try:
            return hls.piece(s["url"], a, b, work / f"scene_{s['key']}", height=SCENE_HEIGHT), b
        except Exception as e:
            log(f"  scene {s['key']} skipped: {_line(e)}")
            return None
    with ThreadPoolExecutor(3) as ex:
        got = list(ex.map(fetch, scenes))
    out, t0 = [], time.time()
    for s, g in zip(scenes, got):
        if not g:
            continue
        (video, at), b = g
        length = b - at
        core = (max(s["core"][0] - at, 0), min(s["core"][1] - at, length))
        sid = len(out) + 1
        try:
            words = [w for w in transcribe.words(video, cfg["scene_model"], hint=hint) if w["start"] < length]
            sheet = judge.sheet(video, judge.scene_times(length, core), work / f"{name}_{sid}.jpg")
        except Exception as e:  # one odd scene must not cost the day's clips
            log(f"  scene {s['key']} skipped: {_line(e)}")
            continue
        finally:
            video.unlink(missing_ok=True)
        if sheet:
            own = {k: [{**c, "t": max(c["t"] - at, 0), "end": c["end"] - at}
                       for c in sorted(s[k], key=lambda c: -c["views"] if "views" in c else -10 * c["points"] - c["score"])]
                   for k in ("clips", "proven", "told")}
            out.append({**s, **own, "id": sid, "at": at, "length": length, "core": core, "words": words, "sheet": sheet})
    ids = {s["key"]: s["id"] for s in out}
    for s in out:
        s["same"] = [ids[k] for k in s["same_as"] if k in ids]
    log(f"  {len(out)} scenes ready ({sum(s['length'] for s in out) / 60:.0f} min of footage, read in {time.time() - t0:.0f} s)")
    return out


# ---------- finishing a clip ----------

def _same_words(one: list[dict], other: list[dict], a: float, b: float) -> float:
    """How much of what either of two speech models heard between `a` and `b` the other one heard there, too: 0 to 1."""
    said = lambda ws: [(t, (w["start"] + w["end"]) / 2) for w in ws if w["end"] > a and w["start"] < b for t in pick._norm(w["word"])]
    x, y = said(one), said(other)
    there = lambda w, ws: any(t == w[0] and abs(m - w[1]) <= 0.6 for t, m in ws)
    return (sum(there(w, y) for w in x) + sum(there(w, x) for w in y)) / (len(x) + len(y)) if x or y else 1.0


def _thin(words: list[dict], a: float, b: float) -> list[tuple[float, float]]:
    """Where hardly anything was heard between `a` and `b`: 3 to 12 seconds with less than a word in two of them. Where a
    speech model skips a line it stretches the words around it, so none counts for more than 0.7 s."""
    own = [w for w in words if w["end"] > a and w["start"] < b]
    ends, starts = [a, *(min(w["end"], w["start"] + 0.7) for w in own)], [*(w["start"] for w in own), b]
    out, i = [], 0
    while i < len(ends):
        j = max((j for j in range(i, len(ends)) if starts[i] - ends[i] >= 1 and starts[j] - ends[j] >= 1
                 and 3 <= starts[j] - ends[i] <= 12 and j - i <= (starts[j] - ends[i]) / 2), default=None)
        if j is not None:
            out.append((ends[i], starts[j]))
        i = i + 1 if j is None else j + 1
    return out


def heard(src: Path, first: list[dict], a: float, b: float, cfg: dict, hint: str) -> list[dict]:
    """The final words of `src`, where the clip runs from `a` to `b`. `first`: what the first, smaller speech model heard
    in it. The final one is better, but now and then it says one phrase over and over or skips a few lines. The two
    hardly ever go wrong at the same place: where they disagree, it listens again without looking at its own text
    before, and the version that is more like the first one's counts. Sometimes all of them skip the same lines: a
    stretch with hardly any words is listened to by itself."""
    same = lambda ws: _same_words(ws, first, a, b)
    words = transcribe.words(src, cfg["final_model"], hint=hint)
    if first and same(words) < 0.95:
        words = max(words, transcribe.words(src, cfg["final_model"], hint=hint, fresh=True), key=same)
    words = _with_missed(words, first)
    for x, y in _thin(words, a, b):
        more = transcribe.words(src, cfg["final_model"], hint=hint, part=(x, y))
        had = [w for w in words if x <= w["start"] < y]
        found = {t for w in more for t in pick._norm(w["word"])}
        lost = sum(not found.issuperset(pick._norm(w["word"])) for w in had)
        # From noise it makes up a "Thank you so much" or "let's go", but isn't sure of it. And it may hear only the
        # commentators in the background, not the streamer's own few words any more.
        if len(more) >= len(had) + 3 and sum(w.get("p", 1) for w in more) >= 0.6 * len(more) and lost <= len(had) / 2:
            words = [{**w, "end": min(w["end"], x)} if w["start"] < x else w for w in words if w not in had]
            words = _with_missed(words, more)
    return words


def _with_missed(words: list[dict], first: list[dict]) -> list[dict]:
    """`words` with the lines of `first` in the holes where they have nothing: a clip that starts without subtitles loses
    people."""
    said = lambda w: "".join(pick._norm(w["word"]))
    out, a, before = list(words), float("-inf"), ""
    for w in [*words, {"start": float("inf"), "end": float("inf"), "word": ""}]:
        if w["start"] - a >= 1.5:
            line = [x for x in first if x["start"] > a + 0.05 and x["end"] < w["start"] - 0.05]
            while line and said(line[0]) == before:  # the same word, heard a little later
                line.pop(0)
            while line and said(line[-1]) == said(w):
                line.pop()
            out += line if len(line) >= 3 else []
        a, before = w["end"], said(w)
    return sorted(out, key=lambda w: w["start"])


def settle(words: list[dict], s: float, e: float) -> tuple[float, float]:
    """Fit a cut to the (better) final words: a word the cut runs through is kept whole when most of it
    is inside, else left out whole. A little air around the words, but nothing of the ones before and after."""
    i = min(judge.inside(words, s, float("inf")), default=len(words))  # the first word in the clip
    j = max(judge.inside(words, float("-inf"), e), default=-1)         # and the last
    first = words[i]["start"] if i < len(words) else float("inf")
    last = words[j]["end"] if j >= 0 else 0.0
    if s > first:
        s = first - 0.1
    if i:
        s = max(s, words[i - 1]["end"] + 0.02)
    if e < last:
        e = last + 0.25
    if j + 1 < len(words):
        e = min(e, words[j + 1]["start"] - 0.03)
    return max(0.0, min(s, first)), max(e, last)


def _make(src: Path, words: list[dict], s: float, e: float, title: str, out: Path, silence: bool, plain: bool,
          cfg: dict) -> tuple[dict, list[dict], float]:
    """Render footage [s, e] with title and subtitles. silence: shorten the silences. Returns the layout,
    the words in the clip (its own seconds) and how many seconds of silence went."""
    inside = [{**words[k], "start": max(words[k]["start"] - s, 0), "end": words[k]["end"] - s} for k in judge.inside(words, s, e)]
    lay = render.layout(src, s, e)  # on the original footage: there is more of it to find the camera in
    used, ss, to, cut = src, s, e, 0.0
    if silence and not lay.get("track") and not lay.get("shots"):
        used, inside, cut = render.tighten(src, inside, s, e, out.with_name(out.stem + "_tight.mp4"), max_gap=1.0, keep=0.3)
        if cut:
            ss, to = 0.0, None
    try:
        lay = {**lay, **render.render(used, inside, title, out, ss=ss, to=to, pop=cfg["sub_pop"], style=cfg["sub_style"],
                                      mask=cfg["mask_swears"], label=cfg["ad_label"], plain=plain, lay=lay)}
    finally:
        if used != src:
            used.unlink(missing_ok=True)
    return lay, inside, cut


def _named(lay: dict) -> str:
    return " + ".join(one["kind"] for _, one in lay["shots"]) if lay.get("shots") else lay["kind"]


def finish(p: dict, work: Path, day: Path, cfg: dict, hint: str) -> dict | None:
    """The pick in full quality with title and subtitles, once the last check passes it. The check may ask
    for a better cut or title. None when something is wrong with it."""
    a, b = p["at"] + p["start"], p["at"] + p["end"]
    until = min(b + EDGE_B, p["limits"][1])
    src, at = hls.piece(p["url"], max(a - EDGE_A, p["limits"][0]), until, work / f"final_{p['key']}_{int(a)}", height=1080)
    shift = p["at"] - at
    first = [{**w, "start": w["start"] + shift, "end": w["end"] + shift} for w in p.get("words") or []
             if w["start"] + shift >= 0 and w["end"] + shift <= until - at]
    words = pick.fix_spelling(heard(src, first, a - at, b - at, cfg, hint), p["spelling"])
    s, e = settle(words, *judge.same_cut(p, words, at))
    title, plain, ok, done, out = p["title"], False, False, False, None
    earliest, latest = float("-inf"), float("inf")
    # Where many viewers clipped the same moment, and even more where it already earned money, their vote counts
    # more than the last check's taste.
    floor = cfg["min_review"] - (2 if p["proven"] else 1 if p["bonus"] > 0 else 0)
    background = (f"{judge.evidence(p)} {p['what']} What proves the title: {p.get('proof') or 'not said'}")
    try:
        for attempt in (1, 2, 3, 4):
            if out:
                out.unlink(missing_ok=True)
            out = day / f"{p['vod']}_{int(at + s)}.mp4"
            lay, inside, cut = _make(src, words, s, e, title, out, p["cut_silence"], plain, cfg)
            if done:
                break
            r = judge.review(out, title, e - s - cut, words, s, e, work, cfg["refine_model"], tag=f"check_{p['key']}_{attempt}",
                             cut=cut, who=p["who"], background=background, look=render.look(lay))
            # A clip that looks bad gets no bonus for its moment, and with a small picture between blurred bars it has
            # to be better than the others: such clips passed with 5 points, and nobody wants to post them.
            need = cfg["min_review"] + 1 if lay["kind"] == "fit" else cfg["min_review"] if r.get("picture_ok") is False else floor
            fix, ok, before = r["fix"], r["ok"] and r["score"] >= need, words
            words = pick.fix_spelling(words, r.get("spelling") or {})
            respelled = words != before
            log(f"  check {attempt}: {title!r} {hms(at + s)}-{hms(at + e)} ({e - s - cut:.0f} s, {_named(lay)}, game in {r.get('game_frames')} of 12 pictures"
                f"{f', {cut:g} s of silence cut' if cut else ''}): {r['score']:g}/10 {'PASS' if ok else 'no'}; "
                f"{str(r.get('reason') or '')[:220]}" + (f"; wants {fix}" if fix else "") + (f"; misheard: {r['spelling']}" if respelled else ""))
            s2, e2 = settle(words, max(fix.get("start", s), earliest), min(fix.get("end", e), latest))
            if not cfg["min_len"] <= e2 - s2 <= cfg["max_len"]:  # too short with both ends cut off: a clean start matters most
                s2, e2 = next(((a, b) for a, b in ((s2, e), (s, e2)) if cfg["min_len"] <= b - a <= cfg["max_len"]), (s, e))
            # What one check cuts off, the next doesn't put back: it reads that the sentence goes on, but it can't see any
            # more that the picture went to the commentators' desk there.
            earliest, latest = s2 if s2 > s else earliest, e2 if e2 < e else latest
            moved = max(abs(s2 - s), abs(e2 - e))
            bad_picture = r.get("picture_ok") is False and not plain
            # Another version, checked again. The second time only for a big change, like a long slow opening.
            if (attempt == 1 and ("title" in fix or moved > 0.7 or bad_picture)) or (attempt == 2 and (moved > 3 or bad_picture)):
                # Often only the part that is cut off now looked bad: the plain framing comes when that didn't help.
                s, e, title, plain = s2, e2, fix.get("title", title), plain or (bad_picture and (attempt == 2 or moved <= 0.7))
                continue
            # From here on nothing is looked at again: only small trims, and a title the check itself corrected.
            if not ok and "title" in fix and r["score"] >= floor and r.get("publish") is True \
                    and all(r.get(k) is not False for k in ("gameplay", "safe")):
                title, ok, done = fix["title"], True, True
            if ok and 0.2 < moved <= 3:
                s, e, done = s2, e2, True
            done = done or (ok and respelled)
            if not ok or not done:
                break
            log(f"  last touch: {title!r} {hms(at + s)}-{hms(at + e)}")
    except BaseException:
        if out:
            out.unlink(missing_ok=True)
        raise
    finally:
        src.unlink(missing_ok=True)
    if not ok:
        out.unlink(missing_ok=True)
        return None
    return {**{k: p[k] for k in ("vod", "url", "who", "what", "about", "game", "emoji", "score", "title_2", "people")},
            "title": title, "review": r["score"], "start": round(at + s, 1), "end": round(at + e, 1),
            "length": round(e - s - cut, 1), "said": " ".join(w["word"] for w in inside),
            "layout": _named(lay), "layout_note": lay.get("why"), "file": str(out.relative_to(ROOT)),
            "size_mb": round(out.stat().st_size / 2**20, 1), "key": p["key"],
            "place": p["place"], "won": [c["views"] for c in p["proven"]], "story": _story(p), "because": because(p),
            "rank": round(p["score"] + p["bonus"] + 0.2 * r["score"], 2)}  # the check breaks ties


# ---------- one campaign ----------

def _story(p: dict) -> str:
    """The story that already won and that this scene tells, or ""."""
    best = max(p["told"], key=lambda m: m["points"], default=None)
    return best["story"]["story"] if best and best["points"] > 0 else ""


def because(p: dict) -> str:
    """What speaks for this clip, in one line for the channel owner."""
    if p["proven"]:
        return f"Somebody else's clip of this moment got {max(c['views'] for c in p['proven']):,} views."
    name = _story(p)
    if name:
        s = next(m["story"] for m in p["told"] if m["story"] and m["story"]["story"] == name)
        return f"This story already passed 10,000 views {s['won']} times for others (best {s['best']:,})."
    if p["people"] >= STAR:
        return f"{p['people']} people watching live clipped this moment."
    return "Found by reading the stream. Nobody has tried it yet, so this one is a guess."


def picks_of(camp: dict, streams: list[dict], state: dict, work: Path, cfg: dict,
             hours: float) -> Iterator[tuple[list[dict], list[dict], dict]]:
    """The campaign's scenes, one round after the other as long as more is wanted: yields (moments worth finishing, best
    first, the scenes that were judged, the editor's notes). Up to `hours` hours of the streams are read for it."""
    known = stories.known(camp, cfg["read_model"])
    streams = stories.order(streams, known)
    with ThreadPoolExecutor(3) as ex:
        clips = dict(zip([s["url"] for s in streams], ex.map(lambda s: twitch.viewer_clips(s["v"]), streams)))
    won = proven.moments(camp["id"], streams, work)
    told = stories.moments(streams, camp, known, clips, work, cfg["read_model"], hours)
    everything = scenes_of(streams, state, clips, won, told)
    log(f"  {len(everything)} new scenes: {sum(bool(s['proven']) for s in everything)} already earned money for somebody, "
        f"{sum(bool(_story(s)) for s in everything)} tell a story that already won")
    talk, some = 0, False
    for k in range(cfg["scene_rounds"]):
        part = everything[k * cfg["scenes_per_round"]:(k + 1) * cfg["scenes_per_round"]]
        if not part:
            break
        hint = vocab_hint([s["v"]["name"] for s in streams], camp, [c for s in part for c in s["proven"] + s["clips"]])
        ready = prepare(part, work, cfg, hint)
        if not ready:
            continue
        who = ", ".join(dict.fromkeys(s["who"] for s in ready))
        try:
            good, bad, notes = judge.edit(ready, work, f"{who} (campaign: {camp['title']})", camp["rules_text"],
                                         max(cfg["picks_per_campaign"], sum(s["star"] for s in ready)),
                                         cfg["refine_model"], cfg["direction"],
                                         cfg["min_len"], cfg["max_len"])
        except pick.NoClaude:
            raise
        except Exception as e:
            raise pick.NoClaude(f"Claude didn't answer: {str(e)[:300]}") from e
        for p in good + bad:
            log(f"  pick: scene {p['id']} {p['who']} {hms(p['at'] + p['start'])}-{hms(p['at'] + p['end'])} "
                f"({p['end'] - p['start']:.0f} s) {p['score']:g}+{p['bonus']}/10 {p['title']!r}: {p['what'][:160]}"
                + (f" [dropped: {p['problem']}]" if p["problem"] else ""))
        if notes["miss"]:
            log(f"  left out: {notes['miss']}")
        talk += sum(p["problem"] == "not gameplay" for p in bad)
        good = sorted(({**p, "hint": hint} for p in good if p["score"] + p["bonus"] >= cfg["min_score"]),
                      key=lambda p: -p["score"] - p["bonus"])
        some = some or bool(good)
        yield best_views(_one_view(good), streams, clips, camp, work, cfg, hint), ready, notes
    if talk >= 3 and not some and camp["id"]:  # what's worth clipping there isn't gaming: leave it for two weeks
        campaigns.mark_non_gaming(camp["id"], camp["title"], "its best scenes aren't gameplay")


def _one_view(picks: list[dict]) -> list[dict]:
    """The same moment from two streams counts once: the better-scored one stays. Somebody who watches along shows it a
    few seconds later."""
    out: list[dict] = []
    for p in picks:
        a, b = p["clock"] + p["at"] + p["start"], p["clock"] + p["at"] + p["end"]
        if not any(min(b, d) - max(a, c) > (0.4 * min(b - a, d - c) if vod == p["vod"] else -views.LAG)
                   for c, d, vod in (o["_abs"] for o in out)):
            out.append({**p, "_abs": (a, b, p["vod"])})
    return out


def _compared(picks: list[dict], streams: list[dict], clips: dict[str, list[dict]], camp: dict, work: Path, cfg: dict,
              hint: str) -> tuple[list[tuple[dict, list[dict]]], list[dict]]:
    """These picks next to the same moments on other streams: ([(pick, its views, the pick's own first)], what Claude
    would use, best first)."""
    with ThreadPoolExecutor(2) as ex:
        found = list(ex.map(lambda p: views.others(p, streams, clips, work, cfg["other_views"]), picks))
    ready = prepare([s for f in found for s in f], work, cfg, hint, "view") if any(found) else []
    groups, scenes = [], []
    for p, f in zip(picks, found):
        here = [s for s in ready if s["key"] in {x["key"] for x in f}]
        if here:
            group = [views.own(p), *here]
            for s in group:
                scenes.append(s)
                s["id"] = len(scenes)
            for s in group:
                s["same"] = [o["id"] for o in group if o is not s]
            groups.append((p, group))
    if not groups:
        return [], []
    log(f"  {len(groups)} of {len(picks)} moments are on other streams too: comparing {len(scenes)} views")
    who = ", ".join(dict.fromkeys(s["who"] for s in scenes))
    return groups, judge.edit(scenes, work, f"{who} (campaign: {camp['title']})", camp["rules_text"], len(groups), cfg["refine_model"],
                              cfg["direction"], cfg["min_len"], cfg["max_len"], note=views.NOTE.format(n=len(groups)))[0]


def best_views(picks: list[dict], streams: list[dict], clips: dict[str, list[dict]], camp: dict, work: Path, cfg: dict,
               hint: str) -> list[dict]:
    """A moment of a tournament is on several streams at once, and Claude saw it on one of them. Here it compares the
    others and takes the one that looks best. The first choice follows right behind it, in case that one fails the last
    check."""
    if not cfg["other_views"]:
        return picks
    try:
        groups, good = _compared(picks[:cfg["picks_per_campaign"]], streams, clips, camp, work, cfg, hint)
    except pick.NoClaude:
        raise
    except Exception as e:  # the picks are fine without it
        log(f"  the views couldn't be compared: {_line(e)}")
        return picks
    out = []
    for p in picks:
        group = next((g for q, g in groups if q is p), [])
        best = next((q for q in good if q["id"] in [s["id"] for s in group]), None)
        if best:
            rest = ", ".join(s["who"] for s in group if s["id"] != best["id"])
            log(f"  view: {p['title']!r} looks best on {best['who']}'s stream, not {rest}; {best['score']:g}/10 {best['title']!r}: "
                f"{best['why'][:160]}")
            if best["id"] != group[0]["id"] and best["score"] + p["bonus"] >= cfg["min_score"]:
                out.append({**best, "score": max(best["score"], p["score"]), "bonus": p["bonus"], "hint": hint,
                            "proven": p["proven"], "people": max(best["people"], p["people"]), "instead_of": p["key"]})
        out.append(p)
    return out


# ---------- Telegram ----------

def post_text(rec: dict, camp: dict | None, cfg: dict) -> tuple[str, str]:
    """(YouTube title, description / caption) ready to paste. Paid posts have to start with #ad, and
    campaigns turn clips down that don't name the creator."""
    m = render.mask_swears
    about = short(m(rec["about"] or rec["title"]), 300)
    names = [rec["who"], *((camp or {}).get("must_name") or [])]
    if not any(n.lower() in f"{about} {rec['title']}".lower() for n in names if n):
        about = f"{rec['who']}: {about}"
    tags = list(dict.fromkeys((camp or {}).get("hashtags") or cfg["default_hashtags"]))
    # Shorts with an emoji in the title passed 10,000 views twice as often as those without, and those with three
    # hashtags a little oftener (420 Shorts, December 2026).
    title = f"{m(rec['title'])} {rec.get('emoji') or ''}".strip()
    names = ["#" + re.sub(r"\W", "", x.lower()) for x in (rec["who"], rec.get("game") or "")]
    more = [t for t in tags[:2] + [n for n in names if len(n) > 2] if t.lower() not in rec["title"].lower()]
    for t in list(dict.fromkeys(more))[:3]:
        if len(title) + 1 + len(t) <= 100:
            title += " " + t
    return title[:100], " ".join(x for x in (cfg["ad_label"], about, *tags) if x)


def send_clip(rec: dict, i: int, n: int, camp: dict | None, env: dict) -> None:
    """One message per clip: the video with everything to paste under it."""
    esc = telegram.esc
    url = (camp or {}).get("url")
    lines = [f"🎬 <b>Clip {i} of {n}</b>" + (" (strongest first)" if i == 1 and n > 1 else "")
             + f" · {esc(rec['who'])} · {rec.get('length') or rec['end'] - rec['start']:.0f} s"]
    if rec.get("because"):
        lines.append(f"📈 {esc(rec['because'])}")
    if url:
        lines.append(f"Campaign: <a href=\"{url}\">{esc(camp['title'][:70])}</a>")
    lines += ["", "<b>Title</b>", f"<code>{esc(rec['yt_title'])}</code>", "",
              "<b>Description / caption</b>", f"<code>{esc(rec['caption'])}</code>", ""]
    if rec.get("before_posting"):
        lines.append(f"⚠️ {esc(short(rec['before_posting'], 160))}")
    if url:
        lines.append(f"✅ Post with “paid promotion” ticked, then <a href=\"{url}\">submit the link</a> within "
                     f"{esc((camp or {}).get('submit_within') or '30 minutes')}.")
    if i == 1:
        lines.append(f"🕠 {BEST_TIME}")
    lines.append(f"<i>From {hms(rec['start'])}-{hms(rec['end'])} of <a href=\"{rec['url']}\">this stream</a></i>")
    telegram.send_video(env["TELEGRAM_BOT_TOKEN"], env["TELEGRAM_CHAT_ID"], ROOT / rec["file"], "\n".join(lines))


# ---------- the run ----------

def _remember(state: dict, streams: list[dict], sent: list[dict], judged: list[dict], keep: set[str], cid: str | None) -> None:
    """Note what was posted, and the scenes that had nothing good so they aren't looked at again. Scenes
    with a good clip that didn't fit today (`keep`) stay open for tomorrow."""
    titles = {source.clean_url(s["url"]): s["v"]["title"] for s in streams}
    for r in sent:
        e = state.setdefault(source.clean_url(r["url"]), {"title": titles.get(source.clean_url(r["url"]), ""), "clips": []})
        e.setdefault("clips", []).append({"start": r["start"], "end": r["end"], "date": dt.date.today().isoformat(),
                                          "campaign": cid, "title": r["title"], "because": r["because"]})
    for s in judged:
        if s["key"] not in keep:
            e = state.setdefault(source.clean_url(s["url"]), {"title": titles.get(source.clean_url(s["url"]), ""), "clips": []})
            e.setdefault("judged", []).append([round(s["a"]), round(s["b"])])


def run(cfg: dict, n: int, send: bool, only: str | None = None, vod: dict | None = None) -> list[dict] | None:
    """The best `n` clips of today's campaigns (or of campaign `only`, or of one stream `vod`:
    {"url", "start", "end"}). None when the campaign or link has no Twitch footage to work with."""
    t0 = time.time()
    if not twitch.configured():
        raise SystemExit("TWITCH_CLIENT_ID / TWITCH_CLIENT_SECRET are not set.")
    if not pick.available():
        raise SystemExit("Claude isn't set up (CLAUDE_CODE_OAUTH_TOKEN): clips can't be chosen or checked.")
    state = load_json(CLIPPED, {})
    jobs: list[tuple[dict, list[dict]]] = []
    if vod:
        camp = campaigns.info(only, vods=False) if only else {"id": None, "title": "", "url": None, "rules_text": ""}
        v = twitch.video(twitch.video_id(vod["url"]) or "")
        if not v:
            return None
        listed = (camp.get("ranges") or {}).get(source.clean_url(vod["url"])) or (0.0, None)
        a, b = vod.get("start"), vod.get("end")
        jobs = [(camp, [{"url": f"https://www.twitch.tv/videos/{v['id']}", "v": v,
                         "start": a if a is not None else listed[0], "end": b if b is not None else listed[1]}])]
    elif only:
        camp = campaigns.info(only, vods=False)
        found = campaigns.streams(camp)
        if not found:
            return None
        jobs = [(camp, found)]
    else:
        for c in campaigns.ranked(cfg):
            try:
                camp = campaigns.info(c["id"], vods=False)
                found = campaigns.streams(camp)
            except Exception as e:
                log(f"left out ({_line(e)}): {c['title'][:50]}")
                continue
            if found:
                jobs.append((camp, found))
            else:
                log(f"left out (no Twitch footage): {c['title'][:50]}")
            if len(jobs) >= cfg["campaigns_per_run"] * 2:  # a few spares, in case the first have nothing new
                break
    day = OUT / dt.date.today().isoformat()
    day.mkdir(parents=True, exist_ok=True)
    results, tried, misses, looked, trouble = [], 0, [], 0, ""
    pick.wait_until = t0 + cfg["limit_wait_hours"] * 3600 if send else 0.0
    for k, (camp, found) in enumerate(jobs):
        ready = sum(len(x["made"]) for x in results)
        if tried >= cfg["campaigns_per_run"] or ready >= n:
            break
        # The campaigns come in the order of what a clip can earn there. One that is worth twice the next one may fill
        # the whole day; otherwise it gets a part of it, so that not everything hangs on one campaign.
        after = next((c.get("value") or 0 for c, _ in jobs[k + 1:]), 0)
        want = n - ready if (camp.get("value") or 0) >= 2 * after else min(cfg["clips_per_campaign"], n - ready)
        log(f"campaign: {camp['title'][:70] or 'none'} ({len(found)} stream(s))")
        work = WORK / "daily"
        work.mkdir(parents=True, exist_ok=True)
        hours = cfg["read_hours"] / (2 if results else 1)
        made, judged, later, taken, miss = [], [], set(), [], ""
        results.append({"camp": camp, "streams": found, "judged": judged, "made": made, "later": later})
        try:
            for picks, seen, notes in picks_of(camp, found, state, work, cfg, hours):
                judged += seen
                later |= {p["key"] for p in picks}  # good picks we don't get to today stay open for tomorrow
                miss = notes.get("miss") or miss
                for p in picks:
                    if len(made) >= want:
                        break
                    if (_story(p) and _story(p) in [r["story"] for r in made]) or len(_one_view([*taken, p])) == len(taken):
                        continue  # the same story once a day; this moment stays open for another one
                    try:
                        rec = finish(p, work, day, cfg, p["hint"])
                    except pick.NoClaude:
                        raise
                    except Exception as e:
                        log(f"  clip failed: {str(e)[:300]}")
                        trouble = f"A clip couldn't be made: {_line(e)}"
                        continue
                    later.discard(p["key"])
                    if rec:
                        later.discard(p.get("instead_of"))
                        rec["yt_title"], rec["caption"] = post_text(rec, camp, cfg)
                        rec["before_posting"] = notes.get("before_posting")
                        made.append(rec)
                        taken.append(p)
                        pick.wait_until = 0.0  # a finished clip doesn't wait for hours: out of Claude now = send what's there
                if len(made) >= want:
                    break
            if miss and not made:
                misses.append(miss)
        except pick.NoClaude as e:
            trouble = f"Your Claude plan's limit is used up ({e})." if isinstance(e, pick.ClaudeLimit) else str(e)
            log(trouble)
            break
        except Exception as e:  # the next campaign may still work
            trouble = f"{camp['title'][:50]}: {_line(e)}"
            log(traceback.format_exc())
        finally:
            looked += len(judged)
            tried += bool(judged)
            if not cfg.get("keep_work"):
                shutil.rmtree(work, ignore_errors=True)
    ranking = sorted(((r, x["camp"]) for x in results for r in x["made"]), key=lambda t: -t[0]["rank"])
    best = ranking[:n]
    env = load_env()
    connected = bool(env.get("TELEGRAM_BOT_TOKEN") and env.get("TELEGRAM_CHAT_ID"))
    sent = []
    for i, (r, camp) in enumerate(best, 1):
        r["campaign"] = camp["id"]
        log(f"clip {i}: {r['title']!r} {r['who']} {hms(r['start'])}-{hms(r['end'])} ({r['end'] - r['start']:.0f} s), "
            f"editor {r['score']:g}, check {r['review']:g}, {r['size_mb']} MB, {r['layout']}: {r['file']}. {r['because']}")
        if send and connected:
            try:
                send_clip(r, i, len(best), camp, env)
            except Exception as e:
                trouble = f"Telegram didn't take a clip: {_line(e)}"
                log(trouble)
                continue
        sent.append(r)
    if send:
        spare = {r["key"] for r, _ in ranking} - {r["key"] for r in sent}
        for x in results:
            _remember(state, x["streams"], [r for r in sent if r in x["made"]], x["judged"], spare | x["later"],
                      x["camp"]["id"])
        save_json(CLIPPED, state)
        stories.tidy()
        if connected and not sent:
            why = trouble or (f"I looked at the {looked} best scenes of {tried} campaign(s) and none was good enough to post."
                              if looked else "No open campaign has new Twitch footage.")
            telegram.send(env["TELEGRAM_BOT_TOKEN"], env["TELEGRAM_CHAT_ID"], f"🤷 No clips today. {telegram.esc(why)}"
                          + (f"\n<i>Closest: {telegram.esc(misses[0])}</i>" if misses and not trouble else ""))
    save_json(day / "clips.json", [r for r, _ in ranking])
    log(f"done in {(time.time() - t0) / 60:.0f} min: {len(sent)} clip(s) from {looked} scenes in {tried} campaign(s)"
        + (f"; {trouble}" if trouble else ""))
    return sent
