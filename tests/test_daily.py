"""Offline checks of the daily run: no network, no Claude, no Whisper (all three are faked).

    python tests/test_daily.py                 the logic only (seconds)
    python tests/test_daily.py footage.mp4     also renders a real clip from that 16:9 stream footage
"""
import contextlib
import json
import os
import re
import sys
import tempfile
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clipper import campaigns, crowd, daily, hls, judge, pick, proven, render, stories, tools, transcribe, twitch, views  # noqa: E402
from finder import __main__ as finder, contentrewards, shorts  # noqa: E402


@contextlib.contextmanager
def swapped(*items):
    """Replace attributes (object, name, value) for the length of a with-block."""
    old = [(o, n, getattr(o, n)) for o, n, _ in items]
    try:
        for o, n, v in items:
            setattr(o, n, v)
        yield
    finally:
        for o, n, v in reversed(old):
            setattr(o, n, v)


def clip(t, end, views=1, by=None, title="x"):
    return {"t": t, "end": end, "len": end - t, "views": views, "by": by, "title": title}


def test_scenes():
    c = [clip(100, 130, 5, "a"), clip(105, 135, 9, "b"), clip(110, 128, 1, "c"), clip(500, 530, 900, "d"),
         clip(20, 50, 3, "e"), clip(1000, 1060, 1, "a"), clip(1065, 1100, 1, "a")]
    s = crowd.scenes(c, 60, 1090)
    assert [(g["a"], g["b"], g["n"]) for g in s] == [(100, 135, 3), (1000, 1090, 2), (500, 530, 1)] or \
        [(g["a"], g["n"]) for g in s][0] == (100, 3), s
    assert all(g["a"] >= 60 and g["b"] <= 1090 for g in s)
    assert s[0]["core"][0] >= 100 and s[0]["core"][1] <= 135
    # Nothing may grow past SPAN, however many clips chain together.
    chain = [clip(k * 20, k * 20 + 30) for k in range(40)]
    assert all(g["b"] - g["a"] <= crowd.SPAN for g in crowd.scenes(chain))


def won(t, end, views, by="z", platform="youtube", title="their title"):
    return {"t": t, "end": end, "views": views, "by": by, "platform": platform, "title": title}


def test_proven_scenes():
    """A clip that already earned money outranks the viewers' clips, and its seconds are the ones to look at."""
    crowded = [clip(1000, 1030, 5, str(k)) for k in range(12)]
    proof = [{**won(105, 140, 1_800_000, "p"), "proven": True}, {**won(100, 150, 90_000, "q"), "proven": True},
             {**won(5000, 5020, 12_000, "r"), "proven": True}]
    s = crowd.scenes(crowded + [clip(90, 120, 3, "a")] + proof)
    assert [(g["people"], len(g["proven"])) for g in s] == [(1, 2), (12, 0), (0, 1)], s
    assert s[0]["core"] == (105, 140) and (s[0]["a"], s[0]["b"]) == (90, 150) and s[0]["views"] == 3
    assert crowd.worth([won(0, 9, 10_000)]) == 10 and crowd.worth([won(0, 9, 10_000), won(0, 9, 9_000)]) == 10  # one person
    v = {**V, "id": "111"}
    stream = [{"url": URL, "start": 0, "end": None, "v": v}]
    clips = {URL: crowded + [clip(3000, 3030, 1, c) for c in "abcd"]}
    with swapped((daily, "_not_a_game", lambda u: [])):
        got = daily.scenes_of(stream, {}, clips, {URL: proof})
        assert [round(g["core"][0]) for g in got] == [105, 5000, 1000, 3000], got
        assert [(g["star"], g["bonus"], g["place"]) for g in got][2:] == [(True, 2, 1), (False, 1, 2)], got
        assert all(g["star"] and g["bonus"] == daily.PROVEN for g in got[:2])
        used = {URL: {"clips": [{"start": 110, "end": 130}]}}  # we made that one already
        assert [round(g["core"][0]) for g in daily.scenes_of(stream, used, clips, {URL: proof})] == [5000, 1000, 3000]
        assert [g["place"] for g in daily.scenes_of(stream, {}, clips)] == [1, 2]
    text = judge.evidence({**got[0], "place": 3})
    assert "PROVEN" in text and "1,800,000 views on YouTube" in text and "2 different people" in text and "viewer" not in text, text


def story(name, n, w, times, best=30_000, who=("Clix",)):
    return {"story": name, "who": list(who), "n": n, "won": w, "best": best, "times": times, "titles": [f"{name} 😭"]}


def test_story_scenes():
    """A story that won for others comes before what viewers clipped; one that many tried in vain comes last."""
    def told(t, s=None, score=50):
        return {"t": t, "end": t + 30, "score": score, "title": "x", "what": f"at {t}", "story": s}
    strong, fair, weak = story("Kelly retires", 58, 20, 2.6), story("panda skin", 30, 8, 1.6), story("plain wins", 90, 1, 0.3)
    assert [stories.points(s) for s in (strong, fair, weak, story("one hit", 1, 1, 1.8), None)] == [3, 2, -2, 0, 0]
    clips = {URL: [clip(1000, 1030, 5, str(k)) for k in range(12)] + [clip(2000, 2030, 5, str(k)) for k in range(5)]
             + [clip(3000, 3030, 5, str(k)) for k in range(4)]}
    reads = {URL: [told(1005, strong), told(5000, fair), told(6000, weak, 95), told(7000, None, 90), told(8000, None, 40), told(3005, weak)]}
    with swapped((daily, "_not_a_game", lambda u: [])):
        got = daily.scenes_of([{"url": URL, "start": 0, "end": None, "v": V}], {}, clips, None, reads)
    assert [round(g["a"]) for g in got] == [1000, 5000, 2000, 7000, 8000, 3000, 6000], [round(g["a"]) for g in got]
    assert [(g["star"], g["bonus"]) for g in got] == [(True, 4), (True, 2), (False, 1), (False, 0), (False, 0), (False, -1), (False, -2)], got
    assert got[1]["core"] == (5000, 5030) and got[0]["core"] == (1000, 1030)
    text = judge.evidence(got[0])
    assert "20 of 58 Shorts" in text and "Clipped by 12 viewers" in text and "“Kelly retires 😭”" in text, text
    assert "STORY" not in judge.evidence(got[5]) and daily._story(got[5]) == "" and daily._story(got[1]) == "panda skin"
    assert "20 times" in daily.because(got[0]) and "5 people" in daily.because(got[2]) and "guess" in daily.because(got[3])
    assert "700,000" in daily.because({**got[0], "proven": [won(0, 9, 700_000)]})
    # A story is told once a day, so its third scene waits behind everything else, unless it already earned money.
    reads = {URL: [told(1005, strong), told(4000, strong), told(5000, strong), told(6000, strong, 99), told(7000, fair), told(8000)]}
    with swapped((daily, "_not_a_game", lambda u: [])):
        got = daily.scenes_of([{"url": URL, "start": 0, "end": None, "v": V}], {}, clips, {URL: [won(5000, 5030, 90_000)]}, reads)
    assert [round(g["a"]) for g in got] == [5000, 1000, 7000, 2000, 3000, 8000, 6000, 4000], [round(g["a"]) for g in got]


def test_known_stories():
    """The campaign's Shorts are sorted into stories by Claude, but counted here."""
    got = [{"id": str(k), "title": f"title {k} #tag", "views": v} for k, v in enumerate([50_000, 20_000, 12_000, 3000] + [1500] * 16 + [900])]
    answer = {"stories": [{"story": "A", "who": ["Clix"], "numbers": [1, 2, 3, 4, 99, "x"]}, {"story": "B", "who": [], "numbers": list(range(4, 13))},
                          {"story": "C", "who": [], "numbers": [13]}]}
    camp = {"id": "c", "title": "Cup", "hashtags": ["#cup"]}
    asked = []
    def claude(prompt, model, **k):
        asked.append(prompt)
        return json.dumps(answer)
    with tempfile.TemporaryDirectory() as d, swapped((stories, "STORIES", Path(d)), (shorts, "of_campaign", lambda *a: got), (pick, "_claude", claude)):
        k = stories.known(camp, "sonnet")
        assert (k["n"], k["won"]) == (20, 3) and [(s["story"], s["n"], s["won"], s["best"]) for s in k["stories"]] == \
            [("A", 4, 3, 50_000), ("B", 8, 0, 1500)], k
        assert k["stories"][0]["times"] == 2.33 and k["stories"][1]["times"] == 0.5, k
        assert stories.good(k["stories"][0]) and "#tag" not in asked[0] and "\n1 title 0\n" in asked[0]
        assert stories.known(camp, "sonnet") == k and len(asked) == 1  # once a day
        streams = [{"v": {"name": "Loeya", "login": "loeya"}}, {"v": {"name": "Clix", "login": "clix"}}]
        assert [s["v"]["login"] for s in stories.order(streams, k)] == ["clix", "loeya"] and stories.order(streams, None) == streams
        got[:] = got[:5]
        assert stories.known({**camp, "id": "new"}, "sonnet") is None and stories.known({"id": None}, "sonnet") is None
    def limit(*a, **k):
        raise pick.ClaudeLimit("used up")
    got[:] = got * 5
    for problem, wanted in ((limit, pick.ClaudeLimit), (lambda *a, **k: "no idea", None)):
        with tempfile.TemporaryDirectory() as d, swapped((stories, "STORIES", Path(d)), (shorts, "of_campaign", lambda *a: got), (pick, "_claude", problem)):
            try:
                k = stories.known(camp, "sonnet")
                assert wanted is None and k["stories"] == [], k
            except pick.NoClaude as e:
                assert type(e) is wanted


def test_reading():
    """Streams are read once, only so many hours a day, and what is found carries the story it tells."""
    k = {"n": 100, "won": 10, "stories": [story("A", 9, 5, 2.4), story("B", 9, 2, 1.4), story("C", 50, 0, 0.3)]}
    streams = [{"url": f"u/{n}", "start": 0, "end": None, "v": {**V, "id": str(n), "duration": 10_000}} for n in (1, 2)]
    asked, broken = [], []
    def claude(prompt, model, **_):
        asked.append(prompt)
        if broken:
            raise broken[0]
        t = tools.hms(pick._seconds(re.search(r"^\[(\S+)\]", prompt, re.M)[1]) + 600)
        return json.dumps({"moments": [{"start": t, "end": t, "what": "w", "title": "t", "story": "S2", "score": 70},
                                       {"start": t, "end": "0:00:01", "what": "w", "title": "t", "story": "S9", "score": "80"},
                                       {"start": "9:00:00", "end": "9:00:10"}, {"what": "no time"}]})
    def piece(url, a, b, out, height):
        out.write_bytes(b"x")
        return out, a
    def said(f, at):
        return [{"start": at + 60 * n, "end": at + 60 * n + 5, "text": f"line {n}"} for n in range(80)]
    with tempfile.TemporaryDirectory() as d, swapped((stories, "READ", Path(d) / "read"), (stories.hls, "piece", piece),
                                                     (stories.transcribe, "said", said), (pick, "_claude", claude)):
        go = lambda hours, known=k: stories.moments(streams, {"id": "c", "title": "Cup"}, known, {"u/1": [clip(100, 130, 1, "a", "Kelly nooo")]},
                                                    Path(d), "sonnet", hours)
        out = go(3)
        assert list(out) == ["u/1"] and len(asked) == 2, out  # both parts of the first stream
        assert "S1. A" in asked[0] and "S3. " not in asked[0] and "hardly watched: C" in asked[0] and "(a viewer clipped this: Kelly nooo)" in asked[0]
        m = out["u/1"]
        assert len(m) == 4 and m[0]["story"]["story"] == "B" and m[1]["story"] is None and m[0]["end"] - m[0]["t"] == 10, m
        assert list(go(3)) == ["u/1", "u/2"] and len(asked) == 4  # the next day: the other one
        assert list(go(3)) == ["u/1", "u/2"] and len(asked) == 4  # and then nothing is left to read
        assert go(3, {**k, "won": 25}) and len(asked) == 6  # many more winners by now: read again
        broken.append(ValueError("odd answer"))
        (Path(d) / "read" / "1.json").unlink()
        assert list(go(3)) == ["u/2"]
        broken[0] = pick.ClaudeLimit("used up")
        try:
            go(3)
            raise SystemExit("should have failed")
        except pick.ClaudeLimit:
            pass
        assert not list(Path(d).glob("said_*"))


def test_campaign_value():
    """Campaigns are ranked by what a clip can earn there: paid clips and views so far, not an empty field."""
    import time
    cfg = {"category_boost": {"Streamer": 1.6}}
    now = time.time() * 1000
    base = {"category": "Streamer", "type": "cpm", "rate_per_1k": 1.0, "budget_left": 5000, "budget_total": 10_000, "submissions": 0,
            "launched_ms": now - 7 * 86400_000, "platform_rates": {"youtube": {"rate_per_1k": 1.0, "min_payout": 10}},
            "rules": {"approved_channels": ["clix"], "min_views": 10_000}}
    paid = lambda clips, day, views, vday=100_000: {"clips": clips, "clips_a_day": day, "views": clips * views, "views_a_day": vday, "on_hold": False}
    cup = {**base, "paid": paid(121, 21, 34_000), "shorts": {"n": 749, "won": 88}}
    empty = {**base, "paid": paid(0, 0, 0, 0)}
    s = lambda c: finder.score(c, cfg)
    assert 0.1 < finder.chance(cup) < 0.13 and finder.chance(empty) < 0.03
    assert s(cup) > 5 * s(empty) and s({**empty, "launched_ms": now - 3600_000}) > s(empty)  # brand-new: not judged yet
    assert s({**cup, "budget_left": 100}) < 0.3 * s(cup)  # its money is gone before our clip is paid
    assert s({**cup, "best_rate": 0.0}) == 0 and s({**cup, "best_rate": 0.5}) < s(cup)  # what our platforms are paid counts
    assert s({**cup, "paid": {**cup["paid"], "on_hold": True}}) < 0.1 * s(cup)
    assert s({**cup, "rules": {**cup["rules"], "no_ai_edits": True}}) < 0.1 * s(cup)
    assert s({**cup, "rules": {**cup["rules"], "min_views": 250_000}}) < 0.5 * s(cup)
    assert s({k: v for k, v in cup.items() if k not in ("paid", "shorts", "rules", "platform_rates")}) > 0  # before its page is read


def test_campaign_numbers():
    """The campaign page's own numbers, and the views on YouTube's hashtag page."""
    payload = ('x"metrics":{"approvedSubmissionCount":5,"creatorCount":3,"totalViews":90000,"budgetSpentCents":9000,"chartPoints":['
               + ",".join(f'{{"bucket":"d{k}","approvedSubmissionCount":{a},"totalViews":{v}}}' for k, (a, v) in
                          enumerate([(0, 0), (0, 0), (1, 10_000), (1, 20_000), (3, 60_000), (9, 9)]))
               + ']},"submissionsOnHold":true')
    p = contentrewards._paid(payload)
    assert (p["clips"], p["people"], p["spent"], p["views_a_day"], p["on_hold"]) == (5, 3, 90.0, 30_000, True), p
    assert p["clips_a_day"] == 1.67 and [round(finder.chance({"paid": {"clips_a_day": a}}), 2) for a in (76, 14, 0.8)] == [0.38, 0.17, 0.05] and contentrewards._paid("nothing") is None
    assert [shorts._views(t) for t in ("3.2K views", "1.1M views", "950 views", "No views")] == [3200, 1_100_000, 950, None]
    item = {"shortsLockupViewModel": {"entityId": "shorts-shelf-item-mUQaJw5_isU", "accessibilityText": "Clix, wow 😭 #cup, 3.2 thousand views - play Short",
                                      "overlayMetadata": {"secondRow": {"metadataParts": [{"text": {"content": "3.2K views"}}]}}}}
    assert shorts._page({"a": [item]}) == [{"id": "mUQaJw5_isU", "views": 3200, "title": "Clix, wow 😭 #cup"}]
    pages = {"cup": [{"id": "1", "title": "x", "views": 5}], "nalopia": [{"id": "2", "title": "Nalopia #uefn", "views": 7}, {"id": "3", "title": "Nalopia", "views": 9}],
             "uefn": [{"id": "4", "title": "somebody #uefn", "views": 9}, {"id": "2", "title": "Nalopia #uefn", "views": 7}]}
    with swapped((shorts, "listed", lambda tag, pages_=0: pages[tag])):
        assert [s["id"] for s in shorts.of_campaign(["#Cup", "#uefn"], ["Clix"])] == ["1"]  # its own hashtag is enough
        assert [s["id"] for s in shorts.of_campaign(["#uefn"], ["Nalopia"])] == ["2"]
        assert shorts.of_campaign(["#uefn"], []) == [] and shorts.of_campaign([], ["Nalopia"]) == []
        pages["avatar"] = [{"id": str(k), "title": "a film from 2009", "views": 50_000} for k in range(40)]
        assert shorts.of_campaign(["#avatar"], [], 1) == [] and len(shorts.of_campaign(["#avatar"], [], 20)) == 40  # fans' old hashtag


def noise(seconds, seed):
    """A made-up recording: tones that jump around, so it has peaks to recognise like speech and game sound do."""
    import numpy as np
    rng, n = np.random.default_rng(seed), int(seconds * proven.RATE)
    out = np.zeros(n, np.float32)
    for _ in range(int(seconds * 12)):
        a, length = rng.integers(0, max(n - 2400, 1)), rng.integers(800, 2400)
        out[a:a + length] += np.sin(2 * np.pi * rng.uniform(150, 3000) * np.arange(length) / proven.RATE).astype(np.float32)[:n - a] * 0.2
    return out + rng.normal(0, 0.005, n).astype(np.float32)


def test_find_by_sound():
    """Clips made from a stream are found in it, also with music on top or cut together from pieces; others aren't."""
    import numpy as np
    stream = noise(400, 1)
    h, t = proven.marks(stream)
    order = np.argsort(h, kind="stable")
    marks, sec = (h[order], t[order]), proven.RATE
    def at(x):
        return [(round(a), round(b)) for _, a, b, _ in proven.places(marks, proven.marks(x.astype(np.float32)))]
    one = stream[120 * sec:145 * sec]
    (a, b), = at(one * 0.5 + 0.5 * noise(25, 2))
    assert abs(a - 120) <= 2 and abs(b - 145) <= 2, (a, b)
    pieces = at(np.concatenate([stream[200 * sec:215 * sec], stream[230 * sec:240 * sec]]))
    assert len(pieces) == 2 and abs(pieces[0][0] - 200) <= 2 and abs(pieces[1][1] - 240) <= 2, pieces
    assert at(noise(30, 3)) == [] and at(np.zeros(100)) == []


def test_post_time():
    from finder.contentrewards import post_time
    assert int(post_time("https://www.tiktok.com/@a/video/7581234567890123456")) == 1765143724
    assert int(post_time("https://x.com/a/status/1998765432109876543")) == 1765377788
    assert int(post_time("https://www.instagram.com/reel/DhRn7zaRYq5/")) == 1797995205
    assert post_time("https://www.youtube.com/watch?v=x_zvLsNY31o") is None and post_time("") is None
    assert proven._covered([(5, 9), (0, 3), (2, 6), (20, 21)]) == 10


def test_moments():
    """The campaign's best clips are placed in the right stream; small ones, strangers and trouble don't matter."""
    import numpy as np
    sec, long, other = proven.RATE, noise(4000, 4), noise(300, 5)
    other[50 * sec:52 * sec] = long[701 * sec:703 * sec]  # the same jingle in another stream isn't the clip
    lone = noise(60, 7)
    lone[10 * sec:12 * sec] = long[2000 * sec:2002 * sec]
    sounds = {"https://v/a": long[3580 * sec:3625 * sec], "https://v/b": long[700 * sec:720 * sec], "https://v/c": noise(20, 6),
              "https://v/jingle": lone}
    top = [{"views": v, "title": u, "by": u, "platform": "x", "video": u} for u, v in
           (("https://v/a", 50_000), ("https://v/b", 20_000), ("https://v/c", 15_000), ("https://v/jingle", 12_000), ("https://v/small", 400))]
    streams = [{"url": "u/2", "start": 0, "end": None, "v": {"duration": 300, "created": 9e5}},
               {"url": "u/1", "start": 100, "end": 3900, "v": {"duration": 4000, "created": 1e6}}]
    def piece(url, a, b, out, height):
        a = a // 10 * 10
        np.save(out.with_suffix(".npy"), (other if url == "u/2" else long)[int(a) * sec:int(b) * sec])
        return out.with_suffix(".npy"), a
    with tempfile.TemporaryDirectory() as d, swapped(
            (proven.contentrewards, "top_clips", lambda cid: top), (proven.hls, "piece", piece),
            (proven, "sound", lambda src: sounds[src] if src in sounds else np.load(src))):
        got = proven.moments("c", streams, Path(d))
        assert not list(Path(d).iterdir())
        assert list(got) == ["u/1"] and [c["views"] for c in got["u/1"]] == [50_000, 20_000], got
        a, b = got["u/1"]  # the first one runs over the border of two hours
        assert abs(a["t"] - 3580) <= 3 and abs(a["end"] - 3625) <= 3 and abs(b["t"] - 700) <= 2, got
        assert proven.moments(None, streams, Path(d)) == {}
        for c in top:
            c["posted"] = 1e6 + 1000  # after the moment of the second clip, before the one of the first: can't be from it
        assert [c["views"] for c in proven.moments("c", streams, Path(d))["u/1"]] == [20_000]
    def broken(cid):
        raise OSError("no page")
    with swapped((proven.contentrewards, "top_clips", broken)):
        assert proven.moments("c", streams, Path(".")) == {}


def test_same_moment_from_two_players():
    a = {**crowd.scenes([clip(100, 130, 5, "a")])[0], "clock": 1000, "vod": "1", "key": "1_100"}
    b = {**crowd.scenes([clip(50, 85, 5, "b"), clip(52, 84, 5, "c")])[0], "clock": 1048, "vod": "2", "key": "2_50"}
    far = {**crowd.scenes([clip(900, 930, 5, "b")])[0], "clock": 1048, "vod": "2", "key": "2_900"}
    found = [a, b, far]
    crowd.link_views(found)
    assert a["same_as"] == ["2_50"] and a["elsewhere"] == 2 and b["same_as"] == ["1_100"] and not far["same_as"]
    p = [{"clock": g["clock"], "at": 0, "start": g["a"], "end": g["b"], "n": k, "vod": g["vod"]} for k, g in enumerate(found)]
    assert [x["n"] for x in daily._one_view(p)] == [0, 2]
    # Somebody who watches the other one's stream shows the moment some seconds later; a minute later it is another moment.
    one = {"clock": 1000, "at": 0, "start": 100, "end": 112, "vod": "1"}
    assert len(daily._one_view([one, {**one, "start": 120, "end": 131, "vod": "2"}])) == 1
    assert len(daily._one_view([one, {**one, "start": 172, "end": 184, "vod": "2"}])) == 2
    assert len(daily._one_view([one, {**one, "start": 113, "end": 125}])) == 2  # one stream: the next moment
    # A clip was made of the first one's stream: its moment is gone from the other streams too, the ones around it aren't.
    def left(t, vod, made):
        v = {"id": vod, "name": "x", "created": 1000, "duration": 9000}
        state = {"https://www.twitch.tv/videos/1": {"clips": [{"start": made, "end": made + 12}]}}
        url = f"https://www.twitch.tv/videos/{vod}"
        with swapped((daily, "_not_a_game", lambda url: [])):
            return len(daily.scenes_of([{"v": {**v, "id": "1"}, "url": "https://www.twitch.tv/videos/1", "start": 0, "end": None},
                                        {"v": v, "url": url, "start": 0, "end": None}][vod == "1":], state, {url: [clip(t, t + 10)]}))
    assert left(118, "2", 100) == 0 and left(140, "2", 100) == 1 and left(102, "1", 100) == 0 and left(118, "1", 100) == 1


def test_other_views():
    """A pick's moment is found on the other streams by its sound, and the stream where it looks best is taken."""
    import numpy as np
    show = noise(400, 1)
    sec = proven.RATE
    late = 0.6 * np.concatenate([np.zeros(7 * sec, np.float32), show])[:len(show)] + 0.4 * noise(400, 2)  # watches along, 7 s behind
    sounds = {"1": show, "2": late[40 * sec:], "3": noise(400, 3)}  # the second stream began 40 s after the first
    created = {"1": 1000, "2": 1040, "3": 1040, "4": 5000}  # the fourth one began much later
    streams = [{"url": f"https://www.twitch.tv/videos/{k}", "v": {"id": k, "name": f"S{k}", "created": created[k], "duration": 355},
                "start": 0.0, "end": None} for k in "1234"]
    asked = []
    def piece(url, a, b, out, height=0):
        k = url[-1]
        asked.append(k)
        at = a // 10 * 10
        return types.SimpleNamespace(unlink=lambda missing_ok: None, sound=sounds[k][int(at * sec):int((b // 10 + 1) * 10 * sec)]), at
    p = {"clock": 1000, "at": 100.0, "start": 20.0, "end": 34.0, "vod": "1", "url": streams[0]["url"], "key": "1_100", "who": "S1", "id": 4,
         "title": "First", "what": "a fight", "told": [], "proven": [], "bonus": 2, "score": 7, "people": 4, "star": True, "words": [], "same": []}
    clips = {streams[1]["url"]: [clip(90, 100, by="a"), clip(300, 320, by="b")]}
    with swapped((hls, "piece", piece), (proven, "sound", lambda f: f.sound)):
        got = views.others(p, streams, clips, Path("x"), 2)
        assert [g["vod"] for g in got] == ["2"] and abs(got[0]["a"] - (120 - 40 + 7)) < 0.3 and got[0]["people"] == 1, got
        assert set(asked) == {"1", "2", "3"}, asked
        assert views.others({**p, "clock": 90_000}, streams, clips, Path("x"), 2) == [] and len(asked) == 3
        cfg = {**daily.CFG, "refine_model": "x", "direction": ""}
        def compare(answer, picks=(p,), **more):
            def edit(scenes, work, what, rules, n, *a, note=""):
                assert [s["id"] for s in scenes] == [1, 2] and scenes[0]["same"] == [2] and not scenes[0]["star"], scenes
                assert n == 1 and "SAME MOMENTS" in note and scenes[1]["told"][0]["what"] == "a fight"
                if isinstance(answer, Exception):
                    raise answer
                return [{**scenes[k], "start": 15.0, "end": 28.0, "score": 6, "title": "Second", "why": ""} for k in answer], [], {}
            ready = lambda scenes, *a: [{**s, "at": s["a"] - 15, "id": 1, "words": []} for s in scenes]
            with swapped((judge, "edit", edit), (daily, "prepare", ready)):
                return daily.best_views(list(picks), streams, clips, {"title": "c", "rules_text": ""}, Path("x"), {**cfg, **more}, "names")
        better, first = compare([1])
        assert better["vod"] == "2" and better["bonus"] == 2 and better["instead_of"] == "1_100" and first is p, better
        assert len(daily._one_view([better, first])) == 1  # once one of them is made, the other isn't
        assert compare([0]) == [p] and compare([]) == [p] and compare(RuntimeError("x")) == [p] and compare([1], other_views=0) == [p]
        assert compare([1], min_score=9) == [p]  # a weak one isn't worth the change
        with swapped((views, "others", lambda *a: 1 / 0)):  # trouble with it never costs the clips
            assert daily.best_views([p], streams, clips, {"title": "c", "rules_text": ""}, Path("x"), cfg, "") == [p]
        try:
            compare(pick.ClaudeLimit("5pm"))
            assert False, "a used-up plan must stop the run"
        except pick.NoClaude:
            pass


def test_settle():
    w = [{"start": 1.0, "end": 1.4, "word": "a"}, {"start": 2.0, "end": 3.0, "word": "b"}, {"start": 5.0, "end": 6.0, "word": "c"}]
    assert daily.settle(w, 2.2, 5.8) == (1.9, 6.25)   # mostly inside: both words kept whole
    assert daily.settle(w, 2.8, 5.2) == (3.02, 4.97)  # mostly outside: both left out
    assert daily.settle(w, 1.6, 4.0) == (1.6, 4.0)    # already between words
    # Talk without a pause: a clip that starts on "oh" has nothing of "where this" in it, also when the times overlap.
    for this_end in (1.9, 1.95):
        w = [{"start": 1.0, "end": 1.4, "word": "where"}, {"start": 1.4, "end": this_end, "word": "this"},
             {"start": 1.92, "end": 2.2, "word": "oh"}, {"start": 2.2, "end": 2.6, "word": "my"}, {"start": 2.6, "end": 3.0, "word": "egg"}]
        s, e = daily.settle(w, judge._start_on(w, 2), judge._end_on(w, 3, 0.5))
        assert 1.9 < s <= 1.92 and 2.6 <= e <= 2.62, (s, e)
        assert [x["word"] for x in w if s <= (x["start"] + x["end"]) / 2 <= e] == ["oh", "my"]
    assert judge._start_on(w, 0) == 0.85  # a pause before it: a little air


def test_same_words():
    """A clip begins and ends with the words Claude chose. A third of the first clips ended on the "I" or "we" of the next sentence."""
    w = [{"start": a, "end": b, "word": t} for a, b, t in (
        (1.0, 1.3, "Okay."), (1.3, 1.6, "Lucka"), (1.6, 2.0, "is"), (2.0, 2.5, "so"), (2.5, 2.9, "calm."), (2.9, 3.0, "I"), (3.0, 3.4, "mean"))]
    cut = lambda ws, se: " ".join(ws[k]["word"] for k in judge.inside(ws, *daily.settle(ws, *se)))
    for i_ends in (3.0, 2.9):  # words without a length exist too
        w[5]["end"] = i_ends
        assert cut(w, (judge._start_on(w, 1), judge._end_on(w, 4, 0.5))) == "Lucka is so calm."
    # Another speech model writes the final subtitles: other times, no full stops.
    p = {"at": 100.0, "start": judge._start_on(w, 1), "end": judge._end_on(w, 4, 0.5), "first": {"said": ["Lucka", "is", "so"], "t": 1.3, "lead": 0},
         "last": {"said": ["is", "so", "calm."], "t": 2.9, "tail": 0.5}}
    for late in (-0.4, -0.2, 0.0, 0.2, 0.4):
        final = [{"start": x["start"] + 5 + late, "end": x["end"] + 5 + late, "word": x["word"].strip(".")} for x in w]
        assert cut(final, judge.same_cut(p, final, 95.0)) == "Lucka is so calm", late
    # A word it heard differently doesn't matter; when all are different, the times count. Seconds without words stay.
    final = [{**x, "start": x["start"] + 5.3, "end": x["end"] + 5.3} for x in w]
    final[2]["word"] = "was"
    assert cut(final, judge.same_cut(p, final, 95.0)) == "Lucka was so calm."
    for q, ws in ((p, [{**x, "word": "hm"} for x in final]), ({**p, "first": None, "last": None}, final)):
        assert judge.same_cut(q, ws, 95.0) == (p["start"] + 5, p["end"] + 5)
    # Said twice: the nearest one. A lead before the first word stays.
    twice = w + [{**x, "start": x["start"] + 1.2, "end": x["end"] + 1.2} for x in w[4:5]]
    assert judge._find(twice, ["calm"], 2.9, True) == 4 and judge._find(twice, ["calm"], 4.0, True) == 7 and judge._find(twice, ["calm"], 5.0, True) is None
    assert abs(judge.same_cut({**p, "first": {**p["first"], "lead": 2}}, final, 95.0)[0] - (6.6 - 2.15)) < 1e-6


def words(text, start=0.0, step=0.4):
    return [{"start": round(start + k * step, 2), "end": round(start + k * step + 0.3, 2), "word": t}
            for k, t in enumerate(text.split())]


SAID = "bro what is your real name wait what is it Nicholas no way your name is Nicholas dude who even are you I am leaving this lobby right now " * 3


def fake_claude(answers):
    def call(prompt, model, cwd=None, read_files=False):
        for f in re.findall(r"^(?:PICTURE: |- )(\S+\.jpg)", prompt, re.M):
            assert (Path(cwd) / f).exists(), f
        a = answers.pop(0)
        return "Here you go:\n" + json.dumps(a) if isinstance(a, dict) else a
    return call


def test_edit():
    s = {"id": 1, "who": "Jynxzi", "length": 60.0, "words": words(SAID), "sheet": Path("s.jpg"), "n": 3, "people": 3,
         "core": (5, 20), "clips": [clip(5, 20)]}
    base = {"scene": 1, "start_word": 5, "end_word": 40, "lead": 1, "tail": 9, "score": 8, "gameplay": True, "allowed": True,
            "title": "Jynxzi gets roasted 😭 #jynxzi.", "about": "Jynxzi meets a rude teammate", "spelling": {"Nicholas": "Nick"}}
    ans = [{"clips": [base, {**base, "title": "“totally made up words here”", "title_2": "“dude who even are you”"},
                      {**base, "gameplay": False}, {**base, "end_word": 6}, {**base, "scene": 7},
                      {**base, "start_word": None, "end_word": None, "start": 10, "end": 30}]}]
    with swapped((pick, "_claude", fake_claude(ans))), tempfile.TemporaryDirectory() as d:
        (Path(d) / "s.jpg").write_bytes(b"x")
        good, bad, _ = judge.edit([s], Path(d), "test", "no rules", 4, "opus")
    assert len(good) == 3 and len(bad) == 2, (good, bad)
    assert good[0]["title"] == "Jynxzi gets roasted", good[0]["title"]
    # 1 s of lead; the 2 s tail is given up because the next word follows right away.
    assert abs(good[0]["start"] - (5 * 0.4 - 1.15)) < 1e-6 and abs(good[0]["end"] - (41 * 0.4 - 0.05)) < 1e-6
    said = SAID.split()
    assert good[0]["first"] == {"said": said[5:8], "t": 2.0, "lead": 1} and good[0]["last"] == {"said": said[38:41], "t": 16.3, "tail": 2}
    assert good[2]["first"] is None and good[2]["last"] is None  # chosen in seconds
    gap = words("a b c") + words("d", 9.0)
    assert judge._end_on(gap, 2, 2) == gap[2]["end"] + 2 and judge._end_on(gap, 3, 0.5) == gap[3]["end"] + 0.5
    assert good[1]["title"] == "“dude who even are you”"
    assert (good[2]["start"], good[2]["end"]) == (10, 30)
    assert {b["problem"] for b in bad} == {"not gameplay", "no usable start or end"}


def test_post_text():
    camp = {"hashtags": ["#fortnitecreative", "#uefn"], "must_name": ["Sydeon", "Masayoshi"]}
    cfg = {"ad_label": "#ad", "default_hashtags": ["#gaming"]}
    t, d = daily.post_text({"title": "Sydeon loses it", "about": "The fucking worst round ever", "who": "Sydeon", "emoji": "😭"}, camp, cfg)
    assert t == "Sydeon loses it 😭 #fortnitecreative #uefn #sydeon" and d == "#ad The f****** worst round ever #fortnitecreative #uefn", (t, d)
    t, d = daily.post_text({"title": "Sydeon " + "a" * 65, "about": "", "who": "Sydeon", "emoji": "😭"}, camp, cfg)
    assert len(t) <= 100 and t.endswith("😭 #fortnitecreative #uefn"), t
    t, d = daily.post_text({"title": "“no way”", "about": "Worst round", "who": "Sydeon"}, None, cfg)
    assert d == "#ad Sydeon: Worst round #gaming"


def test_subtitles():
    """Three words at a time, never the end of one sentence with the start of the next, and no commas or full stops."""
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "a.ass"
        render.write_ass(words("Bella! Please, Bella, take it home. Oh wow, she did it... What? Yes"), "", 1000, f)
        lines = [re.sub(r"\{.*?\}", "", x.split(",,")[-1]) for x in f.read_text(encoding="utf-8").splitlines() if x.startswith("Dialogue: 0")]
    assert list(dict.fromkeys(lines)) == ["BELLA!", "PLEASE BELLA", "TAKE IT HOME", "OH WOW SHE", "DID IT", "WHAT?", "YES"], lines


def test_vocab_hint():
    """Whisper gets names in ordinary sentences: those of the streamers, the campaign's rules, its stories and viewers' titles."""
    clips = [{"title": t} for t in ("How did Reddysh survive this", "Loeya's GTA Plans", "LETS GOOO", "OMG Lucka just wiped Daya", "Holy Clutch", "",
                                    "they won the Girlies Cup again", "this GirliesCup is so hard")]
    with tempfile.TemporaryDirectory() as d, swapped((stories, "STORIES", Path(d))):
        (Path(d) / "c1.json").write_text(json.dumps({"stories": [{"story": "x", "who": ["Lucka", "Kelly Link"]}, {"story": "y", "who": []}]}))
        got = daily.vocab_hint(["Clix", "clix", "AussieAntics"], {"id": "c1", "title": "$10,000 Girlies Cup Clipping Campaign", "must_name": ["Qtrix"]}, clips)
        assert got.startswith("Welcome to Girlies Cup! Today we watch Clix, AussieAntics, Qtrix, Lucka, Kelly Link, Reddysh, Daya. "), got
        assert daily.vocab_hint(["Jynxzi"], None, []).startswith("Welcome to the stream! Today we watch Jynxzi. ")
        assert "watch a game." in daily.vocab_hint([""], {"title": "Campaign"}, [])
        long = daily.vocab_hint([f"Player{k}" for k in range(200)], None, [])  # it reads only so much, and the end has to be in it
        assert len(long) < 560 and long.endswith("let's go!"), len(long)


def test_words_retry():
    """faster-whisper trips over some pieces: once more with silence behind it, then with other settings."""
    seen = []
    def flaky(media, model, hint="", **settings):
        seen.append(settings)
        if len(seen) < 3:
            raise IndexError("boolean index did not match")
        return ["ok"]
    with swapped((transcribe, "_word_list", flaky), (transcribe, "_stuck", lambda ws: False)):
        assert transcribe.words(Path("x")) == ["ok"] and seen[:2] == [{}, {"silence": 1.0}] and len(seen) == 3 and "silence" not in seen[2]
        assert transcribe.words(Path("x"), fresh=True) == ["ok"] and seen[3] == {"condition_on_previous_text": False}
        flaky_always = lambda *a, **k: (_ for _ in ()).throw(IndexError("never"))
        with swapped((transcribe, "_word_list", flaky_always)):
            try:
                transcribe.words(Path("x"))
                assert False, "nothing heard and no error"
            except IndexError:
                pass
    import numpy as np
    heard = []
    class Whisper:
        def transcribe(self, sound, **settings):
            heard.append((len(sound), settings["hotwords"]))
            return [], None
    with swapped((transcribe, "_samples", lambda media: np.ones(100, np.float32)), (transcribe, "_model", lambda name, dev: Whisper())):
        assert transcribe._word_list(Path("x"), "m", "a hint") == [] == transcribe._word_list(Path("x"), "m", silence=1.0)
    assert heard == [(100, "a hint"), (100 + transcribe.RATE, None)], heard
    asked = []
    class Said:
        def transcribe(self, sound, **settings):
            word = types.SimpleNamespace(start=0.5, end=1.0, word=" hi", probability=0.9)
            return [types.SimpleNamespace(words=[word])], None
    with swapped((transcribe, "_samples", lambda *a: asked.append(a[1:]) or np.ones(9, np.float32)), (transcribe, "_model", lambda name, dev: Said())):
        assert transcribe.words(Path("x"), "m", part=(7.0, 12.0)) == [{"start": 7.5, "end": 8.0, "word": "hi", "p": 0.9}] and asked == [(7.0, 5.0)]
    # Whisper caught in a loop: tried again with settings that don't allow it. Excited people do repeat themselves.
    said = lambda text, each: [{"start": k * each, "end": (k + 1) * each, "word": w} for k, w in enumerate(text.split())]
    loop, real = said("oh " + "Chill, " * 60, 0.03), said("no " * 12 + "let's go " * 5, 0.2)
    assert transcribe._stuck(loop) and transcribe._stuck(said("so good " * 40, 0.3)) and not transcribe._stuck(real)
    tries = []
    def caught(media, model, hint="", **settings):
        tries.append(settings)
        return real if settings.get("no_repeat_ngram_size") else loop
    with swapped((transcribe, "_word_list", caught)):
        assert transcribe.words(Path("x")) == real and len(tries) == 2


def test_missed_line():
    """The final speech model skips a line now and then: the first one's words fill the hole, without saying a word twice."""
    first = words("now there's only two left Victoria oh my god I can't believe it")  # 0.4 s a word
    late = lambda ws: [{**w, "start": w["start"] + 10, "end": w["end"] + 10} for w in ws]
    text = lambda ws: " ".join(w["word"] for w in ws)
    whole = text(first)
    for keep in (slice(5, None), slice(0, 5), slice(0, 0), slice(None)):  # the start, the end, everything or nothing is missing
        got = daily._with_missed(late(first)[keep], late(first))
        assert text(got) == whole and got == sorted(got, key=lambda w: w["start"]), (keep, text(got))
    gap = late(first[:3] + first[8:])
    gap[2] = {"word": "Only!", "start": 10.72, "end": 10.74}  # heard a little earlier here, and "god" a little later:
    gap[3] = {"word": "God,", "start": 13.57, "end": 13.59}   # still not said twice
    assert text(daily._with_missed(gap, late(first))) == "now there's Only! two left Victoria oh my God, I can't believe it"
    assert daily._with_missed(late(first[:3] + first[5:]), late(first)) == late(first[:3] + first[5:])  # two words are no line


def test_second_try():
    """Where the two speech models disagree in the clip, the final one listens again, and the likelier version counts."""
    true, loop = words("Peterbot is up there with ten kills and nobody can stop him now " * 3), words("hit the VOD like " * 10)
    calls = []
    def go(first, *versions):
        calls.clear()
        def heard(src, model, hint="", fresh=False, part=None):
            calls.append(part or fresh)
            return versions[len(calls) - 1]
        with swapped((transcribe, "words", heard)):
            return daily.heard(Path("x"), first, 2.0, 14.0, {"final_model": "m"}, "")
    near = [{**w, "start": w["start"] + 0.2, "end": w["end"] + 0.2} for w in true]
    assert go(true, near) == near and calls == [False]           # they agree: heard once
    assert go(true, loop, near) == near and calls == [False, True]
    assert go(true, near[:20], loop) == near[:20] + [w for w in true if w["start"] > near[19]["end"] + 0.05] and calls == [False, True]
    assert go(true, near[:3] + loop[:2] + near[6:]) and calls == [False]  # wrong before the clip starts: nobody sees it
    assert go([], loop) == loop and calls == [False]             # nothing to compare with
    # Both missed the same lines: that stretch is listened to by itself, but only what is in the clip.
    hole = true[:8] + true[18:]
    assert go(hole, hole, true[8:18]) == true and calls == [False, (true[7]["end"], true[18]["start"])], calls
    assert go(true[:30], true[:30], []) == true[:30] and calls == [False], calls   # it ends 1.7 s before the clip does
    assert go(true[:26], true[:26], true[26:30]) == true[:30] and calls == [False, (true[25]["end"], 14.0)], calls
    assert go(true[15:], true[15:], []) == true[15:] and calls == [False, (2.0, true[15]["start"])], calls
    # The words around skipped lines are stretched: one here for 2 s, and an "oh" stands alone in the middle.
    long, oh = {**true[7], "end": true[7]["start"] + 2}, {"word": "Now?", "start": 5.5, "end": 5.8}
    skipped = true[:7] + [long, oh] + true[20:]
    got = go(skipped, skipped, true[9:20])
    assert [w["word"] for w in got] == [w["word"] for w in true[:8] + true[9:]], got
    assert calls == [False, (true[7]["start"] + 0.7, true[20]["start"])] and got[7]["end"] == true[7]["start"] + 0.7, calls
    crazy = true[:8] + [{"word": "Crazy!", "start": 5.0, "end": 5.3}] + true[20:]
    assert go(crazy, crazy, true[9:20]) == crazy and len(calls) == 2  # only the commentators: the streamer's own word stays
    # Made up from noise (it isn't sure), or no more than before: left as it was.
    assert go(hole, hole, [{**w, "p": 0.3} for w in true[8:18]]) == hole and go(hole, hole, true[8:10]) == hole
    assert daily._thin([], 0, 20) == [] and daily._thin([], 0, 9) == [(0, 9)]  # a long one is music or a quiet game
    assert daily._same_words([], [], 0, 9) == 1 and daily._same_words(true, [], 0, 9) == 0 and daily._same_words(true, true, 0, 9) == 1


def test_recut():
    """A clip cut by hand gets the same careful subtitles: two speech models, and the likelier version counts."""
    import clipper.__main__ as m
    true, loop, asked, got = words("Peterbot is up there with ten kills and nobody can stop bob now " * 6), words("hit the VOD like " * 18), [], {}
    def heard(src, model, hint="", fresh=False, part=None):
        asked.append((model, fresh))
        return true if model == "auto" or fresh else loop
    def rendered(src, ws, title, out, **how):
        out.write_bytes(b"x")
        got.update(words=" ".join(w["word"] for w in ws), title=title)
        return {"kind": "crop"}
    a = types.SimpleNamespace(campaign="", start="1:40", end="1:52", spelling="bob=Bobb", url=URL, title="A title", style="", punch="", caption="", no_send=True)
    with tempfile.TemporaryDirectory() as d, swapped(
            (m, "ROOT", Path(d)), (m, "OUT", Path(d)), (m, "WORK", Path(d)), (transcribe, "words", heard), (render, "render", rendered),
            (m.source, "info", lambda url: {"id": "111", "title": "A stream", "uploader": "Clix", "duration": 9000}),
            (hls, "supported", lambda url: True), (hls, "piece", lambda url, a, b, out, height=1080: (Path(d) / "x.ts", a))):
        assert m.recut(a, {**m.CFG, **daily.CFG}) == 0
    assert asked == [("auto", False), (daily.CFG["final_model"], False), (daily.CFG["final_model"], True)], asked
    assert got["title"] == "A title" and "stop Bobb now" in got["words"] and "VOD" not in got["words"], got


V = {"id": "111", "user_id": "1", "login": "jynxzi", "name": "Jynxzi", "title": "FORTNITE", "language": "en",
     "created": 1_700_000_000, "duration": 9000, "stream_id": "9", "views": 1, "type": "archive"}
URL = "https://www.twitch.tv/videos/111"


def test_trouble():
    """A campaign, a clip and a Telegram message that fail don't cost the rest, and nothing good is lost."""
    from clipper.__main__ import CFG
    scene = lambda k: {"key": f"111_{k}", "vod": "111", "url": URL, "a": k, "b": k + 50, "hint": "", "told": [], "clock": 0, "at": k, "start": 5, "end": 25}
    def info(cid, vods=True):
        if cid == "a":
            raise RuntimeError("site down")
        return {"id": cid, "title": f"Campaign {cid}", "url": "https://x", "rules_text": ""}
    def picks_of(camp, *_):
        if camp["id"] == "b":
            raise ValueError("odd stream")
        yield [scene(100), scene(200)], [scene(100), scene(200), scene(300)], {"miss": "", "before_posting": "tag them"}
    def finish(p, *_):
        if p["key"] == "111_100":
            raise RuntimeError("download broke")
        return {"key": p["key"], "url": URL, "who": "Jynxzi", "title": "He did it", "about": "x", "start": 210.0, "end": 230.0,
                "score": 8, "review": 7, "rank": 9, "place": 1, "size_mb": 1, "layout": "split", "file": "x.mp4", "story": "", "because": "why"}
    sent, down = [], [True]
    def video(tok, chat, path, cap):
        if down[0]:
            raise daily.telegram.TelegramError("HTTP 502")
        sent.append(cap)
    with tempfile.TemporaryDirectory() as d, swapped(
            (pick, "available", lambda: True), (twitch, "configured", lambda: True), (campaigns, "info", info),
            (campaigns, "ranked", lambda cfg: [{"id": c, "title": c} for c in "abc"]),
            (campaigns, "streams", lambda camp: [{"url": URL, "v": V, "start": 0, "end": None}]),
            (daily, "picks_of", picks_of), (daily, "finish", finish), (daily, "CLIPPED", Path(d) / "clipped.json"),
            (daily, "OUT", Path(d) / "out"), (daily, "WORK", Path(d) / "work"), (daily, "ROOT", Path(d)),
            (daily, "load_env", lambda: {"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "c"}),
            (daily.telegram, "send_video", video), (daily.telegram, "send", lambda tok, chat, text: sent.append(text))):
        cfg = {**CFG, **daily.CFG}
        state = lambda: json.loads((Path(d) / "clipped.json").read_text(encoding="utf8"))[URL]
        assert daily.run(cfg, 3, True) == [] and "HTTP 502" in sent[0], sent
        assert state()["judged"] == [[300, 350]] and not state()["clips"], state()  # both good ones stay open
        down[0] = False
        sent.clear()
        assert len(daily.run(cfg, 3, True)) == 1 and "He did it" in sent[0] and "⚠️ tag them" in sent[0], sent
        assert len(state()["clips"]) == 1 and [200, 250] in state()["judged"] and [100, 150] not in state()["judged"], state()


def test_claude_limit():
    """The plan's limit is recognised from Claude Code's answer, and a run with nothing to send yet waits for it."""
    import os
    import subprocess
    said, seen = {}, []
    def claude(cmd, **k):
        seen.append(k)
        return subprocess.CompletedProcess(cmd, said["code"], said["out"], "")
    with swapped((pick.shutil, "which", lambda n: n), (pick, "available", lambda: True), (pick.subprocess, "run", claude)):
        said.update(code=0, out=json.dumps({"is_error": False, "result": "hello"}))
        assert pick._claude("x", "m") == "hello" and "CLAUDE_CODE_RETRY_WATCHDOG" not in seen[-1]["env"]
        for text, kind in (("You've hit your session limit · resets 3:45pm", pick.ClaudeLimit),
                           ("You've hit your Opus limit · resets 3:45pm", pick.ClaudeLimit), ("Not logged in", RuntimeError)):
            said.update(code=1, out=json.dumps({"is_error": True, "result": text}))
            try:
                pick._claude("x", "m")
                raise SystemExit("should have failed")
            except RuntimeError as e:
                assert type(e) is kind and text in str(e), (type(e), e)
        with swapped((pick, "wait_until", pick.time.time() + 3600)):
            said.update(code=0, out=json.dumps({"result": "later"}))
            assert pick._claude("x", "m") == "later" and seen[-1]["env"]["CLAUDE_CODE_RETRY_WATCHDOG"] == "1"
            assert 3590000 < int(seen[-1]["env"]["CLAUDE_CODE_RETRY_WATCHDOG_MAX_USAGE_LIMIT_WAIT_MS"]) <= 3600000
            assert seen[-1]["timeout"] > 5000 and "CLAUDE_CODE_RETRY_WATCHDOG" not in os.environ


def test_limit_in_the_middle():
    """Out of Claude after one clip: that clip is sent, the other good one waits for tomorrow, no next campaign."""
    from clipper.__main__ import CFG
    scene = lambda k: {"key": f"111_{k}", "vod": "111", "url": URL, "a": k, "b": k + 50, "hint": "", "told": [], "clock": 0, "at": k, "start": 5, "end": 25}
    asked, waits, sent = [], [], []
    limit = pick.ClaudeLimit("You've hit your session limit · resets 3:45pm")
    def picks_of(camp, *_):
        asked.append(camp["id"])
        if first[0]:
            raise limit
        yield [scene(100), scene(200)], [scene(100), scene(200), scene(300)], {"miss": "", "before_posting": ""}
    def finish(p, *_):
        waits.append(pick.wait_until > 0)
        if p["key"] == "111_200":
            raise limit
        return {"key": p["key"], "url": URL, "who": "Jynxzi", "title": "He did it", "about": "x", "start": 110.0, "end": 130.0,
                "score": 8, "review": 7, "rank": 9, "place": 1, "size_mb": 1, "layout": "split", "file": "x.mp4", "story": "", "because": "why"}
    first = [True]
    with tempfile.TemporaryDirectory() as d, swapped(
            (pick, "available", lambda: True), (pick, "wait_until", 0.0), (twitch, "configured", lambda: True),
            (campaigns, "info", lambda cid, vods=True: {"id": cid, "title": cid, "url": "https://x", "rules_text": ""}),
            (campaigns, "ranked", lambda cfg: [{"id": c, "title": c} for c in "abc"]),
            (campaigns, "streams", lambda camp: [{"url": URL, "v": V, "start": 0, "end": None}]),
            (daily, "picks_of", picks_of), (daily, "finish", finish), (daily, "CLIPPED", Path(d) / "clipped.json"),
            (daily, "OUT", Path(d) / "out"), (daily, "WORK", Path(d) / "work"), (daily, "ROOT", Path(d)),
            (daily, "load_env", lambda: {"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "c"}),
            (daily.telegram, "send_video", lambda tok, chat, path, cap: sent.append(cap)),
            (daily.telegram, "send", lambda tok, chat, text: sent.append(text))):
        cfg = {**CFG, **daily.CFG}
        assert daily.run(cfg, 3, True) == [] and asked == ["a"], asked
        assert "plan's limit is used up" in sent[0] and "3:45pm" in sent[0], sent
        first[0] = False
        sent.clear()
        assert len(daily.run(cfg, 3, True)) == 1 and asked == ["a", "a"] and len(sent) == 1 and "He did it" in sent[0], (asked, sent)
        assert waits == [True, False], waits  # waits for the reset only while there is nothing to send
        left = json.loads((Path(d) / "clipped.json").read_text(encoding="utf8"))[URL]
        assert len(left["clips"]) == 1 and [200, 250] not in left["judged"] and [300, 350] in left["judged"], left


def test_more_scenes():
    """The best campaign is looked at further when its first scenes give too few clips; nothing is told twice."""
    from clipper.__main__ import CFG
    panda = [{"points": 3, "story": story("panda skin", 27, 16, 3.2)}]
    scene = lambda k, told=(), clock=0: {"key": f"111_{k}", "vod": "111", "url": URL, "a": k, "b": k + 50, "hint": "", "told": list(told), "clock": clock,
                                         "at": k, "start": 5, "end": 25}
    rounds, asked = [], []
    def picks_of(camp, *_):
        for part in ([scene(100, panda), scene(200, panda), scene(300)], [scene(900, clock=-800), scene(400), scene(500)], [scene(600)]):
            rounds.append(camp["id"])
            yield part, part, {"miss": "", "before_posting": ""}
    def finish(p, *_):
        asked.append(p["key"])
        return None if p["key"] == "111_300" else {
            "key": p["key"], "url": URL, "who": "Jynxzi", "title": p["key"], "about": "x", "start": p["a"] + 5.0, "end": p["a"] + 25.0, "score": 8,
            "review": 7, "rank": 9, "place": 1, "size_mb": 1, "layout": "split", "file": "x.mp4", "story": daily._story(p), "because": "why"}
    worth = {"a": 6.0, "b": 1.0}
    with tempfile.TemporaryDirectory() as d, swapped(
            (pick, "available", lambda: True), (twitch, "configured", lambda: True),
            (campaigns, "info", lambda cid, vods=True: {"id": cid, "title": cid, "url": "https://x", "rules_text": "", "value": worth[cid]}),
            (campaigns, "ranked", lambda cfg: [{"id": c, "title": c} for c in "ab"]),
            (campaigns, "streams", lambda camp: [{"url": URL, "v": V, "start": 0, "end": None}]),
            (daily, "picks_of", picks_of), (daily, "finish", finish), (daily, "CLIPPED", Path(d) / "clipped.json"),
            (daily, "OUT", Path(d) / "out"), (daily, "WORK", Path(d) / "work"), (daily, "ROOT", Path(d)),
            (daily, "load_env", lambda: {"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "c"}),
            (daily.telegram, "send_video", lambda *a: None), (daily.telegram, "send", lambda *a: None)):
        got = daily.run({**CFG, **daily.CFG}, 3, True)
        left = json.loads((Path(d) / "clipped.json").read_text(encoding="utf8"))[URL]
    # 200 tells the story of 100, and 900 is the moment of 100 seen from another stream.
    assert asked == ["111_100", "111_300", "111_400", "111_500"] and rounds == ["a", "a"] and len(got) == 3, (asked, rounds)
    assert left["judged"] == [[100, 150], [300, 350], [400, 450], [500, 550]], left  # the others stay open


def test_better_view_in_the_run():
    """The better-looking stream's version is tried first. Made: the first choice is used up too. Failed: it gets its turn."""
    from clipper.__main__ import CFG
    other = "https://www.twitch.tv/videos/222"
    first = {"key": "111_100", "vod": "111", "url": URL, "a": 100, "b": 150, "hint": "", "told": [], "clock": 0, "at": 100, "start": 5, "end": 19}
    better = {**first, "key": "222_90", "vod": "222", "url": other, "a": 90, "b": 140, "at": 109, "instead_of": "111_100"}
    def go(works):
        asked = []
        def finish(p, *_):
            asked.append(p["key"])
            return p["key"] in works and {
                "key": p["key"], "url": p["url"], "who": "x", "title": p["key"], "about": "x", "start": p["at"] + 5.0, "end": p["at"] + 19.0, "score": 8,
                "review": 7, "rank": 9, "place": 1, "size_mb": 1, "layout": "split", "file": "x.mp4", "story": "", "because": "why"} or None
        with tempfile.TemporaryDirectory() as d, swapped(
                (pick, "available", lambda: True), (twitch, "configured", lambda: True),
                (campaigns, "info", lambda cid, vods=True: {"id": cid, "title": cid, "url": "https://x", "rules_text": "", "value": 1.0}),
                (campaigns, "ranked", lambda cfg: [{"id": "a", "title": "a"}]),
                (campaigns, "streams", lambda camp: [{"url": u, "v": V, "start": 0, "end": None} for u in (URL, other)]),
                (daily, "picks_of", lambda *a: iter([([better, first], [first], {"miss": "", "before_posting": ""})])), (daily, "finish", finish),
                (daily, "CLIPPED", Path(d) / "clipped.json"), (daily, "OUT", Path(d) / "out"), (daily, "WORK", Path(d) / "work"), (daily, "ROOT", Path(d)),
                (daily, "load_env", lambda: {"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "c"}),
                (daily.telegram, "send_video", lambda *a: None), (daily.telegram, "send", lambda *a: None)):
            daily.run({**CFG, **daily.CFG}, 3, True)
            return asked, json.loads((Path(d) / "clipped.json").read_text(encoding="utf8"))
    asked, state = go({"222_90", "111_100"})
    assert asked == ["222_90"] and state[other]["clips"][0]["start"] == 114 and state[URL]["judged"] == [[100, 150]], (asked, state)
    asked, state = go({"111_100"})
    assert asked == ["222_90", "111_100"] and state[URL]["clips"][0]["start"] == 105 and other not in state, (asked, state)


def test_long_message():
    """A long caption is never cut inside a link: Telegram would refuse the clip."""
    from finder import telegram
    posts = []
    class Ok:
        ok = True
        status_code = 200
        def json(self):
            return {"ok": True}
    with tempfile.TemporaryDirectory() as d, swapped(
            (telegram.requests, "post", lambda url, data=None, **k: posts.append(data["caption"]) or Ok()),
            (telegram.requests, "request", lambda m, url, json=None, **k: posts.append(json["text"]) or Ok()),
            (daily, "ROOT", Path(d))):
        (Path(d) / "x.mp4").write_bytes(b"x")
        rec = {"who": "Jynxzi", "yt_title": "T" * 100, "caption": "#ad " + "word " * 60 + "#fortnite", "before_posting": "tag them " * 40,
               "start": 1, "end": 30, "url": "https://www.twitch.tv/videos/1", "file": "x.mp4"}
        camp = {"id": "a", "title": "Campaign <& friends> " * 5, "url": "https://contentrewards.com/c/campaigns/" + "a" * 36}
        env = {"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "c"}
        daily.send_clip(rec, 1, 3, camp, env)
        assert len(posts) == 1 and posts[0].count("<a ") == posts[0].count("</a>") == 3 and len(posts[0]) > 1024, posts
        posts.clear()
        daily.send_clip({**rec, "caption": "word " * 250}, 1, 3, camp, env)  # too long: the rest is a second message
        assert len(posts) == 2 and posts[0].startswith("🎬") and "\n" not in posts[0] and "submit the link" in posts[1], posts
    assert tools.short("one two three", 9) == "one two…" and tools.short("  a  b ", 9) == "a b"


def test_camera_there():
    """A webcam that is only there for part of the clip isn't framed; one whose face is just turned away is."""
    import numpy as np
    rng = np.random.default_rng(1)
    def frame(camera):
        g = rng.integers(0, 255, (18, 32), dtype=np.uint8).repeat(30, 0).repeat(30, 1)  # a game: always changing
        if camera:
            g[40:220, 700:940] = 128 + rng.integers(-3, 4, (180, 240))
        return g
    box, seen = (700, 40, 940, 220), [i >= 8 for i in range(24)]
    assert render._camera_there(seen, [frame(i >= 8) for i in range(24)], box) == seen
    assert all(render._camera_there(seen, [frame(True) for _ in range(24)], box))
    assert render._camera_there(seen, [], None) == seen  # no box to look at: only the face counts
    # Somebody bends down for two seconds, and hair fills the webcam: it is still there. Gone with a cut, it isn't.
    def hair(g):
        g[44:216, 704:936] = rng.integers(0, 90, (43, 58), dtype=np.uint8).repeat(4, 0).repeat(4, 1)
        return g
    away = [not 10 <= i < 14 for i in range(24)]
    assert all(render._camera_there(away, [frame(True) if s else hair(frame(True)) for s in away], box))
    assert render._camera_there(away, [frame(s) for s in away], box) == away
    late = [i < 20 for i in range(24)]  # at the end of the clip nothing shows that it comes back
    assert render._camera_there(late, [frame(True) if s else hair(frame(True)) for s in late], box) == late


def test_own_camera():
    """Several webcams on screen: the streamer's own one goes on top, not the teammate who sits closest to the camera."""
    import numpy as np
    from clipper import cam
    rng = np.random.default_rng(2)
    def whose(*cams):
        """cams: (camera box or None, face) in 960x540 pixels, the same in all frames."""
        # A game: always changing, and moving, so it leaves no lasting lines.
        g = np.stack([np.roll(rng.integers(0, 255, (18, 32), dtype=np.uint8).repeat(30, 0).repeat(30, 1),
                              rng.integers(0, 30, 2), (0, 1)) for _ in range(24)])
        for box, _ in cams:
            if box:
                x0, y0, x1, y1 = box
                g[:, y0:y1, x0:x1] = 128 + rng.integers(-3, 4, (24, y1 - y0, x1 - x0))
        faces = sorted((tuple(2.0 * v for v in face) for _, face in cams), key=lambda f: -f[2] * f[3])
        got, spot, _ = render._own_camera([faces] * 24, cam.lines(g), 1920, 1080)
        return got, spot and [round(v / 2) for v in spot["face"][:2]]
    big, small, small_2 = (645, 5, 955, 175), (645, 185, 795, 275), (805, 185, 955, 275)
    far, near, near_2 = (790, 60, 36, 48), (700, 205, 42, 54), (860, 205, 40, 52)
    assert whose((big, far), (small, near), (small_2, near_2)) == ("own", [790, 60])  # far from a big camera
    assert whose((big, (780, 60, 50, 66)), (small, near)) == ("usual", None)            # biggest face and biggest camera
    assert whose((None, (60, 400, 70, 90)), (small, near), (small_2, near_2)) == ("usual", None)  # cut out over the game
    assert whose((None, (60, 400, 44, 56)), (small, near), (small_2, near_2)) == ("unclear", None)
    assert whose(((645, 5, 845, 130), (720, 40, 36, 48)), (small, near)) == ("unclear", None)  # not much bigger
    assert whose((small, near)) == ("usual", None)


def test_two_webcams():
    """Two webcams go side by side on top, each inside its own box; one that is gone for a while doesn't count as staying."""
    import numpy as np
    from clipper import cam
    boxes = [((0, 440, 418, 678), (150, 520, 50, 66)), ((46, 650, 471, 886), (230, 700, 80, 100))]
    lay = render._split(boxes, 1920, 1080, "x")
    for band, (box, face) in zip((lay["cam"], lay["cam2"]), boxes):
        w, h, x, y = band
        assert box[0] <= x and box[1] <= y and x + w <= box[2] and y + h <= box[3], (band, box)
        assert x <= face[0] and face[0] + face[2] <= x + w, (band, face)
    assert "hstack" in render._filter(lay)[0] and "cam2" not in render._split(boxes[:1], 1920, 1080, "x")
    rng = np.random.default_rng(3)
    room = rng.integers(0, 255, (12, 20), dtype=np.uint8).repeat(10, 0).repeat(10, 1)
    grays = np.stack([rng.integers(0, 255, (540, 960), dtype=np.uint8) for _ in range(6)])
    grays[:4, 100:220, 200:400] = room  # the camera is there in the first four frames only
    assert cam.same_room(grays, (200, 100, 400, 220), [True, True, True, False, False, False]) == [True] * 4 + [False] * 2


def test_moving_streamer():
    """Somebody who leans from one side of their webcam to the other is one person: one webcam, whole."""
    import numpy as np
    from clipper import cam
    rng = np.random.default_rng(8)
    n = 24
    g = np.stack([np.roll(rng.integers(0, 255, (18, 32), dtype=np.uint8).repeat(30, 0).repeat(30, 1), rng.integers(0, 30, 2), (0, 1))
                  for _ in range(n)])
    g[:, 200:340, 0:250] = 128       # the webcam, the same in every frame, on a game that keeps changing
    g[:, 200:340, 124:127] = 200     # the edge of a shelf in the room behind
    x = lambda k: 330 if k < 17 else 90  # sits on the right, then leans to the left
    every = [[(x(k) + k % 3, 480 + k % 2, 70, 90)] for k in range(n)]
    whose, own, cams = render._own_camera(every, cam.lines(g), 1920, 1080, g)
    webcams = render._webcams(cams, every, g, 1920, 1080)
    assert len(webcams) == 1 and webcams[0]["px"][0] < 60 and webcams[0]["px"][2] > 440, webcams
    lay, shown = render._whole(Path("x"), 0.0, 12.0, every, cam.lines(g), g, whose, own, cams, webcams, 1920, 1080)
    assert lay["kind"] == "split" and not lay.get("cam2") and len(shown) == 1, lay
    w, _, left, _ = lay["cam"]  # the crop of the webcam holds both places
    assert left <= 91 and 330 + 70 <= left + w, lay
    # Two boxes that never have a face at the same time are one webcam; two friends are there together.
    a, b = (0, 400, 250, 680), (250, 400, 500, 680)
    assert not render._at_once(a, b, every) and render._at_once(a, b, [[(330, 480, 70, 90), (90, 480, 70, 90)]] * 5)


def test_two_screens():
    """A broadcast shows two players' screens side by side: one above the other for a phone, only while they are there."""
    import cv2
    import numpy as np
    from clipper import cam
    from clipper.tools import ffmpeg, run
    rng = np.random.default_rng(3)
    game = lambda h, w: cv2.resize(rng.integers(0, 255, (7, 12), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    now = np.full((40, 540, 960), 100, np.uint8)
    for k in range(40):
        if k < 14:
            now[k] = game(540, 960)
        else:
            now[k, 141:402, 7:471], now[k, 141:402, 488:952] = game(261, 464), game(261, 464)
        now[k, 190:330, :240] = 40  # the webcam of a streamer who watches covers a part of the left one
    there, (left, right) = render._two_screens(now, 1920, 1080)
    assert there == [k >= 14 for k in range(40)], there
    assert all(abs(x - y) <= 6 for x, y in zip((*left, *right), (14, 282, 942, 804, 976, 282, 1904, 804))), (left, right)
    assert render._two_screens(now[:14], 1920, 1080) == ([False] * 14, [])
    # A room makes lines too (a door, a window, a shelf), but no strip with a picture on either side that fills its half.
    for left, right in (((6, 141, 478, 402), (482, 141, 954, 402)), ((85, 150, 472, 370), (488, 150, 875, 370))):
        room = np.full((540, 960), 100, np.uint8)
        for x0, y0, x1, y1 in (left, right):
            room[y0:y1, x0:x1] = game(y1 - y0, x1 - x0)
        assert cam.twins(np.stack([room] * 24)) is None, (left, right)
    # A player in the middle of one game: the strip between the two lines moves too. A menu with two columns: nothing does.
    player, menu = now[14:].copy(), np.stack([now[20]] * 26)
    tones = np.resize([10, 200, 40, 240], 26)[:, None, None]
    player[:, 141:402, 471:488] = tones
    for g in (player, menu):
        assert cam.twins(g) and render._two_screens(g, 1920, 1080) == ([False] * 26, [])
    # Such lines right after the two screens don't hide them, and neither do frames that come twice (as in short clips).
    player[:, :141], player[:, 402:] = tones, tones[::-1]
    assert render._two_screens(np.concatenate([now[14:22], player[:7]]), 1920, 1080)[0] == [True] * 8 + [False] * 7
    assert all(render._two_screens(now[14:26].repeat(2, 0), 1920, 1080)[0])
    # With the streamer's webcam on top, without a webcam, and in the words for the last check.
    face, box = (100, 420, 80, 100), (0, 380, 480, 660)
    top = {"px": box, "face": face, "there": [True] * 40, "area": 0.06}
    tiny = lambda *a: np.concatenate([np.full((210, 36, 64), 10), np.full((390, 36, 64), 200)]).astype(np.int16)
    with swapped((render, "_tiny", tiny)):
        cam_ = render._by_shot(Path("x"), 0.0, 20.0, render._split([(box, face)], 1920, 1080, "x"), [top], [], [[face]] * 40, now, 1920, 1080)
        none = render._by_shot(Path("x"), 0.0, 20.0, {"kind": "fill", "fw": 1920, "fh": 1080, "cx": 960}, [], [], [[]] * 40, now, 1920, 1080)
        all_ = render._by_shot(Path("x"), 0.0, 13.0, {"kind": "fill", "fw": 1920, "fh": 1080, "cx": 960}, [], [], [[]] * 26, now[14:], 1920, 1080)
    assert [(f, one["kind"], "screens" in one) for f, one in cam_["shots"]] == [(0, "split", False), (210, "split", True)], cam_
    assert [(f, one["kind"]) for f, one in none["shots"]] == [(0, "fill"), (210, "stack")] and all_["kind"] == "stack" and "shots" not in all_, (none, all_)
    assert "one above the other" in render.look(cam_) and "one above the other" in render.look(all_)
    with tempfile.TemporaryDirectory() as d:  # the filters run and every frame comes out once
        src = Path(d) / "a.mp4"
        run([ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=30:d=1", "-pix_fmt", "yuv420p", str(src)])
        shots = {**all_, "shots": [(0, cam_["shots"][1][1]), (12, all_)]}
        run([ffmpeg(), "-y", "-v", "error", "-i", str(src), "-filter_complex", render._filter(shots)[0] + ";[base]scale=54:96[o]", "-map", "[o]",
             "-f", "framemd5", str(Path(d) / "a.md5")])
        assert len([x for x in (Path(d) / "a.md5").read_text().splitlines() if x and not x.startswith("#")]) == 30


def test_shots():
    """A clip whose picture changes gets a framing for each part, switched exactly at the cut."""
    import numpy as np
    from clipper.tools import ffmpeg, run
    # What lasts too short goes to its longer neighbour.
    assert render._runs(list("aaaaabaaaa"), 3) == [["a", 0, 10]]
    assert render._runs(list("aaaaabbbbccddddd"), 3) == [["a", 0, 5], ["b", 5, 11], ["d", 11, 16]] or \
        render._runs(list("aaaaabbbbccddddd"), 3) == [["a", 0, 5], ["b", 5, 9], ["d", 9, 16]]
    # Two commentators far apart: one of them whole, not two halves; close together: both.
    left, right = (300, 300, 200, 260), (1400, 300, 210, 270)
    x = render._window([left, right], 1012, 1920)
    assert x <= 1400 - 20 and 1400 + 210 <= x + 1012 and not x <= 300, x
    x = render._window([left, (800, 300, 200, 260)], 1012, 1920)
    assert x <= 300 and 1000 <= x + 1012, x
    # A game with a webcam for 4 seconds, then a person in full screen: made of faces the detector is told about.
    rng = np.random.default_rng(5)
    n, webcam, person = 20, (60, 700, 80, 100), (850, 300, 260, 330)
    every = [[webcam] if k < 10 else [person] for k in range(n)]
    now = rng.integers(0, 255, (n, 540, 960), dtype=np.uint8)
    now[10:] = rng.integers(0, 255, (540, 960), dtype=np.uint8)  # the camera's picture stays the same
    cam_ = {"px": (0, 600, 400, 860), "face": webcam, "there": [k < 10 for k in range(n)], "area": 0.05}
    lay = render._split([(cam_["px"], webcam)], 1920, 1080, "x")
    with swapped((render, "_tiny", lambda *a: np.concatenate([np.full((140, 36, 64), 10), np.full((160, 36, 64), 200)]).astype(np.int16))):
        got = render._by_shot(Path("x"), 0.0, 10.0, lay, [cam_], [], every, now, 1920, 1080)
        assert [(f, one["kind"]) for f, one in got["shots"]] == [(0, "split"), (140, "crop")], got
        assert got["shots"][1][1]["crop"][2] <= 850 and got["kind"] == "split", got  # the title is on the game for 4.7 of its 7 s
        # The same picture all the time: nothing to switch.
        assert render._by_shot(Path("x"), 0.0, 10.0, lay, [{**cam_, "there": [True] * n}], [], [[webcam]] * n, now, 1920, 1080) is None
    # Fast gameplay jumps as much from frame to frame as a cut does: the change is still found to the frame.
    game, desk = rng.normal(100, 30, (36, 64)), rng.normal(100, 30, (36, 64))
    tiny = np.stack([(game if k < 163 else desk) + rng.normal(0, 40, (36, 64)) + rng.normal(0, 25) for k in range(300)]).astype(np.int16)
    assert render._change(tiny, 0, 170, 300) == 163, render._change(tiny, 0, 170, 300)
    corner = np.stack([game + rng.normal(0, 40, (36, 64)) for _ in range(300)])
    corner[:158, 26:, :14] = 240  # only a webcam in the corner goes away
    assert render._change(corner.astype(np.int16), 0, 170, 300, (0.0, 26 / 64, 14 / 64, 36 / 64)) == 158
    # The filter for it runs and gives every frame once, in one size.
    with tempfile.TemporaryDirectory() as d:
        src = Path(d) / "a.mp4"
        run([ffmpeg(), "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc2=s=1920x1080:r=30:d=2", "-pix_fmt", "yuv420p", str(src)])
        fill = {"kind": "fill", "fw": 1920, "fh": 1080, "cx": 960}
        shots = {**lay, "shots": [(0, lay), (17, got["shots"][1][1]), (40, fill), (50, render._plain(lay))]}
        run([ffmpeg(), "-y", "-v", "error", "-i", str(src), "-filter_complex", render._filter(shots)[0] + ";[base]scale=54:96[o]", "-map", "[o]",
             "-f", "framemd5", str(Path(d) / "a.md5")])
        out = (Path(d) / "a.md5").read_text().splitlines()
        assert len([l for l in out if l and not l.startswith("#")]) == 60, out[-3:]


def test_finish():
    """What happens with the last check's answers: another version, a small trim, a corrected title, or no clip."""
    from clipper.__main__ import CFG
    cfg = {**CFG, **daily.CFG}
    w = words(SAID)  # a word every 0.4 s
    p = {"at": 100.0, "start": 20.0, "end": 40.0, "limits": (0, 9000), "url": URL, "key": "111_100", "vod": "111", "title": "First title",
         "spelling": {}, "cut_silence": False, "who": "Jynxzi", "what": "", "about": "", "game": "", "score": 7, "title_2": "",
         "people": 5, "n": 6, "place": 1, "of": 9, "bonus": 2, "proven": [], "told": [], "emoji": ""}
    yes = {"ok": True, "score": 6, "publish": True, "gameplay": True, "safe": True, "picture_ok": True, "fix": {}}
    def go(*verdicts):
        left, made, go.plain = list(verdicts), [], []
        with tempfile.TemporaryDirectory() as d:
            def make(src, ws, s, e, title, out, cut_silence, plain, cfg):
                out.write_bytes(b"x")
                go.plain.append(plain)
                made.append((round(s, 2), round(e, 2), title))
                return {"kind": go.kind, "fw": 1920, "fh": 1080}, ws, 0.0
            def piece(url, a, b, out, height=1080):
                out.write_bytes(b"x")
                return out, a
            with swapped((daily.hls, "piece", piece), (daily.transcribe, "words", lambda *a, **k: w), (daily, "ROOT", Path(d)),
                         (daily, "_make", make), (judge, "review", lambda *a, **k: left.pop(0))):
                rec = daily.finish(p, Path(d), Path(d), cfg, "")
                files = list(Path(d).glob("*.mp4"))
        assert not left and len(files) == (1 if rec else 0), (left, files)
        return rec, made
    go.kind = "split"
    rec, made = go(yes)
    assert len(made) == 1 and rec["title"] == "First title" and rec["rank"] == 10.2, (rec, made)
    # A new title and a later start: another version, checked again; then only a small trim, not checked again.
    rec, made = go({**yes, "ok": False, "fix": {"start": 18.05, "title": "Second"}}, {**yes, "fix": {"end": 33.9}})
    assert [m[2] for m in made] == ["First title", "Second", "Second"] and made[2][1] < made[1][1] - 0.5, made
    # The second check only disputes the title and gives the true one: keep the clip with it.
    rec, made = go({**yes, "ok": False, "fix": {"title": "Second"}}, {**yes, "ok": False, "fix": {"title": "Third"}})
    assert rec["title"] == "Third" and len(made) == 3, made
    # The second check finds a long slow opening: cut it and look once more, then only a small trim.
    rec, made = go({**yes, "fix": {"start": 17.25}}, {**yes, "fix": {"start": 22.05, "title": "Second"}}, {**yes, "fix": {"end": 33.9}})
    assert [round(m[0]) for m in made] == [15, 17, 22, 22] and rec["title"] == "Second" and made[3][1] < made[2][1], made
    rec, made = go({**yes, "fix": {"start": 17.25}}, {**yes, "fix": {"start": 22.05}}, {**yes, "fix": {"start": 26.05}})
    assert len(made) == 3 and round(made[2][0]) == 22, made  # no endless cutting
    # What one check cut off, the next can't put back; it may move the other end.
    rec, made = go({**yes, "fix": {"end": 31.0}}, {**yes, "fix": {"end": 33.9}})
    assert [round(m[1]) for m in made] == [35, 31] and rec["end"] < 137, (made, rec["end"])
    rec, made = go({**yes, "fix": {"start": 18.05}}, {**yes, "fix": {"start": 16.05, "end": 33.9}})
    assert [round(m[0]) for m in made] == [15, 18, 18] and round(made[2][1]) == 34, made
    rec, made = go({**yes, "fix": {"end": 37.05}}, {**yes, "fix": {"end": 38.2}})  # but it may let the clip run on further
    assert [round(m[1]) for m in made] == [35, 37, 38], made
    # Both ends cut off would leave only 5 seconds: the new start is kept, the end stays.
    rec, made = go({**yes, "fix": {"start": 26.05, "end": 31.0}}, yes)
    assert len(made) == 2 and round(made[1][0]) == 26 and made[1][1] == made[0][1], made
    # A bad picture: when the cut changes too, first the new cut in the same framing, and the plain one only if that didn't help.
    bad = {**yes, "ok": False, "picture_ok": False}
    assert go({**bad, "fix": {"start": 17.25}}, yes)[0] and go.plain == [False, False], go.plain
    assert go({**bad, "fix": {"start": 17.25}}, bad, yes)[0] and go.plain == [False, False, True], go.plain
    assert go(bad, yes)[0] and go.plain == [False, True], go.plain
    # The small picture between blurred bars has to be better than the others: 5 points aren't enough for it.
    go.kind = "fit"
    assert go({**yes, "score": 5})[0] is None and go(yes)[0]
    go.kind = "split"
    # A misheard name is put right in the subtitles without another check.
    rec, made = go({**yes, "spelling": {"Nicholas": "Nick"}})
    assert len(made) == 2 and made[0] == made[1] and "Nick" in rec["said"] and "Nicholas" not in rec["said"], (made, rec)
    # The final speech model skipped a line that the first one heard: it is in the subtitles all the same.
    whole, at = go(yes)[0]["said"], 120 - daily.EDGE_A
    p["words"] = [{**x, "start": x["start"] + at - p["at"], "end": x["end"] + at - p["at"]} for x in w]
    w = w[:45] + w[55:]
    assert go(yes)[0]["said"] == whole != " ".join(x["word"] for x in w), whole
    p["words"] = []
    assert go(yes)[0]["said"] != whole
    w = words(SAID)
    # A real problem, or a clip nobody would watch: no clip.
    assert go({**yes, "ok": False, "publish": False})[0] is None
    assert go({**yes, "score": 3})[0] is None
    assert go({**yes, "score": 4})[0]  # viewers' favourite: one point less is enough
    p["bonus"] = 0
    assert go({**yes, "score": 4})[0] is None and go({**yes, "score": 5})[0]
    p["bonus"], p["proven"] = daily.PROVEN, [won(20, 40, 700_000)]  # strangers liked it before: their views count most
    assert go({**yes, "score": 2})[0] is None and go({**yes, "score": 3})[0]["won"] == [700_000]
    ugly = {**yes, "score": 3, "picture_ok": False}  # but not when the picture stays bad
    assert go(ugly, ugly)[0] is None


def test_run(footage: Path):
    """The whole run on one stream: two scenes, one good pick, a re-cut asked by the last check."""
    import shutil
    from clipper.__main__ import CFG
    verdict = {"happens": "x", "clear": True, "score": 6, "title_true": True, "picture_ok": True, "gameplay": True,
               "fix": {"start_word": 3, "end_word": 24, "title": "Teammate roasts Jynxzi's real name"}, "publish": True, "reason": "slow start"}
    answers = [{"moments": [{"start": "0:33:20", "end": "0:33:40", "what": "somebody shouts", "title": "x", "score": 90}]},
               {"clips": [{"scene": 1, "start_word": 1, "end_word": 26, "score": 8, "gameplay": True, "allowed": True,
                           "title": "Jynxzi gets roasted by his teammate", "what": "roast", "about": "A teammate roasts Jynxzi"}]},
               verdict, {**verdict, "score": 8, "fix": {}}]
    sent = []
    def piece(url, start, end, out, height=1080):
        out = out.with_suffix(".mp4")
        shutil.copy(footage, out)
        return out, max(start - 2.5, 0)
    viewer = [clip(1010, 1020, 5, "a"), clip(1012, 1022, 9, "b"), clip(4000, 4010, 1, "c")]
    with tempfile.TemporaryDirectory() as d, swapped(
            (pick, "_claude", fake_claude(answers)), (pick, "available", lambda: True),
            (twitch, "configured", lambda: True), (twitch, "video", lambda vid: V), (twitch, "viewer_clips", lambda v: viewer),
            (daily.source, "info", lambda u: {"chapters": [{"start": 3900, "end": 4200, "title": "Just Chatting"}]}),
            (daily.hls, "piece", piece), (daily.transcribe, "words", lambda *a, **k: words(SAID, 0.5, 0.35)),
            (daily.transcribe, "said", lambda f, at: [{"start": 2000.0, "end": 2020.0, "text": "what was that"}]), (stories, "READ", Path(d) / "read"),
            (daily, "CLIPPED", Path(d) / "clipped.json"), (daily, "OUT", Path(d) / "out"), (daily, "ROOT", Path(d)),
            (daily, "WORK", Path(d) / "work"), (daily, "load_env", lambda: {"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "c"}),
            (daily.telegram, "send_video", lambda tok, chat, path, cap: sent.append((Path(path).exists(), cap))),
            (daily.telegram, "send", lambda tok, chat, text: sent.append(("text", text)))):
        cfg = {**CFG, **daily.CFG}
        got = daily.run(cfg, 3, True, vod={"url": URL, "start": 0, "end": 8000})
        assert len(got) == 1 and got[0]["title"] == "Teammate roasts Jynxzi's real name", got
        assert sent and sent[0][0] is True and len(re.sub("<[^>]+>", "", sent[0][1])) < 1024, sent
        state = json.loads((Path(d) / "clipped.json").read_text(encoding="utf8"))[URL]
        assert len(state["clips"]) == 1 and state["judged"] == [[1010, 1022], [2000, 2020]], state  # clipped, and found by reading
        print(re.sub("<[^>]+>", "", sent[0][1]))
        if os.environ.get("KEEP_CLIP"):
            shutil.copy(Path(d) / got[0]["file"], os.environ["KEEP_CLIP"])
        # Next day: that moment is used and the other scene isn't gaming, so there is nothing left.
        sent.clear()
        assert daily.run(cfg, 3, True, vod={"url": URL, "start": 0, "end": 8000}) == []
        assert sent[0][0] == "text" and "No clips today" in sent[0][1], sent


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for name, fn in list(globals().items()):
        if name.startswith("test_") and name != "test_run":
            fn()
            print("ok  ", name)
    if len(sys.argv) > 1:
        test_run(Path(sys.argv[1]))
        print("ok   test_run")
