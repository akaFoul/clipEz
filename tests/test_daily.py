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
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clipper import campaigns, crowd, daily, judge, pick, render, tools, transcribe, twitch  # noqa: E402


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


def test_same_moment_from_two_players():
    a = {**crowd.scenes([clip(100, 130, 5, "a")])[0], "clock": 1000, "vod": "1", "key": "1_100"}
    b = {**crowd.scenes([clip(50, 85, 5, "b"), clip(52, 84, 5, "c")])[0], "clock": 1048, "vod": "2", "key": "2_50"}
    far = {**crowd.scenes([clip(900, 930, 5, "b")])[0], "clock": 1048, "vod": "2", "key": "2_900"}
    found = [a, b, far]
    crowd.link_views(found)
    assert a["same_as"] == ["2_50"] and a["elsewhere"] == 2 and b["same_as"] == ["1_100"] and not far["same_as"]
    p = [{"clock": g["clock"], "at": 0, "start": g["a"], "end": g["b"], "n": k} for k, g in enumerate(found)]
    assert [x["n"] for x in daily._one_view(p)] == [0, 2]


def test_settle():
    w = [{"start": 1.0, "end": 1.4, "word": "a"}, {"start": 2.0, "end": 3.0, "word": "b"}, {"start": 5.0, "end": 6.0, "word": "c"}]
    assert daily.settle(w, 2.2, 5.8) == (1.9, 6.25)   # mostly inside: both words kept whole
    assert daily.settle(w, 2.8, 5.2) == (3.02, 4.97)  # mostly outside: both left out
    assert daily.settle(w, 1.6, 4.0) == (1.6, 4.0)    # already between words
    # Talk without a pause: a clip that starts on "oh" has nothing of "where this" in it, also when the times overlap.
    for this_end in (1.9, 1.95):
        w = [{"start": 1.0, "end": 1.4, "word": "where"}, {"start": 1.4, "end": this_end, "word": "this"},
             {"start": 1.92, "end": 2.2, "word": "oh"}, {"start": 2.2, "end": 2.6, "word": "my"}, {"start": 2.6, "end": 3.0, "word": "egg"}]
        s, e = daily.settle(w, judge._start_on(w, 2, 0.15), judge._end_on(w, 3, 0.5))
        assert 1.9 < s <= 1.92 and 2.6 <= e <= 2.62, (s, e)
        assert [x["word"] for x in w if s <= (x["start"] + x["end"]) / 2 <= e] == ["oh", "my"]
    assert judge._start_on(w, 0, 0.15) == 0.85  # a pause before it: a little air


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
    assert abs(good[0]["start"] - (5 * 0.4 - 1.15)) < 1e-6 and abs(good[0]["end"] - (40 * 0.4 + 0.3 + 0.12)) < 1e-6
    gap = words("a b c") + words("d", 9.0)
    assert judge._end_on(gap, 2, 2) == gap[2]["end"] + 2 and judge._end_on(gap, 3, 0.5) == gap[3]["end"] + 0.5
    assert good[1]["title"] == "“dude who even are you”"
    assert (good[2]["start"], good[2]["end"]) == (10, 30)
    assert {b["problem"] for b in bad} == {"not gameplay", "no usable start or end"}


def test_post_text():
    camp = {"hashtags": ["#fortnitecreative", "#uefn"], "must_name": ["Sydeon", "Masayoshi"]}
    cfg = {"ad_label": "#ad", "default_hashtags": ["#gaming"]}
    t, d = daily.post_text({"title": "Sydeon loses it", "about": "The fucking worst round ever", "who": "Sydeon"}, camp, cfg)
    assert t == "Sydeon loses it" and d == "#ad The f****** worst round ever #fortnitecreative #uefn"
    t, d = daily.post_text({"title": "“no way”", "about": "Worst round", "who": "Sydeon"}, None, cfg)
    assert d == "#ad Sydeon: Worst round #gaming"


def test_words_retry():
    """faster-whisper fails on some clips with hardly any speech: other settings are tried."""
    seen = []
    def flaky(media, model, hint="", **settings):
        seen.append(settings)
        if len(seen) < 3:
            raise IndexError("boolean index did not match")
        return ["ok"]
    with swapped((transcribe, "_word_list", flaky)):
        assert transcribe.words(Path("x")) == ["ok"] and seen[0] == {} and len(seen) == 3


V = {"id": "111", "user_id": "1", "login": "jynxzi", "name": "Jynxzi", "title": "FORTNITE", "language": "en",
     "created": 1_700_000_000, "duration": 9000, "stream_id": "9", "views": 1, "type": "archive"}
URL = "https://www.twitch.tv/videos/111"


def test_trouble():
    """A campaign, a clip and a Telegram message that fail don't cost the rest, and nothing good is lost."""
    from clipper.__main__ import CFG
    scene = lambda k: {"key": f"111_{k}", "url": URL, "a": k, "b": k + 50, "hint": ""}
    def info(cid, vods=True):
        if cid == "a":
            raise RuntimeError("site down")
        return {"id": cid, "title": f"Campaign {cid}", "url": "https://x", "rules_text": ""}
    def picks_of(camp, *_):
        if camp["id"] == "b":
            raise ValueError("odd stream")
        return [scene(100), scene(200)], [scene(100), scene(200), scene(300)], {"miss": "", "before_posting": "tag them"}
    def finish(p, *_):
        if p["key"] == "111_100":
            raise RuntimeError("download broke")
        return {"key": p["key"], "url": URL, "who": "Jynxzi", "title": "He did it", "about": "x", "start": 210.0, "end": 230.0,
                "score": 8, "review": 7, "rank": 9, "place": 1, "size_mb": 1, "layout": "split", "file": "x.mp4"}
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
    scene = lambda k: {"key": f"111_{k}", "url": URL, "a": k, "b": k + 50, "hint": ""}
    asked, waits, sent = [], [], []
    limit = pick.ClaudeLimit("You've hit your session limit · resets 3:45pm")
    def picks_of(camp, *_):
        asked.append(camp["id"])
        if first[0]:
            raise limit
        return [scene(100), scene(200)], [scene(100), scene(200), scene(300)], {"miss": "", "before_posting": ""}
    def finish(p, *_):
        waits.append(pick.wait_until > 0)
        if p["key"] == "111_200":
            raise limit
        return {"key": p["key"], "url": URL, "who": "Jynxzi", "title": "He did it", "about": "x", "start": 110.0, "end": 130.0,
                "score": 8, "review": 7, "rank": 9, "place": 1, "size_mb": 1, "layout": "split", "file": "x.mp4"}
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
        got, spot = render._own_camera([faces] * 24, cam.lines(g), 1920, 1080)
        return got, spot and [round(v / 2) for v in spot["face"][:2]]
    big, small, small_2 = (645, 5, 955, 175), (645, 185, 795, 275), (805, 185, 955, 275)
    far, near, near_2 = (790, 60, 36, 48), (700, 205, 42, 54), (860, 205, 40, 52)
    assert whose((big, far), (small, near), (small_2, near_2)) == ("own", [790, 60])  # far from a big camera
    assert whose((big, (780, 60, 50, 66)), (small, near)) == ("usual", None)            # biggest face and biggest camera
    assert whose((None, (60, 400, 70, 90)), (small, near), (small_2, near_2)) == ("usual", None)  # cut out over the game
    assert whose((None, (60, 400, 44, 56)), (small, near), (small_2, near_2)) == ("unclear", None)
    assert whose(((645, 5, 845, 130), (720, 40, 36, 48)), (small, near)) == ("unclear", None)  # not much bigger
    assert whose((small, near)) == ("usual", None)


def test_finish():
    """What happens with the last check's answers: another version, a small trim, a corrected title, or no clip."""
    from clipper.__main__ import CFG
    cfg = {**CFG, **daily.CFG}
    w = words(SAID)  # a word every 0.4 s
    p = {"at": 100.0, "start": 20.0, "end": 40.0, "limits": (0, 9000), "url": URL, "key": "111_100", "vod": "111", "title": "First title",
         "spelling": {}, "cut_silence": False, "who": "Jynxzi", "what": "", "about": "", "game": "", "score": 7, "title_2": "",
         "people": 5, "place": 1, "bonus": 2}
    yes = {"ok": True, "score": 6, "publish": True, "gameplay": True, "safe": True, "picture_ok": True, "fix": {}}
    def go(*verdicts):
        left, made = list(verdicts), []
        with tempfile.TemporaryDirectory() as d:
            def make(src, ws, s, e, title, out, *_):
                out.write_bytes(b"x")
                made.append((round(s, 2), round(e, 2), title))
                return {"kind": "split"}, ws, 0.0
            def piece(url, a, b, out, height=1080):
                out.write_bytes(b"x")
                return out, a
            with swapped((daily.hls, "piece", piece), (daily.transcribe, "words", lambda *a, **k: w), (daily, "ROOT", Path(d)),
                         (daily, "_make", make), (judge, "review", lambda *a, **k: left.pop(0))):
                rec = daily.finish(p, Path(d), Path(d), cfg, "")
                files = list(Path(d).glob("*.mp4"))
        assert not left and len(files) == (1 if rec else 0), (left, files)
        return rec, made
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
    # A real problem, or a clip nobody would watch: no clip.
    assert go({**yes, "ok": False, "publish": False})[0] is None
    assert go({**yes, "score": 3})[0] is None
    assert go({**yes, "score": 4})[0]  # viewers' favourite: one point less is enough
    p["bonus"] = 0
    assert go({**yes, "score": 4})[0] is None and go({**yes, "score": 5})[0]


def test_run(footage: Path):
    """The whole run on one stream: two scenes, one good pick, a re-cut asked by the last check."""
    import shutil
    from clipper.__main__ import CFG
    verdict = {"happens": "x", "clear": True, "score": 6, "title_true": True, "picture_ok": True, "gameplay": True,
               "fix": {"start_word": 3, "end_word": 24, "title": "Teammate roasts Jynxzi's real name"}, "publish": True, "reason": "slow start"}
    answers = [{"clips": [{"scene": 1, "start_word": 1, "end_word": 26, "score": 8, "gameplay": True, "allowed": True,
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
            (daily, "CLIPPED", Path(d) / "clipped.json"), (daily, "OUT", Path(d) / "out"), (daily, "ROOT", Path(d)),
            (daily, "WORK", Path(d) / "work"), (daily, "load_env", lambda: {"TELEGRAM_BOT_TOKEN": "t", "TELEGRAM_CHAT_ID": "c"}),
            (daily.telegram, "send_video", lambda tok, chat, path, cap: sent.append((Path(path).exists(), cap))),
            (daily.telegram, "send", lambda tok, chat, text: sent.append(("text", text)))):
        cfg = {**CFG, **daily.CFG}
        got = daily.run(cfg, 3, True, vod={"url": URL, "start": 0, "end": 8000})
        assert len(got) == 1 and got[0]["title"] == "Teammate roasts Jynxzi's real name", got
        assert sent and sent[0][0] is True and len(re.sub("<[^>]+>", "", sent[0][1])) < 1024, sent
        state = json.loads((Path(d) / "clipped.json").read_text(encoding="utf8"))[URL]
        assert len(state["clips"]) == 1 and state["judged"] == [[1010, 1022]], state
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
