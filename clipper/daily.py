"""Finished clips from a campaign's Twitch streams, ready to post.

    campaign -> its streams -> the scenes viewers clipped most (crowd)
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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from finder import telegram
from finder.__main__ import load_env, load_json, save_json

from . import campaigns, chatrec, crowd, hls, judge, pick, render, source, transcribe, twitch
from .campaigns import CLIPPED, ROOT
from .tools import hms, log, short

WORK = ROOT / "work"
OUT = ROOT / "out"
# Settings of this path; a "clipper" section in config.json overrides them.
CFG = {"campaigns_per_run": 3, "clips_per_campaign": 2, "picks_per_campaign": 4,
       "scenes_per_round": 9, "scene_rounds": 2,      # scenes shown to Claude at once; more when the first had nothing
       "min_score": 7, "min_review": 5,               # out of 10: editor's score + CROWD, the last check's score (1 less with CROWD)
       "min_len": 7, "max_len": 65,                   # seconds; most winning clips run 10-35
       "scene_model": "auto", "final_model": "large-v3-turbo",  # Whisper: judging scenes, final subtitles
       "limit_wait_hours": 4,                         # Claude plan used up: how long a run may wait for its reset
       "ad_label": "#ad",                             # paid posts must say so (US rules and the campaigns')
       "clip_campaigns_that_ban_ai_edits": False}
BEFORE, AFTER = 15, 8     # footage around a scene: the set-up is often just before the first viewer's clip
EDGE_A, EDGE_B = 15, 14   # footage around a finished clip: room for the reviewer's better cut
SCENE_HEIGHT = 480        # quality the scenes are judged in
CROWD = {1: 2, 2: 1, 3: 1, 4: 1}  # points for being the most clipped scene of a stream, or 2nd to 4th (see crowd.py)
STAR = 3                  # viewers who must have clipped a scene before their vote counts

# Twitch categories that aren't a game being played.
NON_GAMES = {"just chatting", "irl", "talk shows & podcasts", "music", "art", "asmr", "pools, hot tubs, and beaches",
             "special events", "travel & outdoors", "food & drink", "sports", "makers & crafting",
             "science & technology", "software and game development", "fitness & health", "politics",
             "watch party", "chess", "slots", "virtual casino", "co-working & studying", "animals, aquariums, and zoos"}


def vocab_hint(vod: dict, camp: dict | None, clips: list[dict]) -> str:
    """Names Whisper should expect (stream title, campaign, viewer clip titles): it spells game items,
    characters and people better when it has seen them written."""
    parts = [vod.get("title") or "", vod.get("uploader") or "", (camp or {}).get("title") or ""]
    parts += [c["title"] for c in clips[:30] if c.get("title")]
    words, seen = [], set()
    for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}", " ".join(parts)):
        if w.lower() not in seen:
            seen.add(w.lower())
            words.append(w)
    return " ".join(words)[:600]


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


def scenes_of(streams: list[dict], state: dict) -> list[dict]:
    """Scenes viewers clipped in these streams: every stream's most clipped one ("star") first, then the
    second ones and so on, without those used or turned down before (from any player's side)."""
    found, used = [], []
    for s in streams:
        v = s["v"]
        used += [(v["created"] + a, v["created"] + b) for a, b in _done(state, s["url"])]
        clips = twitch.viewer_clips(v)
        chatting = _not_a_game(s["url"])
        got = crowd.scenes(clips, s["start"], s["end"])
        keep = [g for g in got if not any(a <= sum(g["core"]) / 2 < b for a, b in chatting)]
        for k, g in enumerate(keep, 1):
            counts = g["people"] >= STAR
            g.update(place=k, of=len(keep), star=k == 1 and counts, bonus=CROWD.get(k, 0) if counts else 0)
        log(f"  {v['name']}: {len(clips)} viewer clips, {len(got)} scenes in {hms(s['start'])}-"
            f"{hms(s['end'] or v['duration'])}" + (f", {len(got) - len(keep)} not while gaming" if len(got) > len(keep) else ""))
        found += [{**g, "key": f"{v['id']}_{int(g['a'])}", "vod": v["id"], "url": s["url"], "who": v["name"],
                   "clock": v["created"], "limits": (s["start"], s["end"] or v["duration"]), "v": v} for g in keep]
    crowd.link_views(found)
    fresh = []
    for g in found:
        mid = g["clock"] + sum(g["core"]) / 2
        if not any(a <= mid <= b for a, b in used):
            fresh.append(g)
    return sorted(fresh, key=lambda g: (g["people"] < STAR, g["place"], -crowd.rank(g)))


def prepare(scenes: list[dict], work: Path, cfg: dict, hint: str) -> list[dict]:
    """Small footage, words and a contact sheet for each scene; its times become seconds in that footage."""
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
            sheet = judge.sheet(video, judge.scene_times(length, core), work / f"scene_{sid}.jpg")
        except Exception as e:  # one odd scene must not cost the day's clips
            log(f"  scene {s['key']} skipped: {_line(e)}")
            continue
        finally:
            video.unlink(missing_ok=True)
        if sheet:
            out.append({**s, "id": sid, "at": at, "length": length, "core": core, "words": words, "sheet": sheet,
                        "clips": [{**c, "t": max(c["t"] - at, 0), "end": c["end"] - at}
                                  for c in sorted(s["clips"], key=lambda c: -c["views"])]})
    ids = {s["key"]: s["id"] for s in out}
    for s in out:
        s["same"] = [ids[k] for k in s["same_as"] if k in ids]
    log(f"  {len(out)} scenes ready ({sum(s['length'] for s in out) / 60:.0f} min of footage, read in {time.time() - t0:.0f} s)")
    return out


# ---------- finishing a clip ----------

def settle(words: list[dict], s: float, e: float) -> tuple[float, float]:
    """Fit a cut to the (better) final words: a word the cut runs through is kept whole when most of it
    is inside, else left out whole. A little air around the words, but nothing of the ones before and after."""
    mids = [(w["start"] + w["end"]) / 2 for w in words]
    i = next((k for k, m in enumerate(mids) if m >= s), len(words))  # the first word in the clip
    j = next((k for k in range(len(words) - 1, -1, -1) if mids[k] <= e), -1)  # and the last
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
    inside = [{**w, "start": max(w["start"] - s, 0), "end": w["end"] - s} for w in words
              if s <= (w["start"] + w["end"]) / 2 <= e]
    lay = render.layout(src, s, e)  # on the original footage: there is more of it to find the camera in
    used, ss, to, cut = src, s, e, 0.0
    if silence and not lay.get("track"):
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


def finish(p: dict, work: Path, day: Path, cfg: dict, hint: str) -> dict | None:
    """The pick in full quality with title and subtitles, once the last check passes it. The check may ask
    for a better cut or title. None when something is wrong with it."""
    a, b = p["at"] + p["start"], p["at"] + p["end"]
    src, at = hls.piece(p["url"], max(a - EDGE_A, p["limits"][0]), min(b + EDGE_B, p["limits"][1]),
                        work / f"final_{p['key']}_{int(a)}", height=1080)
    words = pick.fix_spelling(transcribe.words(src, cfg["final_model"], hint=hint), p["spelling"])
    s, e = settle(words, max(a - at, 0), b - at)
    title, plain, ok, done, out = p["title"], False, False, False, None
    # Where many viewers clipped the same moment, their vote counts more than the last check's taste.
    floor = cfg["min_review"] - bool(p["bonus"])
    background = (f"{p['people']} viewers clipped this moment themselves (number {p['place']} of the stream). {p['what']} "
                  f"What proves the title: {p.get('proof') or 'not said'}")
    try:
        for attempt in (1, 2, 3, 4):
            if out:
                out.unlink(missing_ok=True)
            out = day / f"{p['vod']}_{int(at + s)}.mp4"
            lay, inside, cut = _make(src, words, s, e, title, out, p["cut_silence"], plain, cfg)
            if done:
                break
            r = judge.review(out, title, e - s - cut, words, s, e, work, cfg["refine_model"],
                             tag=f"check_{p['key']}_{attempt}", cut=cut, who=p["who"], background=background)
            fix, ok = r["fix"], r["ok"] and r["score"] >= floor
            log(f"  check {attempt}: {title!r} {hms(at + s)}-{hms(at + e)} ({e - s - cut:.0f} s, {lay['kind']}"
                f"{f', {cut:g} s of silence cut' if cut else ''}): {r['score']:g}/10 {'PASS' if ok else 'no'}; "
                f"{str(r.get('reason') or '')[:220]}" + (f"; wants {fix}" if fix else ""))
            s2, e2 = settle(words, fix.get("start", s), fix.get("end", e))
            if not cfg["min_len"] <= e2 - s2 <= cfg["max_len"]:
                s2, e2 = s, e
            moved = max(abs(s2 - s), abs(e2 - e))
            bad_picture = r.get("picture_ok") is False and not plain
            # Another version, checked again. The second time only for a big change, like a long slow opening.
            if (attempt == 1 and ("title" in fix or moved > 0.7 or bad_picture)) or (attempt == 2 and moved > 3):
                s, e, title, plain = s2, e2, fix.get("title", title), plain or bad_picture
                continue
            # From here on nothing is looked at again: only small trims, and a title the check itself corrected.
            if not ok and "title" in fix and r["score"] >= floor and r.get("publish") is True \
                    and all(r.get(k) is not False for k in ("gameplay", "safe")):
                title, ok, done = fix["title"], True, True
            if ok and 0.2 < moved <= 3:
                s, e, done = s2, e2, True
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
    return {**{k: p[k] for k in ("vod", "url", "who", "what", "about", "game", "score", "title_2", "people")},
            "title": title, "review": r["score"], "start": round(at + s, 1), "end": round(at + e, 1),
            "length": round(e - s - cut, 1), "said": " ".join(w["word"] for w in inside),
            "layout": lay["kind"], "layout_note": lay.get("why"), "file": str(out.relative_to(ROOT)),
            "size_mb": round(out.stat().st_size / 2**20, 1), "key": p["key"],
            "place": p["place"], "rank": round(p["score"] + p["bonus"] + 0.2 * r["score"], 2)}  # the check breaks ties


# ---------- one campaign ----------

def picks_of(camp: dict, streams: list[dict], state: dict, work: Path, cfg: dict) -> tuple[list[dict], list[dict], dict]:
    """Moments worth finishing: (picks best first, the scenes that were judged, the editor's notes)."""
    everything = scenes_of(streams, state)
    log(f"  {len(everything)} new scenes")
    judged, notes, talk = [], {}, 0
    for k in range(cfg["scene_rounds"]):
        part = everything[k * cfg["scenes_per_round"]:(k + 1) * cfg["scenes_per_round"]]
        if not part:
            break
        hint = vocab_hint({"title": " ".join(s["v"]["title"] for s in streams[:4]),
                           "uploader": " ".join(s["v"]["name"] for s in streams)}, camp,
                          [c for s in part for c in s["clips"]])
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
        judged += ready
        if good:
            return _one_view(good), judged, notes
    if talk >= 3 and camp["id"]:  # what's worth clipping there isn't gaming: leave it for two weeks
        campaigns.mark_non_gaming(camp["id"], camp["title"], "its best scenes aren't gameplay")
    return [], judged, notes


def _one_view(picks: list[dict]) -> list[dict]:
    """The same moment from two players' streams counts once: the better-scored one stays."""
    out: list[dict] = []
    for p in picks:
        a, b = p["clock"] + p["at"] + p["start"], p["clock"] + p["at"] + p["end"]
        if not any(min(b, d) - max(a, c) > 0.4 * min(b - a, d - c) for c, d in (o["_abs"] for o in out)):
            out.append({**p, "_abs": (a, b)})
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
    tags = " ".join(dict.fromkeys((camp or {}).get("hashtags") or cfg["default_hashtags"]))
    return m(rec["title"])[:100], " ".join(x for x in (cfg["ad_label"], about, tags) if x)


def send_clip(rec: dict, i: int, n: int, camp: dict | None, env: dict) -> None:
    """One message per clip: the video with everything to paste under it."""
    esc = telegram.esc
    url = (camp or {}).get("url")
    lines = [f"🎬 <b>Clip {i} of {n}</b>" + (" (strongest first)" if i == 1 and n > 1 else "")
             + f" · {esc(rec['who'])} · {rec.get('length') or rec['end'] - rec['start']:.0f} s"]
    if url:
        lines.append(f"Campaign: <a href=\"{url}\">{esc(camp['title'][:70])}</a>")
    lines += ["", "<b>Title</b>", f"<code>{esc(rec['yt_title'])}</code>", "",
              "<b>Description / caption</b>", f"<code>{esc(rec['caption'])}</code>", ""]
    if rec.get("before_posting"):
        lines.append(f"⚠️ {esc(short(rec['before_posting'], 160))}")
    if url:
        lines.append(f"✅ Post with “paid promotion” ticked, then <a href=\"{url}\">submit the link</a> within "
                     f"{esc((camp or {}).get('submit_within') or '30 minutes')}.")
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
                                          "campaign": cid, "title": r["title"]})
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
    for camp, found in jobs:
        if tried >= cfg["campaigns_per_run"]:
            break
        log(f"campaign: {camp['title'][:70] or 'none'} ({len(found)} stream(s))")
        work = WORK / "daily"
        work.mkdir(parents=True, exist_ok=True)
        try:
            picks, judged, notes = picks_of(camp, found, state, work, cfg)
            looked += len(judged)
            tried += bool(judged)
            made: list[dict] = []
            later = {p["key"] for p in picks}  # good picks we don't get to today stay open for tomorrow
            limit = None
            for p in picks:
                if len(made) >= min(cfg["clips_per_campaign"], n):
                    break
                later.discard(p["key"])
                try:
                    rec = finish(p, work, day, cfg, p["hint"])
                except pick.NoClaude as e:
                    limit = e
                    later.add(p["key"])
                    break
                except Exception as e:
                    log(f"  clip failed: {str(e)[:300]}")
                    trouble = f"A clip couldn't be made: {_line(e)}"
                    later.add(p["key"])
                    continue
                if rec:
                    rec["yt_title"], rec["caption"] = post_text(rec, camp, cfg)
                    rec["before_posting"] = notes.get("before_posting")
                    made.append(rec)
                    pick.wait_until = 0.0  # a finished clip doesn't wait for hours: out of Claude now = send what's there
            results.append({"camp": camp, "streams": found, "judged": judged, "made": made, "later": later})
            if limit:
                raise limit
            if notes.get("miss") and not made:
                misses.append(notes["miss"])
        except pick.NoClaude as e:
            trouble = f"Your Claude plan's limit is used up ({e})." if isinstance(e, pick.ClaudeLimit) else str(e)
            log(trouble)
            break
        except Exception as e:  # the next campaign may still work
            trouble = f"{camp['title'][:50]}: {_line(e)}"
            log(traceback.format_exc())
        finally:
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
            f"editor {r['score']:g}, viewers' number {r['place']}, check {r['review']:g}, {r['size_mb']} MB, {r['layout']}: {r['file']}")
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
        if connected and not sent:
            why = trouble or (f"I looked at the {looked} most-clipped scenes of {tried} campaign(s) and none was good enough to post."
                              if looked else "No open campaign has new Twitch footage.")
            telegram.send(env["TELEGRAM_BOT_TOKEN"], env["TELEGRAM_CHAT_ID"], f"🤷 No clips today. {telegram.esc(why)}"
                          + (f"\n<i>Closest: {telegram.esc(misses[0])}</i>" if misses and not trouble else ""))
    save_json(day / "clips.json", [r for r, _ in ranking])
    log(f"done in {(time.time() - t0) / 60:.0f} min: {len(sent)} clip(s) from {looked} scenes in {tried} campaign(s)"
        + (f"; {trouble}" if trouble else ""))
    return sent
