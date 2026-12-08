"""Clipper: VOD -> best moments -> ready-to-post 9:16 clips on Telegram.

    python -m clipper run --campaign <content-rewards-id>   clip a campaign's VODs
    python -m clipper run --auto                            best campaign from today's finder report
    python -m clipper run --url <vod-url> --creator "Name"  any VOD you have permission to clip

Options: --clips 3  --no-send  --max-minutes 30 (only the first N minutes, for testing)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from finder import rules as rules_mod
from finder import telegram
from finder.__main__ import gaming_related, load_env, load_json, save_json

from . import chart, chatrec, pick, render, signals, source, transcribe, twitch, visual
from .tools import ffmpeg, hms, run

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
WORK = ROOT / "work"
OUT = ROOT / "out"
CLIPPED = DATA / "clipped.json"
# Per campaign: found to have no gameplay (skipped for NON_GAMING_DAYS), checklist already sent.
CAMP_STATE = DATA / "campaign_state.json"
NON_GAMING_DAYS = 14
# Errors that mean the clipper itself is broken (code bug, wrong library version, missing module),
# so a VOD that hits one must not be marked used up.
BROKEN_SETUP = (TypeError, AttributeError, NameError, ImportError, MemoryError)


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---------- campaign / VOD selection ----------

MAX_CLIPS_PER_VOD = 6
_CHANNEL_RE = re.compile(r"https?://(?:www\.)?(?:twitch\.tv/[\w-]+|kick\.com/[\w-]+|"
                         r"youtube\.com/(?:@[\w.-]+|channel/[\w-]+|c/[\w-]+))/?$", re.I)


def _rules_cache(c: dict) -> dict:
    cache = load_json(DATA / "rules" / f"{c['id']}.json", {})
    if "drive_links" not in cache:  # cached before VOD/Drive links were collected
        cache.update(rules_mod.fetch_rules(c.get("description", "")))
    return cache


def campaign_vods(cache: dict) -> tuple[list[str], str]:
    """Footage to clip for a campaign: the VODs and Google Drive videos it lists, else the latest
    streams of the channels it links (campaigns that say "clip content from <creator>'s channels")."""
    drive: list[str] = []
    for d in (cache.get("drive_links") or [])[:3]:
        drive += source.drive_videos(d)
    if cache.get("video_links") or drive:
        how = " + ".join(x for x, ok in (("listed VODs", cache.get("video_links")), ("Drive files", drive)) if ok)
        return (cache.get("video_links") or []) + drive, how
    channels = [u.rstrip(".,") for u in cache.get("source_links") or [] if _CHANNEL_RE.match(u.rstrip(".,"))]
    vods: list[str] = []
    for ch in channels[:3]:
        vods += source.recent_vods(ch, 3)
    return vods, f"latest streams of {', '.join(channels[:3])}" if channels else "none"


_RANGE = re.compile(r"(\d{1,2}:\d{2}:\d{2}|\d{1,3}:\d{2})\s*[-–—]+\s*(\d{1,2}:\d{2}:\d{2}|\d{1,3}:\d{2})")


def _link_time(url: str) -> float | None:
    """The ?t= start of a VOD link ("5h34m2s", "20042", "1:02:03") in seconds."""
    m = re.search(r"[?&]t=([^&#]+)", url)
    if not m:
        return None
    v = m.group(1)
    if re.fullmatch(r"[\dhms]+", v) and re.search(r"[hms]", v):
        return sum(int(n) * {"h": 3600, "m": 60, "s": 1}[u] for n, u in re.findall(r"(\d+)([hms])", v))
    try:
        return parse_time(v)
    except ValueError:
        return None


def resource_ranges(text: str, links: list[str]) -> dict[str, tuple[float, float | None]]:
    """The part of each listed VOD the campaign points at: {clean url: (start, end or None)}.
    Campaign pages often list footage as "Emiru (5:34:02 - 7:39:02)" next to a link that starts at
    ?t=5h34m2s; only that part should be clipped. Ranges are matched to links by start time (within
    3 min), else by order. A link with only ?t= gives a start and no end."""
    ranges = [(parse_time(a), parse_time(b)) for a, b in _RANGE.findall(text or "")]
    ranges = [(a, b) for a, b in ranges if b - a >= 60]
    out: dict[str, tuple[float, float | None]] = {}
    unused = list(ranges)
    for k, u in enumerate(links):
        t = _link_time(u)
        match = next((r for r in unused if t is not None and abs(r[0] - t) <= 180), None)
        if match is None and len(ranges) == len(links) and k < len(ranges) and ranges[k] in unused:
            match = ranges[k]
        if match:
            unused.remove(match)
            out[source.clean_url(u)] = match
        elif t:
            out[source.clean_url(u)] = (t, None)
    return out


def campaign_info(cid: str) -> dict:
    latest = load_json(DATA / "latest.json", {})
    camp = next((c for c in latest.get("us", []) if c["id"] == cid), None)
    if not camp and not (DATA / "rules" / f"{cid}.json").exists():
        raise SystemExit(f"Campaign {cid} not found in data/latest.json; run the finder first.")
    camp = camp or {"id": cid, "title": cid, "url": f"https://contentrewards.com/c/campaigns/{cid}"}
    cache = _rules_cache(camp)
    vods, how = campaign_vods(cache)
    return {"id": cid, "title": camp.get("title", cid), "url": camp.get("url"),
            "rules_text": cache.get("text", ""), "hashtags": cache.get("hashtags", []),
            "submit_within": cache.get("submit_within"), "video_links": vods, "vod_source": how,
            "ranges": resource_ranges(cache.get("text", ""), cache.get("video_links") or [])}


def usable(url: str, done: dict) -> bool:
    e = done.get(source.clean_url(url))
    return not e or (not e.get("exhausted") and len(e.get("clips", [])) < MAX_CLIPS_PER_VOD)


def mark_used_up(url: str, reason: str) -> None:
    state = load_json(CLIPPED, {})
    e = state.setdefault(source.clean_url(url), {"title": "", "clips": []})
    e["exhausted"], e["note"] = True, reason[:200]
    save_json(CLIPPED, state)


def auto_campaign(skip: set[str] | None = None) -> str:
    """Highest-ranked campaign in today's report that still has a VOD worth clipping."""
    latest = load_json(DATA / "latest.json", {})
    done = load_json(CLIPPED, {})
    us_cfg = load_json(ROOT / "config.json", {})["tracks"]["us"]
    non_gaming = load_json(CAMP_STATE, {}).get("non_gaming", {})
    for c in latest.get("us", []):
        if skip and c["id"] in skip:
            continue
        if not gaming_related(c, us_cfg):  # e.g. podcasts: they'd hurt the gaming channel
            continue
        seen = non_gaming.get(c["id"])
        if seen and time.time() - seen.get("at", 0) < NON_GAMING_DAYS * 86400:
            continue  # its footage had no gameplay recently (e.g. a "Streamer" who never games)
        vods, how = campaign_vods(_rules_cache(c))
        if any(usable(u, done) for u in vods):
            log(f"auto: {c['title'][:60]} ({how})")
            return c["id"]
    raise SystemExit("No campaign in today's report has a VOD or channel left to clip.")


def newest_first(links: list[str], probe: int = 10) -> list[str]:
    """Sort VODs newest first by their upload date (the first `probe` links are looked up).
    Links without a date (Drive files, blocked lookups) keep their order, after the dated ones."""
    dated = [(source.published(u) if k < probe else None, k, u) for k, u in enumerate(links)]
    return [u for t, k, u in sorted(dated, key=lambda x: (x[0] is None, -(x[0] or 0), x[1]))]


def next_vod(links: list[str]) -> str | None:
    """The newest never-clipped VOD first, then the one with the fewest clips that isn't used up."""
    done = load_json(CLIPPED, {})
    fresh = [u for u in links if source.clean_url(u) not in done]
    if fresh:
        return newest_first(fresh)[0]
    left = [u for u in links if usable(u, done)]
    return min(left, key=lambda u: len(done[source.clean_url(u)].get("clips", []))) if left else None


# ---------- pipeline ----------

def process(vod_url: str, camp: dict | None, creator: str, n: int, max_minutes: int | None,
            send: bool, cfg: dict) -> tuple[list[dict], str]:
    t0 = time.time()
    vod = source.info(vod_url)
    log(f"VOD: {vod['title']!r} by {vod['uploader']} ({hms(vod['duration'])})")
    work = WORK / (vod["id"] or "vod")
    work.mkdir(parents=True, exist_ok=True)

    audio = next(work.glob("audio.*"), None) or source.audio(vod_url, work)
    log(f"audio ready: {audio.name} ({audio.stat().st_size // 2**20} MB)")
    if max_minutes:
        cut = work / f"audio_{max_minutes}m.m4a"
        if not cut.exists():
            run([ffmpeg(), "-y", "-v", "error", "-i", str(audio), "-t", str(max_minutes * 60), "-vn",
                 "-c:a", "aac", "-b:a", "96k", str(cut)])
        audio = cut
        vod["duration"] = min(vod["duration"] or 10**9, max_minutes * 60)

    loud = signals.loudness(audio)
    msgs = source.chat_times(vod_url, work, duration=vod["duration"] or len(loud))
    chat = signals.chat_rate(msgs, len(loud)) if msgs else None
    replay = signals.replay_curve(vod.get("heatmap"), len(loud))
    aud = twitch_audience(vod_url, len(loud))
    if chat is None and aud.get("chat") is not None:
        chat = aud["chat"]  # recorded live by the chat recorder
    clip_curve = twitch.clip_curve(aud["clips"], len(loud)) if len(aud.get("clips") or []) >= 3 else None
    weight = {"big": 0.5, "mid": 0.4, "small": 0.25}.get((aud.get("streamer") or {}).get("tier"), 0.4)
    motion = None
    if cfg["visual_scan"]:
        t1 = time.time()
        motion = visual.motion(vod_url, work, len(loud), log=log, partial=bool(max_minutes))
        if motion is not None:
            log(f"motion scan: {len(motion)} s in {int(time.time() - t1)} s")
    # Which seconds may be clipped: the campaign's part of the VOD, and (gaming_only) only gameplay.
    # Done before transcribing, so a non-gaming VOD costs almost nothing and only that part is read.
    try:
        allowed, gate = allowed_seconds(vod, vod_url, camp, work, len(loud), cfg)
    finally:
        visual.cleanup(vod_url, work)
    log("clipping: " + ("; ".join(gate) or "whole VOD"))
    span = np.flatnonzero(allowed)
    begin, end_s = float(span[0]), float(span[-1] + 1)

    segs_file = work / f"segments_{audio.stem}_{int(begin)}_{int(end_s)}.json"
    segs = load_json(segs_file, None)
    if segs is None:
        log(f"transcribing {hms(begin)}-{hms(end_s)} with {transcribe.describe(cfg['scan_model'], 'scan')}...")
        segs = transcribe.segments(audio, cfg["scan_model"], duration=end_s - begin, log=log, begin=begin)
        save_json(segs_file, segs)
    segs = [s for s in segs if allowed[min(int(s["start"]), len(allowed) - 1)]]
    log(f"transcript: {len(segs)} segments")

    # Peaks over the whole VOD, then only those in the allowed seconds (best 25 of them).
    peaks = signals.peaks(loud, chat, replay=replay, clips=clip_curve, audience_weight=weight, motion=motion, top=400)
    peaks = sorted([p for p in peaks if allowed[p["t"]]], key=lambda p: -p["score"])[:max(25, cfg.get("moments") or 0)]
    peaks.sort(key=lambda p: p["t"])
    st = aud.get("streamer")
    log(f"signals: {len(loud)} s audio, chat: {'live recording' if aud.get('chat') is not None and chat is aud.get('chat') else len(msgs)}, "
        f"most-replayed graph: {'yes' if replay is not None else 'no'}, viewer clips: {len(aud.get('clips') or [])}, "
        f"motion: {'yes' if motion is not None else 'no'}, {len(peaks)} peaks, "
        f"{sum(1 for p in peaks if p['agree'] >= 2)} with 2+ signals agreeing"
        + (f"; streamer {st['login']} {st['tier']} ({st['followers']:,} followers)" if st else ""))

    if cfg.get("moments"):  # review mode: the list of moments, no picking or clips
        return send_moments(vod, vod_url, camp, peaks, segs, cfg, send,
                            signals.curves(loud, chat, replay, clip_curve, motion)), "moments list"

    age_h = (time.time() - vod["timestamp"]) / 3600 if vod.get("timestamp") else None
    listed = bool(camp) and any(x in (camp.get("vod_source") or "") for x in ("listed VODs", "Drive files"))
    strat, strat_label = pick.strategy(age_h, cfg["fresh_hours"], listed=listed)
    log(f"strategy: {strat_label}")

    done = load_json(CLIPPED, {}).get(source.clean_url(vod_url), {}).get("clips", [])
    use_refine = pick.available() and cfg["refine"]
    pool = cfg["candidate_pool"] if use_refine else n
    clips, how = pick.choose(segs=segs, peaks=[p for p in peaks if not any(d["start"] <= p["t"] <= d["end"] for d in done)],
                             vod=vod, campaign=(camp or {}).get("title"), rules_text=(camp or {}).get("rules_text"),
                             creators=creator, n=pool, min_len=cfg["min_len"], max_len=cfg["max_len"],
                             model=cfg["claude_model"], loud_z=signals._z(loud, 3),
                             min_score=(cfg["maybe_score"] - 1) if use_refine else cfg["min_score"],
                             strategy_text=strat, audience=aud, direction=cfg["direction"],
                             gaming_only=cfg["gaming_only"])
    how = f"{strat_label}; {how}"
    clips = [c for c in clips if not any(c["start"] < d["end"] and c["end"] > d["start"] for d in done)]
    # Claude's times are read from the transcript lines; drop any that land outside the allowed part.
    clips = [c for c in clips if allowed[min(int((c["start"] + c["end"]) / 2), len(allowed) - 1)]]
    log(f"first pass: {len(clips)} candidates ({how})")

    # Download each candidate with some padding so the second pass can trim in either direction.
    # The footage runs 20 s past the first-pass end so the second pass can let a moment finish (or
    # see that the last line opens a new point it would have to pay off).
    pad_a, pad_b = 4.0, 20.0
    hint = vocab_hint(vod, camp, aud.get("clips") or [])
    cands = []
    for i, c in enumerate(clips, 1):
        a = max(0.0, c["start"] - pad_a)
        b = min(vod["duration"] or c["end"] + pad_b, c["end"] + pad_b)
        sec = source.section(vod_url, a, b, work / f"sec_{vod['id']}_{int(a)}")
        words = transcribe.words(sec, cfg["subtitle_model"], hint=hint)
        length = b - a
        reacts = []
        if cfg["face_reactions"]:
            try:
                reacts = visual.reactions(sec)
            except Exception as e:  # a hint only: never lose the candidate over it
                log(f"  face reactions skipped: {str(e)[:120]}")
        fr_dir = work / f"frames_{i}"
        times = frame_times(length, loud[int(a):int(b) + 1], cfg["frames_per_candidate"],
                            extra=[r["t"] for r in reacts[:1]]) if use_refine else []
        fr = render.frames(sec, times, fr_dir) if times else []
        near = [(round(v["t"] - a, 1), v["title"][:80]) for v in sorted(aud.get("clips") or [], key=lambda v: v["t"])
                if a - 20 <= v["t"] <= b and v.get("title")][:8]
        cands.append({**c, "id": i, "sec": sec, "abs_start": a, "length": length, "words": words,
                      "viewer_titles": near, "reactions": reacts,
                      "frames": list(zip(fr, times)), "rel_start": c["start"] - a, "rel_end": c["end"] - a})
        log(f"candidate {i}: {hms(c['start'])}-{hms(c['end'])} score {c.get('score')} {c['hook']!r}"
            + (f"; face: {', '.join(r['label'] + ' @' + str(r['t']) + 's' for r in reacts)}" if reacts else ""))

    if use_refine and cands:
        try:
            final_clips, how2 = pick.refine(cands, work, creator or vod["uploader"], (camp or {}).get("rules_text", ""),
                                            cfg["refine_model"], cfg["min_score"], n,
                                            maybe_score=cfg["maybe_score"], max_maybe=cfg["max_maybe"],
                                            max_len=cfg["max_len"], stream=f"\"{vod['title']}\" by {vod['uploader']}",
                                            rerank_model=cfg["refine_model"] if cfg["rerank"] else "",
                                            direction=cfg["direction"], gaming_only=cfg["gaming_only"])
            how = f"{how}; {how2}"
        except Exception as e:  # keep the first-pass picks if the second pass fails
            log(f"second pass failed: {e}")
            final_clips = sorted(cands, key=lambda c: float(c.get("score") or 0), reverse=True)[:n]
            how = f"{how}; second pass failed"
    else:
        final_clips = cands[:n]
    log(f"final: {len(final_clips)} clips ({how})")

    day = OUT / dt.date.today().isoformat()
    day.mkdir(parents=True, exist_ok=True)
    env = load_env()
    results = []
    for i, c in enumerate(final_clips, 1):
        if c.get("spelling"):
            c["words"] = pick.fix_spelling(c["words"], c["spelling"])
            log(f"  spelling fixed: {c['spelling']}")
        s = snap_start(c["words"], c["rel_start"])
        e = snap_end(c["words"], c["rel_end"], c["length"])
        start_abs, end_abs = c["abs_start"] + s, c["abs_start"] + e
        tag = f"{vod['id']}_{int(start_abs)}"
        log(f"clip {i}/{len(final_clips)}: {hms(start_abs)}-{hms(end_abs)} ({e - s:.0f} s) score {c.get('score')} "
            f"{c['hook']!r} [speaker: {c.get('speaker') or '?'}]")
        if c.get("hook_evidence"):
            log(f"  title proof: {c['hook_evidence'][:300]}")
        if c.get("punch"):
            log(f"  punch words: {c['punch']}")
        if c.get("h2h"):
            log(f"  head-to-head places: {c['h2h']}")
        words = [{**w, "start": w["start"] - s, "end": w["end"] - s} for w in c["words"]
                 if w["end"] > s and w["start"] < e]
        final = day / f"{tag}.mp4"
        src, ss, to, cut = c["sec"], s, e, 0.0
        if c.get("type") in render.TALK_TYPES:  # talking clips: remove the pauses (jump cuts)
            try:
                src, words, cut = render.tighten(c["sec"], words, s, e, work / f"tight_{tag}.mp4")
                if cut:
                    ss, to = 0, None
                    log(f"  cut {cut} s of pauses")
            except Exception as ex:
                log(f"  pause cut failed, keeping the clip as is: {ex}")
                src, cut = c["sec"], 0.0
                words = [{**w, "start": w["start"] - s, "end": w["end"] - s} for w in c["words"]
                         if w["end"] > s and w["start"] < e]
        clip_len = (e - s) - cut
        at = cover_time(c, s, e, loud) if cfg["cover"] else None
        lay = render.render(src, words, c["hook"], final, ss=ss, to=to, pop=cfg["sub_pop"],
                            style=cfg["sub_style"], punch=c.get("punch") or [], mask=cfg["mask_swears"],
                            cover_at=min(at, max(clip_len - 0.5, 0)) if at is not None else None)
        if lay.get("cover_error"):
            log(f"  cover failed: {lay['cover_error']}")
        if src != c["sec"]:
            src.unlink(missing_ok=True)
        m = render.mask_swears if cfg["mask_swears"] else (lambda t: t)
        hashtags = " ".join((camp or {}).get("hashtags", []) or cfg["default_hashtags"])
        caption = f"{m(c['caption'])}\n\n{hashtags}".strip()
        rec = {k: v for k, v in c.items() if k in ("score", "hook", "hook_evidence", "caption", "why", "type",
                                                   "speaker", "maybe")}
        rec.update({"start": round(start_abs, 1), "end": round(end_abs, 1), "file": str(final.relative_to(ROOT)),
                    "layout": lay["kind"], "layout_note": lay.get("why"), "pauses_cut_s": cut, "caption_full": caption,
                    "hook": m(c["hook"]), "alt_hooks": [m(h) for h in c.get("alt_hooks") or []],
                    "yt_title": m(c.get("yt_title") or ""), "x_text": m(c.get("x_text") or ""),
                    "hashtags": hashtags, "reactions": c.get("reactions") or [],
                    "cover": str(Path(lay["cover"]).relative_to(ROOT)) if lay.get("cover") else None,
                    "vod": source.clean_url(vod_url), "campaign": (camp or {}).get("id"), "how": how,
                    "size_mb": round(final.stat().st_size / 2**20, 1)})
        results.append(rec)
        if send:
            deliver(rec, i, len(final_clips), camp, env)
    for c in cands:
        c["sec"].unlink(missing_ok=True)
    if cfg["chart"] and results:
        try:
            png = chart.draw(signals.curves(loud, chat, replay, clip_curve, motion), results,
                             f"{vod['title']} ({vod['uploader']}): why these clips", day / f"{vod['id']}_signals.png")
            if png and send and env.get("TELEGRAM_BOT_TOKEN") and env.get("TELEGRAM_CHAT_ID"):
                telegram.send_photo(env["TELEGRAM_BOT_TOKEN"], env["TELEGRAM_CHAT_ID"], png,
                                    "📈 Signals over the whole stream; shaded #N = clip N above. "
                                    "Grey loudness, blue chat, orange viewer clips, "
                                    "purple most-replayed, green on-screen motion.")
        except Exception as e:  # the chart is a bonus
            log(f"chart failed: {e}")

    state = load_json(CLIPPED, {})
    entry = state.setdefault(source.clean_url(vod_url), {"title": vod["title"], "clips": []})
    entry["clips"] += [{"start": r["start"], "end": r["end"], "date": dt.date.today().isoformat(),
                        "campaign": r["campaign"]} for r in results]
    if not results:  # nothing worth posting in this VOD: don't spend another run on it
        entry["exhausted"] = True
    save_json(CLIPPED, state)
    save_json(day / f"{vod['id']}.json", results)
    log(f"done in {int(time.time() - t0)} s")
    return results, how


MOMENT_BEFORE, MOMENT_AFTER = 25, 10  # what to watch around a peak: build-up before, reaction after
SIGNAL_NAMES = (("loud_z", "loud"), ("chat_z", "chat"), ("clips_z", "viewer clips"),
                ("replay_z", "rewatched"), ("motion_z", "motion"))


def at_time(url: str, t: float) -> str:
    """The VOD link opening at second t (Twitch ?t=1h2m3s, YouTube t=123); the plain link elsewhere."""
    u, t = source.clean_url(url), max(int(t), 0)
    if "twitch.tv" in u:
        return f"{u}{'&' if '?' in u else '?'}t={t // 3600}h{t % 3600 // 60}m{t % 60}s"
    if "youtube.com" in u or "youtu.be" in u:
        return f"{u}{'&' if '?' in u else '?'}t={t}"
    return u


def send_moments(vod: dict, vod_url: str, camp: dict | None, peaks: list[dict], segs: list[dict],
                 cfg: dict, send: bool, curves: dict) -> list[dict]:
    """Review mode: the stream's strongest moments as timestamps with what was said, for you to watch
    and clip yourself with Recut. Nothing is rendered or marked as clipped."""
    top = sorted(peaks, key=lambda p: -p["score"])[:cfg["moments"]]
    best = {p["t"] for p in top[:5]}
    moments = []
    for p in sorted(top, key=lambda p: p["t"]):
        a, b = max(p["t"] - MOMENT_BEFORE, 0), p["t"] + MOMENT_AFTER
        said = " ".join(s["text"] for s in segs if s["end"] > a and s["start"] < b)
        fired = [name for key, name in SIGNAL_NAMES if (p.get(key) or 0) >= signals.AGREE_Z]
        moments.append({"start": float(a), "end": float(b), "peak": p["t"], "score": p["score"],
                        "signals": fired, "said": said, "link": at_time(vod_url, a), "best": p["t"] in best})
    day = OUT / dt.date.today().isoformat()
    day.mkdir(parents=True, exist_ok=True)
    save_json(day / f"{vod['id']}_moments.json", moments)
    for i, m in enumerate(moments, 1):
        log(f"moment {i}: {hms(m['start'])}-{hms(m['end'])} score {m['score']} [{', '.join(m['signals'])}] "
            f"{m['said'][:120]!r}")
    env = load_env()
    if not (send and env.get("TELEGRAM_BOT_TOKEN") and env.get("TELEGRAM_CHAT_ID")):
        return moments
    tok, chat_id = env["TELEGRAM_BOT_TOKEN"], env["TELEGRAM_CHAT_ID"]
    e = telegram.esc
    head = (f"🔎 <b>{len(moments)} moments to review</b>: {e(vod['title'])} ({e(vod['uploader'])})\n"
            + (f"Campaign: {e(camp['title'])}\n" if camp else "")
            + f"VOD: {e(source.clean_url(vod_url))}\n"
            "Each link opens ~25 s before the peak. ⭐ = 5 strongest. To clip one, run "
            "<b>Recut clip</b> with this VOD link, your start/end and a title.")
    lines = [head]
    for i, m in enumerate(moments, 1):
        said = m["said"][:220] + ("…" if len(m["said"]) > 220 else "")
        lines.append(f"\n{'⭐ ' if m['best'] else ''}<b>#{i}</b> <a href=\"{e(m['link'])}\">{hms(m['start'])}</a>"
                     f" (peak {hms(m['peak'])}) · score {m['score']}"
                     + (f" · {', '.join(m['signals'])}" if m["signals"] else "")
                     + (f"\n<i>“{e(said)}”</i>" if said else ""))
    telegram.send(tok, chat_id, "\n".join(lines))
    if cfg["chart"]:
        try:
            png = chart.draw(curves, moments, f"{vod['title']} ({vod['uploader']}): moments to review",
                             day / f"{vod['id']}_moments.png")
            if png:
                telegram.send_photo(tok, chat_id, png, "📈 Shaded #N = moment N in the list. Grey loudness, "
                                    "blue chat, orange viewer clips, purple most-replayed, green motion.")
        except Exception as ex:  # the chart is a bonus
            log(f"chart failed: {ex}")
    return moments


class NotGameplay(RuntimeError):
    """The footage (or the campaign's part of it) has no gameplay to clip."""


# Twitch categories that aren't a game being played.
NON_GAMES = {"just chatting", "irl", "talk shows & podcasts", "music", "art", "asmr", "pools, hot tubs, and beaches",
             "special events", "travel & outdoors", "food & drink", "sports", "makers & crafting",
             "science & technology", "software and game development", "fitness & health", "politics",
             "watch party", "chess", "slots", "virtual casino", "co-working & studying", "animals, aquariums, and zoos"}
PEEK_FRAMES = 16


def allowed_seconds(vod: dict, vod_url: str, camp: dict | None, work: Path, n: int,
                    cfg: dict) -> tuple[np.ndarray, list[str]]:
    """Per second of the VOD: may it be clipped? (mask, notes for the log).
    1. The campaign's own range when it lists one ("Emiru (5:34:02 - 7:39:02)").
    2. gaming_only: only gameplay. Twitch game chapters when the VOD has them, else Claude looks at
       frames sampled across the allowed part and says which show a game being played.
    Raises NotGameplay when less than 2 minutes are left."""
    ok = np.ones(n, dtype=bool)
    notes = []
    r = ((camp or {}).get("ranges") or {}).get(source.clean_url(vod_url))
    if r:
        a, b = int(r[0]), int(min(r[1] or n, n))
        ok[:] = False
        ok[a:b] = True
        notes.append(f"campaign's part {hms(a)}-{hms(r[1] or n)}")
        if b - a < 60:
            raise NotGameplay(f"the campaign's part ({hms(a)}-{hms(r[1] or n)}) is outside what was loaded")
    if not cfg["gaming_only"]:
        return ok, notes
    game = np.zeros(n, dtype=bool)
    chaps = [c for c in vod.get("chapters") or [] if c.get("title")]
    played = [c for c in chaps if c["title"].strip().lower() not in NON_GAMES]
    if played:
        for c in played:
            game[int(c["start"]):int(min(c["end"] or n, n))] = True
        how = f"gameplay from Twitch chapters ({', '.join(sorted({c['title'] for c in played}))[:120]})"
    else:
        idx = np.flatnonzero(ok)
        times = list(np.linspace(idx[0], idx[-1], PEEK_FRAMES + 2)[1:-1])
        frames = visual.peek(vod_url, work, times, work / "peek")
        rows = pick.gameplay_check(frames, work, cfg["claude_model"])
        if not rows:
            notes.append("gameplay not checked (no frames or no Claude); the picker is told gameplay only")
            return ok, notes
        step = (times[1] - times[0]) if len(times) > 1 else n
        for row in rows:
            if row["gameplay"]:
                game[max(int(row["t"] - step / 2), 0):int(row["t"] + step / 2) + 1] = True
        games = sorted({row["game"] for row in rows if row["gameplay"] and row["game"]})
        how = (f"gameplay in {sum(r['gameplay'] for r in rows)}/{len(rows)} sampled frames"
               + (f" ({', '.join(games)[:100]})" if games else ""))
        if chaps:
            how += f"; chapters: {', '.join(c['title'] for c in chaps)[:80]}"
    both = ok & game
    if both.sum() < 120:
        raise NotGameplay(f"no gameplay to clip: {how}")
    notes.append(f"{how}: {int(both.sum()) // 60} min left")
    return both, notes


def mark_non_gaming(cid: str, title: str, why: str) -> None:
    state = load_json(CAMP_STATE, {})
    state.setdefault("non_gaming", {})[cid] = {"title": title[:80], "at": time.time(),
                                               "date": dt.date.today().isoformat(), "why": why[:200]}
    save_json(CAMP_STATE, state)


def send_checklist(camp: dict, cfg: dict, env: dict) -> None:
    """Once per campaign (and again if its rules change): what the campaign demands of the clipper,
    read from its full rules by Claude, to Telegram. Account rules ("make a dedicated account if you
    have under 100 followers") are easy to miss and cost the payout."""
    import hashlib
    token, chat = env.get("TELEGRAM_BOT_TOKEN"), env.get("TELEGRAM_CHAT_ID")
    text = camp.get("rules_text") or ""
    if not (token and chat and text.strip()):
        return
    key = hashlib.sha1(text.encode("utf8")).hexdigest()[:12]
    state = load_json(CAMP_STATE, {})
    if state.get("checklist_sent", {}).get(camp["id"]) == key:
        return
    cl = pick.checklist(text, cfg["claude_model"], cfg["channel"])
    if not cl:
        return
    esc = telegram.esc
    lines = [f"📋 <b>Campaign rules checklist</b>: <a href=\"{camp['url']}\">{esc(camp['title'][:60])}</a>"]
    if cl.get("account_warning"):
        lines.append(f"⚠️ <b>{esc(cl['account_warning'])}</b>")
    lines += [f"• {esc(x)}" for x in cl["checklist"]]
    lines.append("<i>Read once before posting for this campaign; sent again only if its rules change.</i>")
    try:
        telegram.send(token, chat, "\n".join(lines))
    except telegram.TelegramError as e:
        log(f"checklist not sent: {e}")
        return
    state.setdefault("checklist_sent", {})[camp["id"]] = key
    save_json(CAMP_STATE, state)


def twitch_audience(vod_url: str, seconds: int) -> dict:
    """For a Twitch VOD: the streamer's size/age, viewers' own clips of it, and live chat recorded
    during the stream. Empty when it isn't a Twitch VOD or the Twitch app isn't set up."""
    vid = twitch.video_id(vod_url)
    if not vid or not twitch.configured():
        return {}
    try:
        v = twitch.video(vid)
        if not v:
            return {}
        out = {"streamer": twitch.streamer(v["user_id"]), "clips": twitch.viewer_clips(v)}
        out["chat"], out["chat_samples"] = chatrec.for_vod(v, seconds)
        return out
    except (twitch.TwitchError, OSError, ValueError) as e:  # never let this block clipping
        log(f"Twitch info unavailable: {e}")
        return {}


# A clip that stops on one of these sounds cut off ("...and", "so the"), even after a pause.
DANGLING = {"and", "but", "so", "or", "because", "cause", "cuz", "like", "then", "if", "when", "the", "a",
            "an", "to", "of", "with", "for", "is", "was", "that", "my", "your", "his", "her", "their",
            "i", "we", "you", "he", "she", "they", "it's", "i'm", "gonna", "about", "just", "um", "uh"}


def _bare(word: str) -> str:
    return re.sub(r"[^a-z']", "", word.lower())


def snap_end(words: list[dict], end: float, limit: float, max_extend: float = 2.0) -> float:
    """Don't stop mid-word or on a dangling word, and otherwise leave the planned end alone (it comes
    from Claude's last word; streamers rarely pause, so "extend while speech continues" made every clip
    run 4-5 s past its payoff). A word cut by the end is finished (up to max_extend s). If the clip
    would stop on a dangling word ("and", "so", "the"), it finishes that sentence (up to max_extend
    more) or cuts back to the last word that ends a sentence. Then a short tail."""
    stop = min(limit, end + max_extend)
    new_end = end
    for w in words:
        if w["start"] < new_end < w["end"] <= stop:
            new_end = w["end"]  # finish the word in progress
            break
    said = [w for w in words if w["end"] <= new_end + 0.05]
    if said and _bare(said[-1]["word"]) in DANGLING and not re.search(r"[.!?…]$", said[-1]["word"]):
        later = [w for w in words if new_end < w["end"] <= min(limit, new_end + max_extend)]
        done = next((w for w in later if re.search(r"[.!?…]$", w["word"])), None)
        if done:
            new_end = done["end"]
        else:
            back = next((w for w in reversed(said) if re.search(r"[.!?…]$", w["word"])
                         and w["end"] >= end - 8), None)
            if back:
                new_end = back["end"]
    return min(limit, new_end + 0.35)


def snap_start(words: list[dict], start: float, max_back: float = 3.0) -> float:
    """Don't open mid-sentence: if a word is cut by the start, or the words run straight into the
    start with no pause, move back to where that run of speech begins (at most max_back s), then
    0.2 s before the first word. If the run is longer than that, keep the planned start."""
    before = [w for w in words if w["start"] < start]
    if not before or start - before[-1]["end"] > 0.35 or re.search(r"[.!?…]$", before[-1]["word"]):
        return start  # already a natural pause or a sentence end before the start
    k = len(before) - 1
    while k > 0 and before[k]["start"] - before[k - 1]["end"] <= 0.35:
        k -= 1
        if re.search(r"[.!?…]$", before[k]["word"]):  # the previous sentence ended here
            k += 1
            break
    first = before[k]["start"]
    if start - first > max_back:
        return start
    return max(0.0, first - 0.2)


SPEAKERS = {"game": "the game (dialogue / character)", "chat": "chat / donation / superchat",
            "other": "someone else (guest, teammate)"}


def vocab_hint(vod: dict, camp: dict | None, clips: list[dict]) -> str:
    """Names Whisper should expect (stream title, campaign, viewer clip titles): it spells game items,
    characters and people better when it has seen them written."""
    parts = [vod.get("title") or "", vod.get("uploader") or "", (camp or {}).get("title") or ""]
    parts += [c["title"] for c in clips[:30] if c.get("title")]
    import re
    words, seen = [], set()
    for w in re.findall(r"[A-Za-z][A-Za-z0-9'-]{2,}", " ".join(parts)):
        if w.lower() not in seen:
            seen.add(w.lower())
            words.append(w)
    return " ".join(words)[:600]


def frame_times(length: float, loud, n: int, extra: list[float] = ()) -> list[float]:
    """Times (s into the candidate footage) of the frames Claude looks at: half spread evenly, half
    packed around the loudest second, where the moment most likely happens, plus `extra` times (the
    streamer's biggest facial reaction)."""
    import numpy as np
    lo, hi = 0.5, max(length - 0.5, 1.0)
    spread = [lo + (hi - lo) * (k + 0.5) / max(n - n // 2, 1) for k in range(n - n // 2)]
    loud = np.asarray(loud, dtype=float)
    key = float(np.argmax(loud)) if len(loud) else length / 2
    near = [key + d for d in (-3, -1, 1, 3, -5, 5)[:n // 2]]
    out = sorted({round(min(max(t, lo), hi), 1) for t in spread + near + list(extra)})
    return out


def cover_time(c: dict, s: float, e: float, loud) -> float:
    """When (s from the clip start) the cover frame is taken: the streamer's biggest facial reaction
    inside the clip, else its loudest second, else a third of the way in."""
    inside = [r for r in c.get("reactions") or [] if s + 1 <= r["t"] <= e - 1]
    if inside:
        return max(inside, key=lambda r: r["score"])["t"] - s
    a, b = int(c["abs_start"] + s), int(c["abs_start"] + e)
    seg = loud[a:b] if b > a else []
    if len(seg) > 2:
        import numpy as np
        return float(np.argmax(seg)) + 0.3
    return (e - s) / 3


def deliver(rec: dict, i: int, n: int, camp: dict | None, env: dict) -> None:
    token, chat = env.get("TELEGRAM_BOT_TOKEN"), env.get("TELEGRAM_CHAT_ID")
    if not (token and chat):
        log("Telegram not configured; clip saved locally only.")
        return
    esc = telegram.esc
    s = rec.get("score")
    if rec.get("recut"):
        score = " · ✂️ recut with your changes"
    elif s is None:
        score = " · picked by loudness only"
    elif rec.get("maybe"):
        score = f" · 🤔 maybe ({s}/10): interesting, but not a sure hit. Post only if you like it"
    else:
        score = f" · {'🔥 strong' if float(s) >= 7 else '👍 decent'} ({s}/10)"
    kind = {"hot_take": "🌶 hot take", "advice": "💡 advice", "story": "📖 story", "rant": "😤 rant",
            "funny": "😂 funny", "reaction": "😱 reaction", "skill": "🎯 skill"}.get(rec.get("type") or "", "")
    lines = [f"<b>🎬 Clip {i}/{n}</b>" + (f" · {kind}" if kind else "")
             + (f" · <a href=\"{camp['url']}\">{esc(camp['title'][:50])}</a>" if camp else ""),
             f"From {hms(rec['start'])}–{hms(rec['end'])} of the "
             + (f"<a href=\"{rec['vod']}\">VOD</a>" if rec.get("vod") else "VOD") + score,
             f"Why: {esc(rec.get('why', ''))}" if rec.get("why") else "",
             f"Key line from: {esc(SPEAKERS.get(rec.get('speaker') or '', rec.get('speaker') or ''))}"
             if rec.get("speaker") and rec.get("speaker") != "streamer" else "",
             f"Title proof: <i>{esc(rec['hook_evidence'][:300])}</i>" if rec.get("hook_evidence") else ""]
    if rec.get("reactions"):
        lines.append("Face: " + ", ".join(esc(r["label"]) for r in rec["reactions"][:2]))
    head = "\n".join(l for l in lines if l is not None)
    # The copy-paste texts go in their own message: a video caption is capped at 1024 characters.
    tags = rec.get("hashtags") or ""
    copy = []
    if rec.get("yt_title"):
        copy += ["<b>▶️ YouTube title:</b>", f"<code>{esc(rec['yt_title'])}</code>"]
    copy += ["<b>📸 Instagram caption" + (" / YouTube description" if rec.get("yt_title") else "") + ":</b>",
             f"<code>{esc(rec['caption_full'])}</code>"]
    if rec.get("x_text"):
        copy += ["<b>𝕏 post:</b>", f"<code>{esc((rec['x_text'] + ' ' + tags).strip())}</code>"]
    if rec.get("alt_hooks"):
        copy += ["<b>Other titles</b> (for another platform, so each post is a little different):"]
        copy += [f"• <code>{esc(h)}</code>" for h in rec["alt_hooks"]]
    if camp:
        copy += ["", f"⏱ Post, then submit the link on Content Rewards within "
                     f"{camp.get('submit_within') or '30 minutes'}."]
    if rec["size_mb"] > 49:
        telegram.send(token, chat, head + f"\n\n⚠️ File is {rec['size_mb']} MB, too big for Telegram; "
                      "download it from the GitHub Actions run (Artifacts).")
    else:
        telegram.send_video(token, chat, ROOT / rec["file"], head)
    if rec.get("cover"):
        try:
            telegram.send_photo(token, chat, ROOT / rec["cover"], f"🖼 Cover for clip {i}/{n} (Reels cover / Shorts thumbnail)")
        except telegram.TelegramError as e:
            log(f"cover not sent: {e}")
    telegram.send(token, chat, "\n".join(copy))


# "auto" Whisper models: large-v3-turbo when an NVIDIA GPU works (home PC), else base.en / small.en.
CFG = {"scan_model": "auto", "subtitle_model": "auto", "claude_model": "sonnet", "refine_model": "opus",
       "sub_pop": True, "sub_style": "classic", "rerank": True, "min_len": 15, "max_len": 180, "min_score": 6, "maybe_score": 5, "max_maybe": 2,
       "campaigns_per_run": 3, "vods_per_campaign": 2,
       "refine": True, "fresh_hours": 48, "candidate_pool": 6, "frames_per_candidate": 8,
       "visual_scan": True, "face_reactions": True, "mask_swears": True, "cover": True, "chart": True,
       "direction": "", "gaming_only": True, "channel": "Clutched Cuts (@ClutchedCuts)",
       "default_hashtags": ["#twitch", "#streamer", "#gaming", "#clips"]}


def parse_time(t: str) -> float:
    """"5:44:25", "44:25" or "20665" -> seconds."""
    sec = 0.0
    for part in str(t).strip().split(":"):
        sec = sec * 60 + float(part)
    return sec


def parse_fixes(text: str) -> dict[str, str]:
    """"crocodile=Crocodon; bob=Bobb" -> {"crocodile": "Crocodon", "bob": "Bobb"}."""
    out = {}
    for item in re.split(r"[;\n]", text or ""):
        if "=" in item:
            k, v = item.split("=", 1)
            if k.strip() and v.strip():
                out[k.strip()] = v.strip()
    return out


def recut(a, cfg: dict) -> int:
    """One clip exactly as asked: your start/end, title and spelling fixes, then to Telegram.
    For fixing a clip the clipper got almost right without another full run."""
    t0 = time.time()
    camp = campaign_info(a.campaign) if a.campaign else None
    start, end = parse_time(a.start), parse_time(a.end)
    if end - start < 3:
        raise SystemExit("--end must be after --start")
    fixes = parse_fixes(a.spelling)
    vod = source.info(a.url)
    log(f"recut: {vod['title']!r} by {vod['uploader']}, {hms(start)}-{hms(end)} ({end - start:.0f} s)")
    WORK.mkdir(parents=True, exist_ok=True)
    pad = 2.0
    sa = max(0.0, start - pad)
    sec = source.section(a.url, sa, end + pad, WORK / f"recut_{vod['id']}_{int(start)}")
    hint = (vocab_hint(vod, camp, []) + " " + " ".join(fixes.values())).strip()
    words = pick.fix_spelling(transcribe.words(sec, cfg["subtitle_model"], hint=hint), fixes)
    s, e = start - sa, end - sa
    words = [{**w, "start": w["start"] - s, "end": w["end"] - s} for w in words if w["end"] > s and w["start"] < e]
    day = OUT / dt.date.today().isoformat()
    day.mkdir(parents=True, exist_ok=True)
    final = day / f"{vod['id']}_{int(start)}_recut.mp4"
    lay = render.render(sec, words, a.title, final, ss=s, to=e, pop=cfg["sub_pop"],
                        style=a.style or cfg["sub_style"], punch=[p.strip() for p in a.punch.split(",") if p.strip()],
                        mask=cfg["mask_swears"])
    hashtags = " ".join((camp or {}).get("hashtags", []) or cfg["default_hashtags"])
    rec = {"recut": True, "score": None, "hook": a.title, "start": round(start, 1), "end": round(end, 1),
           "file": str(final.relative_to(ROOT)), "layout": lay["kind"], "caption": a.caption,
           "caption_full": f"{a.caption}\n\n{hashtags}".strip(), "vod": source.clean_url(a.url),
           "campaign": (camp or {}).get("id"), "size_mb": round(final.stat().st_size / 2**20, 1),
           "why": f"spelling fixed: {fixes}" if fixes else ""}
    if not a.no_send:
        deliver(rec, 1, 1, camp, load_env())
    print(json.dumps(rec, indent=2, ensure_ascii=False))
    log(f"done in {int(time.time() - t0)} s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m clipper")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--campaign", help="Content Rewards campaign id")
    r.add_argument("--auto", action="store_true", help="top campaigns from today's finder report")
    r.add_argument("--url", help="VOD or Google Drive link (with --campaign: footage for that campaign)")
    r.add_argument("--creator", default="")
    r.add_argument("--clips", type=int, default=3, help="clips per campaign")
    r.add_argument("--campaigns", type=int, default=None, help="auto mode: how many campaigns per run")
    r.add_argument("--max-minutes", type=int, default=None)
    r.add_argument("--no-send", action="store_true")
    r.add_argument("--keep-work", action="store_true")
    r.add_argument("--style", default="", choices=["", *render.SUB_STYLES], help="subtitle look")
    r.add_argument("--direction", default="", help='your instructions for this run, e.g. "only the boss '
                   'fight" or "skip 1:00:00-1:30:00"; they outrank the default rules')
    r.add_argument("--no-swear-mask", action="store_true", help="show swear words in the subtitles")
    r.add_argument("--moments", type=int, default=0, help="review mode: send the N strongest moments as "
                   "timestamps (no clips); clip the ones you like with recut")
    rc = sub.add_parser("recut", help="re-render one clip with your own times, title and spelling fixes")
    rc.add_argument("--url", required=True, help="VOD link")
    rc.add_argument("--start", required=True, help="start in the VOD: seconds or h:mm:ss")
    rc.add_argument("--end", required=True, help="end in the VOD: seconds or h:mm:ss")
    rc.add_argument("--title", default="", help="on-screen title (empty = none)")
    rc.add_argument("--caption", default="", help="post caption (hashtags are added)")
    rc.add_argument("--spelling", default="", help='fixes for the subtitles: "crocodile=Crocodon; bob=Bobb"')
    rc.add_argument("--campaign", default="", help="campaign id (for hashtags and the Telegram link)")
    rc.add_argument("--punch", default="", help='words to highlight in the subtitles: "crocodon, no way"')
    rc.add_argument("--style", default="", choices=["", *render.SUB_STYLES], help="subtitle look")
    rc.add_argument("--no-send", action="store_true")
    rc.add_argument("--keep-work", action="store_true")
    a = ap.parse_args()

    cfg = {**CFG, **load_json(ROOT / "config.json", {}).get("clipper", {})}
    if getattr(a, "style", ""):
        cfg["sub_style"] = a.style
    if getattr(a, "direction", ""):
        cfg["direction"] = a.direction
    if getattr(a, "moments", 0):
        cfg["moments"] = a.moments
    if getattr(a, "no_swear_mask", False):
        cfg["mask_swears"] = False
    if a.cmd == "recut":
        try:
            return recut(a, cfg)
        finally:
            if not a.keep_work and WORK.exists():
                shutil.rmtree(WORK, ignore_errors=True)
    if not (a.auto or a.campaign or a.url):
        ap.error("give --auto, --campaign or --url")
    if a.auto and a.campaign:
        ap.error("--auto and --campaign can't be combined")
    try:
        results, tried, reasons = [], [], []
        if a.url:
            camp = campaign_info(a.campaign) if a.campaign else None
            try:
                results, how = process(a.url, camp, a.creator, a.clips, a.max_minutes, not a.no_send, cfg)
            except NotGameplay as e:
                results, how = [], str(e)
                log(how)
            tried, reasons = [a.url], [how]
            if results and camp and not a.no_send:
                send_checklist(camp, cfg, load_env())
        else:
            # Auto mode walks the finder's ranking and clips up to `campaigns_per_run` campaigns,
            # trying up to `vods_per_campaign` VODs each until one gives clips. A VOD with nothing
            # clip-worthy, or one that can't be downloaded (deleted, age-restricted), is marked used
            # up. If YouTube refuses GitHub's servers ("not a bot"), that campaign is skipped for this
            # run only (it works from a home runner).
            want = 1 if a.campaign else (a.campaigns or cfg["campaigns_per_run"])
            attempts = 20  # hard cap, since instant refusals don't count
            skip: set[str] = set()
            done_campaigns = 0
            fatal = ""
            while done_campaigns < want and attempts > 0:
                try:
                    cid = a.campaign or auto_campaign(skip)
                except SystemExit as e:  # nothing left anywhere in today's report
                    reasons.append(str(e))
                    break
                camp = campaign_info(cid)
                skip.add(cid)
                if not camp["video_links"]:
                    if a.campaign:
                        raise SystemExit(f"Campaign '{camp['title']}' has no VODs, Drive files or channels "
                                         "to clip; pass the footage with --url.")
                    continue
                log(f"campaign {done_campaigns + 1}/{want}: {camp['title']} (VODs from {camp['vod_source']})")
                got, budget = [], cfg["vods_per_campaign"]
                checked = no_game = 0
                while budget > 0 and attempts > 0 and not got:
                    vod_url = next_vod([u for u in camp["video_links"] if u not in tried])
                    if not vod_url:
                        break
                    tried.append(vod_url)
                    budget -= 1
                    attempts -= 1
                    checked += 1
                    try:
                        got, how = process(vod_url, camp, a.creator, a.clips, a.max_minutes,
                                           not a.no_send, cfg)
                    except Exception as e:
                        msg = str(e)
                        how = f"{source.clean_url(vod_url)} failed: {msg.splitlines()[0][:160]}"
                        log(how)
                        if isinstance(e, NotGameplay):
                            no_game += 1
                            if a.max_minutes:  # a test run only loaded part of the VOD: prove nothing
                                reasons.append(how)
                                shutil.rmtree(WORK, ignore_errors=True)
                                continue
                        if "Sign in to confirm" in msg or "Private video" in msg or "unavailable" in msg.lower():
                            budget += 1  # refused before any real work: doesn't count
                        if "not a bot" in msg:
                            # YouTube refusing GitHub's servers: a property of the run, not the VOD.
                            # Don't mark it used up and don't try around it; move to the next campaign.
                            reasons.append(f"{camp['title'][:40]}: YouTube blocks cloud servers, skipped this run")
                            shutil.rmtree(WORK, ignore_errors=True)
                            break
                        if isinstance(e, BROKEN_SETUP):
                            # A bug or a broken install, not a bad VOD: every VOD would fail the same
                            # way. Keep the VOD for later and stop the run instead of downloading more.
                            fatal = how
                            shutil.rmtree(WORK, ignore_errors=True)
                            break
                        mark_used_up(vod_url, how)
                    reasons.append(how)
                    shutil.rmtree(WORK, ignore_errors=True)
                if got:
                    results += got
                    done_campaigns += 1
                    if not a.no_send:
                        send_checklist(camp, cfg, load_env())
                elif checked and no_game == checked and not a.max_minutes:
                    # Every VOD we tried had no gameplay (e.g. a "Streamer" campaign for someone who
                    # never games): leave the whole campaign alone for a while.
                    mark_non_gaming(cid, camp["title"], reasons[-1] if reasons else "no gameplay")
                    log(f"campaign skipped for {NON_GAMING_DAYS} days: no gameplay in its footage")
                if a.campaign or fatal:
                    break
            if fatal:
                reasons.append("Stopped early: this looks like a problem with the clipper or its install, "
                               "not the footage. No VOD was marked used up.")
        env = load_env()
        if not a.no_send and env.get("TELEGRAM_BOT_TOKEN") and env.get("TELEGRAM_CHAT_ID"):
            if not results:
                telegram.send(env["TELEGRAM_BOT_TOKEN"], env["TELEGRAM_CHAT_ID"],
                              f"🤷 Nothing this run (checked {len(tried)} VOD(s)): "
                              f"{telegram.esc('; '.join(reasons))[:700]}. Used-up VODs are skipped next time.")
            elif len(tried) > 1:
                camps = len({r.get("campaign") for r in results})
                maybes = sum(1 for r in results if r.get("maybe"))
                telegram.send(env["TELEGRAM_BOT_TOKEN"], env["TELEGRAM_CHAT_ID"],
                              f"✅ Run finished: {len(results)} {'moment' if cfg.get('moments') else 'clip'}(s) from {camps} campaign(s)"
                              + (f", {maybes} marked 🤔 maybe" if maybes else "")
                              + f". Checked {len(tried)} VOD(s).")
        print(json.dumps([{k: r.get(k) for k in ("file", "start", "end", "hook", "said", "link", "size_mb")}
                          for r in results], indent=2, ensure_ascii=False))
        # "Nothing worth posting" is a normal outcome, not a failed run.
        return 0 if (results or tried or reasons) else 1
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        return 1
    finally:
        if not a.keep_work and WORK.exists():
            shutil.rmtree(WORK, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
