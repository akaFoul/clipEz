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
import shutil
import sys
import time
import traceback
from pathlib import Path

from finder import rules as rules_mod
from finder import telegram
from finder.__main__ import load_env, load_json, save_json

from . import pick, render, signals, source, transcribe
from .tools import ffmpeg, hms, run

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
WORK = ROOT / "work"
OUT = ROOT / "out"
CLIPPED = DATA / "clipped.json"


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---------- campaign / VOD selection ----------

def campaign_info(cid: str) -> dict:
    latest = load_json(DATA / "latest.json", {})
    camp = next((c for c in latest.get("us", []) if c["id"] == cid), None)
    cache = load_json(DATA / "rules" / f"{cid}.json", {})
    if not cache.get("video_links") and camp:
        cache.update(rules_mod.fetch_rules(camp.get("description", "")))
    if not camp and not cache:
        raise SystemExit(f"Campaign {cid} not found in data/latest.json; run the finder first.")
    camp = camp or {"id": cid, "title": cid, "url": f"https://contentrewards.com/c/campaigns/{cid}"}
    return {"id": cid, "title": camp.get("title", cid), "url": camp.get("url"),
            "rules_text": cache.get("text", ""), "hashtags": cache.get("hashtags", []),
            "submit_within": cache.get("submit_within"), "video_links": cache.get("video_links", [])}


def auto_campaign() -> str:
    """Highest-ranked campaign in today's report that lists VODs we haven't fully clipped."""
    latest = load_json(DATA / "latest.json", {})
    done = load_json(CLIPPED, {})
    for c in latest.get("us", []):
        cache = load_json(DATA / "rules" / f"{c['id']}.json", {})
        if "video_links" not in cache:  # cached before VOD links were collected
            cache = rules_mod.fetch_rules(c.get("description", ""))
        links = cache.get("video_links") or []
        if any(source.clean_url(u) not in done for u in links):
            return c["id"]
    raise SystemExit("No campaign in today's report has unclipped VODs.")


def next_vod(links: list[str]) -> str:
    done = load_json(CLIPPED, {})
    fresh = [u for u in links if source.clean_url(u) not in done]
    if fresh:
        return fresh[0]
    return min(links, key=lambda u: len(done.get(source.clean_url(u), {}).get("clips", [])))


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

    segs_file = work / f"segments_{audio.stem}.json"
    segs = load_json(segs_file, None)
    if segs is None:
        log(f"transcribing with {cfg['scan_model']}...")
        segs = transcribe.segments(audio, cfg["scan_model"])
        save_json(segs_file, segs)
    log(f"transcript: {len(segs)} segments")

    loud = signals.loudness(audio)
    msgs = source.chat_times(vod_url, work)
    chat = signals.chat_rate(msgs, len(loud)) if msgs else None
    peaks = signals.peaks(loud, chat)
    log(f"signals: {len(loud)} s audio, {len(msgs)} chat messages, {len(peaks)} peaks")

    done = load_json(CLIPPED, {}).get(source.clean_url(vod_url), {}).get("clips", [])
    use_refine = pick.available() and cfg["refine"]
    pool = cfg["candidate_pool"] if use_refine else n
    clips, how = pick.choose(segs=segs, peaks=[p for p in peaks if not any(d["start"] <= p["t"] <= d["end"] for d in done)],
                             vod=vod, campaign=(camp or {}).get("title"), rules_text=(camp or {}).get("rules_text"),
                             creators=creator, n=pool, min_len=cfg["min_len"], max_len=cfg["max_len"],
                             model=cfg["claude_model"], loud_z=signals._z(loud, 3),
                             min_score=cfg["min_score"] - (1 if use_refine else 0))
    clips = [c for c in clips if not any(c["start"] < d["end"] and c["end"] > d["start"] for d in done)]
    log(f"first pass: {len(clips)} candidates ({how})")

    # Download each candidate with some padding so the second pass can trim in either direction.
    pad_a, pad_b = 4.0, 14.0
    cands = []
    for i, c in enumerate(clips, 1):
        a = max(0.0, c["start"] - pad_a)
        b = min(vod["duration"] or c["end"] + pad_b, c["end"] + pad_b)
        sec = source.section(vod_url, a, b, work / f"sec_{vod['id']}_{int(a)}")
        words = transcribe.words(sec, cfg["subtitle_model"])
        length = b - a
        fr_dir = work / f"frames_{i}"
        fr = render.frames(sec, 0.5, length - 0.5, fr_dir, cfg["frames_per_candidate"]) if use_refine else []
        times = [0.5 + (length - 1) * (k + 0.5) / max(len(fr), 1) for k in range(len(fr))]
        cands.append({**c, "id": i, "sec": sec, "abs_start": a, "length": length, "words": words,
                      "frames": list(zip(fr, times)), "rel_start": c["start"] - a, "rel_end": c["end"] - a})
        log(f"candidate {i}: {hms(c['start'])}-{hms(c['end'])} score {c.get('score')} {c['hook']!r}")

    if use_refine and cands:
        try:
            final_clips, how2 = pick.refine(cands, work, creator or vod["uploader"], (camp or {}).get("rules_text", ""),
                                            cfg["claude_model"], cfg["min_score"], n)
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
        s, e = c["rel_start"], snap_end(c["words"], c["rel_end"], c["length"])
        start_abs, end_abs = c["abs_start"] + s, c["abs_start"] + e
        tag = f"{vod['id']}_{int(start_abs)}"
        log(f"clip {i}/{len(final_clips)}: {hms(start_abs)}-{hms(end_abs)} score {c.get('score')} {c['hook']!r}")
        words = [{**w, "start": w["start"] - s, "end": w["end"] - s} for w in c["words"]
                 if w["end"] > s and w["start"] < e]
        final = day / f"{tag}.mp4"
        lay = render.render(c["sec"], words, c["hook"], final, ss=s, to=e)
        hashtags = " ".join((camp or {}).get("hashtags", []) or cfg["default_hashtags"])
        caption = f"{c['caption']}\n\n{hashtags}".strip()
        rec = {k: v for k, v in c.items() if k in ("score", "hook", "caption", "why")}
        rec.update({"start": round(start_abs, 1), "end": round(end_abs, 1), "file": str(final.relative_to(ROOT)),
                    "layout": lay["kind"], "layout_note": lay.get("why"), "caption_full": caption,
                    "vod": source.clean_url(vod_url), "campaign": (camp or {}).get("id"), "how": how,
                    "size_mb": round(final.stat().st_size / 2**20, 1)})
        results.append(rec)
        if send:
            deliver(rec, i, len(final_clips), camp, env)
    for c in cands:
        c["sec"].unlink(missing_ok=True)

    state = load_json(CLIPPED, {})
    entry = state.setdefault(source.clean_url(vod_url), {"title": vod["title"], "clips": []})
    entry["clips"] += [{"start": r["start"], "end": r["end"], "date": dt.date.today().isoformat(),
                        "campaign": r["campaign"]} for r in results]
    save_json(CLIPPED, state)
    save_json(day / f"{vod['id']}.json", results)
    log(f"done in {int(time.time() - t0)} s")
    return results, how


def snap_end(words: list[dict], end: float, limit: float, max_extend: float = 6.0) -> float:
    """Move the end past the sentence in progress: keep extending while the next word follows
    within 0.5 s, then add a short tail. Never more than max_extend seconds later."""
    stop = min(limit, end + max_extend)
    new_end = end
    for w in words:
        if w["end"] <= new_end:
            continue
        if w["start"] - new_end > 0.5 or w["end"] > stop:
            break
        new_end = w["end"]
    return min(limit, new_end + 0.6)


def deliver(rec: dict, i: int, n: int, camp: dict | None, env: dict) -> None:
    token, chat = env.get("TELEGRAM_BOT_TOKEN"), env.get("TELEGRAM_CHAT_ID")
    if not (token and chat):
        log("Telegram not configured; clip saved locally only.")
        return
    esc = telegram.esc
    s = rec.get("score")
    score = (f" · {'🔥 strong' if float(s) >= 7 else '👍 decent'} ({s}/10)" if s is not None
             else " · picked by loudness only")
    lines = [f"<b>🎬 Clip {i}/{n}</b>" + (f" · <a href=\"{camp['url']}\">{esc(camp['title'][:50])}</a>" if camp else ""),
             f"From {hms(rec['start'])}–{hms(rec['end'])} of the VOD{score}",
             f"Why: {esc(rec.get('why', ''))}" if rec.get("why") else "",
             "", "<b>Caption to post:</b>", f"<code>{esc(rec['caption_full'])}</code>"]
    if camp:
        lines += ["", f"⏱ Post, then submit the link on Content Rewards within "
                      f"{camp.get('submit_within') or '30 minutes'}."]
    if rec["size_mb"] > 49:
        telegram.send(token, chat, "\n".join(lines) + f"\n\n⚠️ File is {rec['size_mb']} MB, too big for Telegram; "
                      "download it from the GitHub Actions run (Artifacts).")
    else:
        telegram.send_video(token, chat, ROOT / rec["file"], "\n".join(lines))


CFG = {"scan_model": "base.en", "subtitle_model": "small.en", "claude_model": "sonnet",
       "min_len": 15, "max_len": 45, "min_score": 6, "max_vods_per_run": 3,
       "refine": True, "candidate_pool": 6, "frames_per_candidate": 5,
       "default_hashtags": ["#twitch", "#streamer", "#gaming", "#clips"]}


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m clipper")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    g = r.add_mutually_exclusive_group(required=True)
    g.add_argument("--campaign")
    g.add_argument("--auto", action="store_true")
    g.add_argument("--url")
    r.add_argument("--creator", default="")
    r.add_argument("--clips", type=int, default=3)
    r.add_argument("--max-minutes", type=int, default=None)
    r.add_argument("--no-send", action="store_true")
    r.add_argument("--keep-work", action="store_true")
    a = ap.parse_args()

    cfg = {**CFG, **load_json(ROOT / "config.json", {}).get("clipper", {})}
    camp = None
    try:
        results, tried, reasons = [], [], []
        if a.url:
            results, how = process(a.url, None, a.creator, a.clips, a.max_minutes, not a.no_send, cfg)
            tried, reasons = [a.url], [how]
        else:
            camp = campaign_info(a.campaign or auto_campaign())
            if not camp["video_links"]:
                raise SystemExit(f"Campaign '{camp['title']}' lists no VOD links; use --url with a VOD from it.")
            log(f"campaign: {camp['title']}")
            # A VOD with nothing clip-worthy is remembered as done; move on to the next one.
            for _ in range(min(cfg["max_vods_per_run"], len(camp["video_links"]))):
                vod_url = next_vod(camp["video_links"])
                if vod_url in tried:
                    break
                tried.append(vod_url)
                results, how = process(vod_url, camp, a.creator, a.clips, a.max_minutes, not a.no_send, cfg)
                reasons.append(how)
                if results:
                    break
                shutil.rmtree(WORK, ignore_errors=True)
        env = load_env()
        if not results and not a.no_send and env.get("TELEGRAM_BOT_TOKEN") and env.get("TELEGRAM_CHAT_ID"):
            telegram.send(env["TELEGRAM_BOT_TOKEN"], env["TELEGRAM_CHAT_ID"],
                          f"🤷 Checked {len(tried)} VOD(s), no clip-worthy moment: "
                          f"{telegram.esc('; '.join(reasons))[:600]}. The next run tries other VODs.")
        print(json.dumps([{k: r[k] for k in ("file", "start", "end", "hook", "layout", "size_mb", "how")}
                          for r in results], indent=2, ensure_ascii=False))
        return 0 if results else 1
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
