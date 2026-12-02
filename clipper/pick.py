"""Choose the clip-worthy moments.

Claude reads the transcript plus the hype signals and the campaign rules and
returns moments as JSON. Runs through the Claude Code CLI (`claude -p`), which
uses the CLAUDE_CODE_OAUTH_TOKEN from `claude setup-token` (no API key).
Falls back to the strongest signal peaks if Claude isn't available.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess

from .tools import hms

PROMPT = """You are an expert short-form video editor who clips Twitch/Kick/YouTube streams into viral
YouTube Shorts, Instagram Reels and X videos for an English-speaking (US/UK/CA/AU) audience.

Find the {k} strongest candidate moments in this stream, score each one honestly, and return them.
Only clips a stranger scrolling Shorts would stop for are worth anything; most of a stream is filler.

What makes a moment go viral:
- A hook in the first 1-2 seconds: a scream, a shocking/quotable line, a huge fail, a clutch play,
  a big laugh, a heated argument, an unexpected event.
- A clear payoff inside the clip: the joke lands, the play succeeds or fails, the reaction peaks.
- It makes sense with zero context about the stream or the people.
- Lines marked 🔊 had a loud spike (shouting/laughing): strong evidence of a real reaction.

NEVER pick (score these 1-3 if they appear): stream intros and "are we live", setting up, tech/audio/
mic problems, reading chat or donations, talking about schedules, sponsors or merch, loading screens,
waiting in lobbies, explaining rules or menus, calm small talk, anything from the first 8 minutes
unless it is truly exceptional.

Hard rules:
- Each clip is {min_len}-{max_len} seconds; 20-35 s is ideal. Start 1-2 s before the hook/setup,
  end right after the payoff. No slow build-ups.
- Clips must not overlap and must come from the transcript time range.
- Follow the campaign rules below (e.g. who must be on screen, what content is allowed).
- No negative or hateful framing of the creators.
- Everything you write is in English.

For each candidate return:
- "start", "end": seconds from the start of the VOD (numbers).
- "score": 1-10, how likely it is to get 100k+ views as a standalone Short (be strict: 7+ only for
  moments you would bet on).
- "hook": on-screen title, max 7 words, punchy curiosity-gap style, no hashtags, no emojis.
- "caption": post caption, 1-2 short sentences, must name the creator(s), may use 1 emoji, no hashtags.
- "why": one short sentence.

Reply with ONLY a JSON object, best first:
{{"clips": [{{"start": 0, "end": 0, "score": 0, "hook": "", "caption": "", "why": ""}}]}}

CAMPAIGN: {campaign}
CREATOR(S): {creators}
CAMPAIGN RULES (excerpt):
{rules}

VOD: "{title}" by {uploader}, {duration}

HYPE SIGNALS (time, combined z-score, loudness z, chat z):
{signals}

TRANSCRIPT ([h:mm:ss] text):
{transcript}
"""


def _transcript_text(segs: list[dict], loud_z=None, max_chars: int = 180_000) -> str:
    lines, buf, start, end = [], "", None, 0.0

    def flush():
        hot = loud_z is not None and len(loud_z) and \
            loud_z[int(start):max(int(end) + 1, int(start) + 1)].max(initial=0) >= 2.0
        lines.append(f"[{hms(start)}]{' 🔊' if hot else ''} {buf.strip()}")

    for s in segs:
        if start is None:
            start = s["start"]
        buf += " " + s["text"]
        end = s["end"]
        if end - start >= 6 or len(buf) > 220:
            flush()
            buf, start = "", None
    if buf.strip():
        start = start or 0
        flush()
    text = "\n".join(lines)
    if len(text) > max_chars:  # very long VOD: keep lines near hype peaks first
        text = text[:max_chars]
    return text


def available() -> bool:
    return bool(shutil.which("claude")) and bool(
        os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")
        or os.environ.get("CLIPPER_ALLOW_LOCAL_CLAUDE"))


def _claude(prompt: str, model: str, cwd: str | None = None, read_files: bool = False) -> str:
    exe = shutil.which("claude")
    if not exe:
        raise RuntimeError("claude CLI not installed")
    if not available():
        raise RuntimeError("no CLAUDE_CODE_OAUTH_TOKEN")
    cmd = [exe, "-p", "--output-format", "json", "--model", model]
    # Reading images needs the Read tool and a turn per file; nothing else is allowed.
    cmd += ["--allowedTools", "Read", "--max-turns", "60"] if read_files else ["--max-turns", "1"]
    p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                       timeout=1500, cwd=cwd)
    if p.returncode != 0:
        raise RuntimeError(f"claude exited {p.returncode}: {p.stderr[-500:]}")
    return json.loads(p.stdout).get("result", "")


def _parse(text: str) -> list[dict]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON in Claude reply")
    return json.loads(m.group(0)).get("clips", [])


def _validate(clips: list[dict], duration: float, min_len: int, max_len: int, n: int,
              min_score: float | None = None) -> list[dict]:
    out: list[dict] = []
    if min_score is not None:
        clips = sorted((c for c in clips if float(c.get("score") or 0) >= min_score),
                       key=lambda c: float(c.get("score") or 0), reverse=True)
    for c in clips:
        try:
            s, e = float(c["start"]), float(c["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if e - s < min_len:
            e = s + min_len
        if e - s > max_len:
            e = s + max_len
        if s < 0 or (duration and e > duration):
            continue
        if any(s < o["end"] and e > o["start"] for o in out):
            continue
        out.append({"start": round(s, 1), "end": round(e, 1), "score": c.get("score"),
                    "hook": str(c.get("hook", ""))[:60], "caption": str(c.get("caption", ""))[:300],
                    "why": str(c.get("why", ""))[:200]})
    return out[:n]


def fallback(peaks: list[dict], n: int, length: int = 35) -> list[dict]:
    best = sorted(peaks, key=lambda p: p["score"], reverse=True)[:n]
    return [{"start": max(0, p["t"] - 12), "end": max(0, p["t"] - 12) + length, "hook": "", "caption": "",
             "why": f"signal peak (score {p['score']})"} for p in sorted(best, key=lambda p: p["t"])]


def choose(*, segs, peaks, vod, campaign, rules_text, creators, n, min_len, max_len, model,
           loud_z=None, min_score: float = 7) -> tuple[list[dict], str]:
    sig = "\n".join(f"{hms(p['t'])}  {p['score']}  {p['loud_z']}  {p['chat_z']}" for p in peaks) or "(none)"
    prompt = PROMPT.format(k=max(12, n * 4), min_len=min_len, max_len=max_len, campaign=campaign or "(none)",
                           creators=creators or vod.get("uploader", ""), rules=(rules_text or "(none)")[:6000],
                           title=vod["title"], uploader=vod["uploader"], duration=hms(vod["duration"]),
                           signals=sig, transcript=_transcript_text(segs, loud_z))
    try:
        cands = _parse(_claude(prompt, model))
        clips = _validate(cands, vod["duration"], min_len, max_len, n, min_score)
        if clips:
            return clips, f"claude ({len(cands)} candidates, kept score >= {min_score:g})"
        if cands:  # nothing good enough: say so instead of sending filler
            return [], f"claude found no moment scoring >= {min_score:g} (best {max(float(c.get('score') or 0) for c in cands):g})"
        reason = "Claude returned no usable clips"
    except Exception as e:
        reason = str(e)
    return _validate(fallback(peaks, n), vod["duration"], min_len, max_len, n), f"signals only ({reason})"


REFINE = """You are the final editor for vertical clips (YouTube Shorts / Reels / X) cut from a stream by
{creators}. Below are {k} candidate clips. For each one you get the exact words spoken (seconds from the
start of that candidate's footage) and frame images you MUST open with the Read tool before judging,
so you know what is actually on screen.

For every candidate decide:
- Is there ONE clear arc: hook in the first 1-2 seconds -> build -> payoff? Trim "start"/"end" (seconds
  within that candidate's footage) to the tightest version of that arc: 15-40 s, no dead air at the
  start, end right after the payoff/reaction. If there is no real arc, set "keep": false.
- Never end in the middle of a sentence, an action or a reaction: let the laugh/scream/punchline
  finish, then end 0.5-1 s later. The footage runs past the first-pass idea on purpose, so extend
  "end" when the moment continues. Ending too early is worse than ending 2 s late.
- "score" 1-10: would a stranger stop scrolling and watch to the end? Be strict and compare the
  candidates with each other; 7+ only if you would bet on it.
- "hook": on-screen title for the first 3 s, max 7 words, describes what really happens in THIS clip
  (curiosity gap, no spoilers of the payoff, no emojis, no hashtags).
- "caption": 1-2 short sentences that match exactly what is said and shown in THIS clip, naming the
  creator(s). May use 1 emoji. No hashtags.
- "why": one short sentence.
Never invent things that are not in the words or frames. Follow the campaign rules: {rules}

Reply with ONLY a JSON object:
{{"clips": [{{"id": 1, "keep": true, "score": 0, "start": 0, "end": 0, "hook": "", "caption": "", "why": ""}}]}}

CANDIDATES:
{blocks}
"""


def _words_text(words: list[dict]) -> str:
    lines, cur, t0 = [], [], None
    for w in words:
        if t0 is None:
            t0 = w["start"]
        cur.append(w["word"])
        if w["end"] - t0 >= 2.5:
            lines.append(f"  [{t0:5.1f}s] {' '.join(cur)}")
            cur, t0 = [], None
    if cur:
        lines.append(f"  [{t0:5.1f}s] {' '.join(cur)}")
    return "\n".join(lines) or "  (no speech)"


def refine(cands: list[dict], workdir, creators: str, rules: str, model: str, min_score: float,
           n: int) -> tuple[list[dict], str]:
    """Second pass with real footage. Each cand: id, words (relative), frames [(path, t)], length,
    and the first-pass hook/caption/score. Returns the kept clips with relative start/end."""
    blocks = []
    for c in cands:
        fr = "\n".join(f"  frame at {t:4.1f}s: {p.relative_to(workdir).as_posix()}"
                       for p, t in c["frames"])
        blocks.append(f"### Candidate {c['id']} (footage length {c['length']:.0f}s; first-pass idea: "
                      f"\"{c.get('hook', '')}\" - {c.get('why', '')})\nFRAMES:\n{fr}\nWORDS:\n{_words_text(c['words'])}")
    prompt = REFINE.format(creators=creators or "the streamer", k=len(cands),
                           rules=(rules or "(none)")[:1500], blocks="\n\n".join(blocks))
    out = _parse(_claude(prompt, model, cwd=str(workdir), read_files=True))
    by_id = {c["id"]: c for c in cands}
    kept = []
    for r in out:
        c = by_id.get(r.get("id"))
        if not c or not r.get("keep", True):
            continue
        try:
            s, e, score = float(r["start"]), float(r["end"]), float(r.get("score") or 0)
        except (KeyError, TypeError, ValueError):
            continue
        s, e = max(0.0, s), min(c["length"], e)
        if score < min_score or e - s < 12:
            continue
        kept.append({**c, "rel_start": s, "rel_end": e, "score": score,
                     "hook": str(r.get("hook", ""))[:60], "caption": str(r.get("caption", ""))[:300],
                     "why": str(r.get("why", ""))[:200]})
    kept.sort(key=lambda c: c["score"], reverse=True)
    return kept[:n], f"refined with frames: kept {min(len(kept), n)} of {len(cands)}"
