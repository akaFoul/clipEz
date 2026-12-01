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

Pick the {n} best moments from this stream to turn into standalone vertical clips.

What makes a moment work:
- A clear hook in the first 2 seconds (a shout, a shocking line, a fail, a clutch, a funny reaction).
- A payoff: the joke lands, the play succeeds/fails, the reaction peaks.
- It makes sense without having watched the stream.
- Loud audio and chat spikes (listed below) usually mark real reactions, but use the transcript to judge.

Hard rules:
- Each clip is {min_len}-{max_len} seconds. Start 1-3 s before the setup, end right after the payoff.
- Clips must not overlap and must come from the transcript time range.
- Follow the campaign rules below (e.g. who must be on screen, what content is allowed).
- No negative or hateful framing of the creators.
- Everything you write is in English.

For each clip return:
- "start", "end": seconds from the start of the VOD (numbers).
- "hook": on-screen title, max 7 words, punchy, no hashtags, no emojis.
- "caption": post caption, 1-2 short sentences, must name the creator(s), may use 1 emoji, no hashtags.
- "why": one short sentence.

Reply with ONLY a JSON object: {{"clips": [{{"start": 0, "end": 0, "hook": "", "caption": "", "why": ""}}]}}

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


def _transcript_text(segs: list[dict], max_chars: int = 180_000) -> str:
    lines, buf, start = [], "", None
    for s in segs:
        if start is None:
            start = s["start"]
        buf += " " + s["text"]
        if s["end"] - start >= 6 or len(buf) > 220:
            lines.append(f"[{hms(start)}] {buf.strip()}")
            buf, start = "", None
    if buf.strip():
        lines.append(f"[{hms(start or 0)}] {buf.strip()}")
    text = "\n".join(lines)
    if len(text) > max_chars:  # very long VOD: keep lines near hype peaks first
        text = text[:max_chars]
    return text


def _claude(prompt: str, model: str) -> str:
    exe = shutil.which("claude")
    if not exe:
        raise RuntimeError("claude CLI not installed")
    if not (os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") or os.environ.get("ANTHROPIC_API_KEY")
            or os.environ.get("CLIPPER_ALLOW_LOCAL_CLAUDE")):
        raise RuntimeError("no CLAUDE_CODE_OAUTH_TOKEN")
    p = subprocess.run([exe, "-p", "--output-format", "json", "--model", model, "--max-turns", "1"],
                       input=prompt, capture_output=True, text=True, encoding="utf-8", timeout=900)
    if p.returncode != 0:
        raise RuntimeError(f"claude exited {p.returncode}: {p.stderr[-500:]}")
    return json.loads(p.stdout).get("result", "")


def _parse(text: str) -> list[dict]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON in Claude reply")
    return json.loads(m.group(0)).get("clips", [])


def _validate(clips: list[dict], duration: float, min_len: int, max_len: int, n: int) -> list[dict]:
    out: list[dict] = []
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
        out.append({"start": round(s, 1), "end": round(e, 1),
                    "hook": str(c.get("hook", ""))[:60], "caption": str(c.get("caption", ""))[:300],
                    "why": str(c.get("why", ""))[:200]})
    return out[:n]


def fallback(peaks: list[dict], n: int, length: int = 35) -> list[dict]:
    best = sorted(peaks, key=lambda p: p["score"], reverse=True)[:n]
    return [{"start": max(0, p["t"] - 12), "end": max(0, p["t"] - 12) + length, "hook": "", "caption": "",
             "why": f"signal peak (score {p['score']})"} for p in sorted(best, key=lambda p: p["t"])]


def choose(*, segs, peaks, vod, campaign, rules_text, creators, n, min_len, max_len, model) -> tuple[list[dict], str]:
    sig = "\n".join(f"{hms(p['t'])}  {p['score']}  {p['loud_z']}  {p['chat_z']}" for p in peaks) or "(none)"
    prompt = PROMPT.format(n=n, min_len=min_len, max_len=max_len, campaign=campaign or "(none)",
                           creators=creators or vod.get("uploader", ""), rules=(rules_text or "(none)")[:6000],
                           title=vod["title"], uploader=vod["uploader"], duration=hms(vod["duration"]),
                           signals=sig, transcript=_transcript_text(segs))
    try:
        clips = _validate(_parse(_claude(prompt, model)), vod["duration"], min_len, max_len, n)
        if clips:
            return clips, "claude"
        reason = "Claude returned no usable clips"
    except Exception as e:
        reason = str(e)
    return _validate(fallback(peaks, n), vod["duration"], min_len, max_len, n), f"signals only ({reason})"
