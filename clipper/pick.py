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

Two kinds of moments go viral; look for BOTH with equal effort:

1. Reaction moments: a scream, a huge fail, a clutch play, a big laugh, a jump scare, a heated
   argument, an unexpected event. Lines marked 🔊 had a loud spike (shouting/laughing): strong evidence.
2. Talking moments, which are often quiet, so never skip a line just because it has no 🔊:
   - hot takes and controversial opinions ("unpopular opinion...", "X is overrated", calling someone out)
   - real advice or life lessons (money, dating, fitness, career, streaming, mindset) said with conviction
   - rants where the streamer gets passionate about something
   - wild personal stories with a punchline or a twist
   - roasts, savage comebacks, brutally honest answers to chat questions
   - quotable one-liners people would repost or argue about in the comments
   For these the hook is the claim itself: start ON the bold sentence (or 1 s before it), never on
   the lead-up. Comment-section arguments are good: a take people disagree with spreads.

3. Lines the streamer did not write: the transcript has everything heard on stream, so some lines are
   the streamer reading game dialogue or subtitles out loud, a game character/NPC talking, the streamer
   reading chat, donations or superchats, or another person. These can be great moments (a savage NPC
   line, a rude superchat, a wild donation, then the streamer's reaction), so don't skip them. But know
   who said what: never present read-aloud or game lines as the streamer's own opinion, trash talk or
   hot take. Hints: theatrical or scripted wording, quest/item/boss names, "says here...", "X donated",
   a sudden change of voice or style. When unsure, say so in "why".

Either way: the clip needs a clear payoff (the joke lands, the play resolves, the take is fully
stated and justified) and must make sense with zero context about the stream or the people.

Our channel is gaming-first. If this stream has gameplay, make at least half of your candidates gameplay
moments: great plays, clutches, outplays, big fails, rage, funny game events, reactions to something that
happened in the game. In the transcript these show up as game callouts ("he's one HP", "no way he
flashed", "let's go"), sudden shouting, teammates yelling, or chat-spike/🔊 lines while playing. A
quiet streamer can make a great play with little reaction, so a gameplay line with a big chat or
replay signal is worth a candidate even when the words are calm. Talking moments still count when
they are strong; don't fill the list with weak gameplay either.

NEVER pick (score these 1-3 if they appear): stream intros and "are we live", setting up, tech/audio/
mic problems, reading chat or donations, talking about schedules, sponsors or merch, loading screens,
waiting in lobbies, explaining rules or menus, small talk with no opinion, story or joke in it,
anything from the first 8 minutes unless it is truly exceptional.

Hard rules:
- Length follows the moment: as long as it needs to feel complete, never longer ({min_len}-{max_len} s).
  A quick reaction or one-liner is usually 15-35 s, a play or a joke with setup 30-60 s, a story, rant
  or long fight can run 1-3 minutes when every second earns its place. Start 1-2 s before the
  hook/setup, end right after the payoff. No slow build-ups, no dead air.
- Clips must not overlap and must come from the transcript time range.
- Follow the campaign rules below (e.g. who must be on screen, what content is allowed).
- No negative or hateful framing of the creators.
- Everything you write is in English.

For each candidate return:
- "start", "end": seconds from the start of the VOD (numbers).
- "type": one of "reaction", "funny", "hot_take", "advice", "story", "rant", "skill".
- "speaker": who says the key line: "streamer", "game" (dialogue/NPC/subtitles read or played),
  "chat" (chat, donation or superchat), or "other" (a guest, teammate, friend).
- "score": 1-10, would a stranger scrolling Shorts stop and watch this to the end? 7+ only for
  moments you would bet on; 5-6 = clearly interesting but not a sure hit; 1-4 = filler. Small or new
  streamers have quieter streams: score the moment itself, not how big the streamer is.
- "hook": title shown on screen for the whole clip, max 7 words, about what THIS clip shows. Reactions: curiosity gap ("He did NOT expect this").
  Talking moments: the take itself, sharpened ("Most streamers quit for this reason"). Lines the streamer
  didn't write are credited to their source ("The game just roasted her", "Chat said WHAT?"). Only claim
  what the transcript shows. No hashtags, no emojis.
- "caption": post caption, 1-2 short sentences, must name the creator(s), may use 1 emoji, no hashtags.
  For hot takes, end with a short question that invites people to argue in the comments.
- "why": one short sentence.

Reply with ONLY a JSON object, best first:
{{"clips": [{{"start": 0, "end": 0, "type": "", "speaker": "", "score": 0, "hook": "", "caption": "", "why": ""}}]}}

CAMPAIGN: {campaign}
CREATOR(S): {creators}
CAMPAIGN RULES (excerpt):
{rules}

VOD: "{title}" by {uploader}, {duration}
{strategy}
HYPE SIGNALS (time, combined z-score, loudness z, chat z, most-replayed z, viewer-clips z; TOP = one of
the 3 biggest peaks). Chat z is how hard chat reacted: a high chat z with low loudness is often a quiet
streamer making a great play. Most-replayed z is from YouTube viewers rewatching that part, and
viewer-clips z is where Twitch viewers made their own clips: both are very strong evidence.
{signals}
{audience}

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
                    "type": str(c.get("type", ""))[:20], "speaker": str(c.get("speaker", ""))[:20],
                    "hook": str(c.get("hook", ""))[:60], "caption": str(c.get("caption", ""))[:300],
                    "why": str(c.get("why", ""))[:200]})
    return out[:n]


def fallback(peaks: list[dict], n: int, length: int = 35) -> list[dict]:
    best = sorted(peaks, key=lambda p: p["score"], reverse=True)[:n]
    return [{"start": max(0, p["t"] - 12), "end": max(0, p["t"] - 12) + length, "hook": "", "caption": "",
             "why": f"signal peak (score {p['score']})"} for p in sorted(best, key=lambda p: p["t"])]


FRESH = """
STRATEGY: this stream is NEW (went out {age} ago). Speed wins here: other clippers haven't posted
its moments yet, so the biggest, most obvious moments (the TOP peaks, where chat exploded, the loudest
reactions) are the best bets. Make sure the strongest of those are in your list.
"""
OLD = """
STRATEGY: this stream went out {age} ago. Other clippers have most likely already posted its biggest,
loudest moments (the TOP peaks), and a copy of a moment that's already out gets few views. Prefer strong
moments they probably skipped: talking moments (hot takes, advice, stories, rants) and smaller reactions
that still pay off. Pick a TOP peak only if it is clearly better than everything else.
"""
SET = """
STRATEGY: this campaign pays only for clips of the VODs it lists, so every clipper works on these same
streams and nobody is "first" on any moment. The best moments are the right ones: the TOP peaks and what
viewers clipped themselves (their clip titles say what happened) are proven, so use them freely next to
strong moments others may have missed. Our cut stands apart through its timing, title and caption.
"""


def strategy(age_hours: float | None, fresh_hours: float, listed: bool = False) -> tuple[str, str]:
    """(prompt paragraph, short label) for a stream of this age; nothing if the age is unknown.
    `listed`: the campaign gave its own VODs, so age says nothing about what others have posted."""
    if listed:
        return SET, "campaign's own VODs: best moments, viewer clips welcome"
    if age_hours is None:
        return "", "stream age unknown"
    age = f"{age_hours:.0f} hours" if age_hours < 48 else f"{age_hours / 24:.0f} days"
    if age_hours <= fresh_hours:
        return FRESH.format(age=age), f"new stream ({age} old): biggest moments"
    return OLD.format(age=age), f"older stream ({age} old): moments others skipped"


PART_CHARS = 150_000  # transcript size Claude reads in one go; longer streams are read in parts


def audience_text(streamer: dict | None, clips: list[dict] | None, chat_samples: dict | None) -> str:
    """Streamer size, viewers' own clips and live chat samples, as prompt text."""
    out = []
    if streamer:
        tier_note = {
            "big": "Big streamer: chat spikes, viewer clips and replays are reliable; lean on them.",
            "mid": "Mid-size streamer: audience signals are useful but noisier; confirm with the transcript.",
            "small": "Small or new streamer: audience signals are thin. Judge mainly by the transcript and the "
                     "gameplay; a quiet moment can still be great.",
        }[streamer["tier"]]
        out.append(f"STREAMER: {streamer['login']}, Twitch {streamer['type']}, {streamer['followers']:,} followers, "
                   f"account {streamer.get('account_years')} years old. {tier_note}")
    if clips:
        out.append("VIEWER CLIPS (moments Twitch viewers clipped themselves: time in VOD, views, their title; the "
                   "title often says what happened):")
        out += [f"  {hms(c['t'])}  {c['views']:>6} views  {c['title']}" for c in clips[:20]]
    if chat_samples:
        out.append("LIVE CHAT AT THE BIGGEST SPIKES (time in VOD: sample messages):")
        for t in sorted(chat_samples)[:25]:
            out.append(f"  {hms(t)}: " + " | ".join(m[:60] for m in chat_samples[t][:6]))
    return "\n".join(out) + ("\n" if out else "")


def _part_audience(aud: dict | None, a: float, b: float) -> str:
    """Audience info limited to the [a, b) part of the stream that Claude is reading."""
    if not aud:
        return ""
    return audience_text(aud.get("streamer"),
                         [c for c in aud.get("clips") or [] if a <= c["t"] < b],
                         {t: m for t, m in (aud.get("chat_samples") or {}).items() if a <= t < b})


def choose(*, segs, peaks, vod, campaign, rules_text, creators, n, min_len, max_len, model,
           loud_z=None, min_score: float = 7, strategy_text: str = "",
           audience: dict | None = None) -> tuple[list[dict], str]:
    """Ask Claude for the best moments. A long stream (6+ hours) is too big to read at once, so it is
    split into equal time parts; each part is read on its own and the best moments of all parts win."""
    top = {p["t"] for p in sorted(peaks, key=lambda p: p["score"], reverse=True)[:3]}
    full = _transcript_text(segs, loud_z, max_chars=10**9)
    parts = max(1, -(-len(full) // PART_CHARS))
    span = (max((s["end"] for s in segs), default=0) + 1) / parts
    cands, errors = [], []
    for k in range(parts):
        a, b = k * span, (k + 1) * span
        part_segs = [s for s in segs if a <= s["start"] < b]
        if not part_segs:
            continue
        part_peaks = [p for p in peaks if a <= p["t"] < b]
        sig = "\n".join(f"{hms(p['t'])}  {p['score']}  {p['loud_z']}  {p['chat_z']}  {p.get('replay_z')}  {p.get('clips_z')}"
                        f"{'  TOP' if p['t'] in top else ''}"
                        for p in part_peaks) or "(none)"
        note = (f"\nPART {k + 1} OF {parts}: this stream is long, so you only get {hms(a)}-{hms(b)}. "
                "Find the best moments in this part.\n") if parts > 1 else ""
        prompt = PROMPT.format(k=max(12, n * 4) if parts == 1 else max(8, n * 3), min_len=min_len, max_len=max_len,
                               campaign=campaign or "(none)", creators=creators or vod.get("uploader", ""),
                               rules=(rules_text or "(none)")[:6000], title=vod["title"], uploader=vod["uploader"],
                               duration=hms(vod["duration"]), strategy=strategy_text + note, signals=sig,
                               audience=_part_audience(audience, a, b),
                               transcript=_transcript_text(part_segs, loud_z, max_chars=PART_CHARS + 20_000))
        try:
            cands += _parse(_claude(prompt, model))
        except Exception as e:  # one bad part shouldn't lose the others
            errors.append(f"part {k + 1}: {str(e)[:120]}")
    where = f", read in {parts} parts" if parts > 1 else ""
    if cands:
        clips = _validate(cands, vod["duration"], min_len, max_len, n, min_score)
        if clips:
            return clips, f"claude ({len(cands)} candidates{where}, kept score >= {min_score:g})"
        return [], (f"claude found no moment scoring >= {min_score:g}{where} "
                    f"(best {max(float(c.get('score') or 0) for c in cands):g})")
    reason = "; ".join(errors) or "Claude returned no usable clips"
    return _validate(fallback(peaks, n), vod["duration"], min_len, max_len, n), f"signals only ({reason})"


REFINE = """You are the final editor for vertical clips (YouTube Shorts / Reels / X) cut from a stream by
{creators}. Below are {k} candidate clips. For each one you get the exact words heard (seconds from the
start of that candidate's footage) and frame images you MUST open with the Read tool before judging,
so you know what is actually on screen. Frames are denser around the loudest moment.

Candidates are either reaction moments (fails, clutches, screams, laughs) or talking moments (hot takes,
advice, rants, stories, roasts, quotable lines). Talking moments are judged on the words: is the take
bold, clear and complete? Is the advice concrete? Does the story pay off? A quiet clip can be great.

WHO IS SPEAKING: the words are everything heard on stream. Check the frames for a dialogue box,
subtitles, an NPC, a chat overlay or a donation alert, and the words for scripted or theatrical lines
(quest, boss or item names, "says here...", "X donated"). If the key line is the streamer reading game
dialogue, chat, a donation or a superchat, or another person or a game character talking, the moment can
still be great (a savage NPC line or a rude superchat plus the streamer's reaction), but credit it to its
real source. Never turn read-aloud text into the streamer's own opinion, trash talk or hot take.

For every candidate decide:
- Is there ONE clear arc: hook in the first 1-2 seconds -> build -> payoff? Trim "start"/"end" (seconds
  within that candidate's footage) to the tightest version of that arc. Length follows the moment, as
  long as it needs to feel complete and no longer (15-{max_len} s): a quick reaction is usually 15-35 s,
  a play or joke with setup 30-60 s, a story, rant or long fight longer only when every second earns its
  place. No dead air at the start. For a hot take, start on the bold claim and end once it is fully
  argued. If there is no real arc, set "keep": false.
- Never end in the middle of a sentence, an action or a reaction: let the laugh/scream/punchline
  finish, then end 0.5-1 s later. The footage runs well past the first-pass idea on purpose, so extend
  "end" when the moment continues. Ending too early is worse than ending 2 s late.
- Never end on a new hook you don't pay off. If the last seconds open something new (a big number like
  "25 billion", a question, "here's the crazy part", someone starting a new point), the viewer is left
  wanting an answer the clip never gives. Either end BEFORE that line, or extend the clip until it is
  answered. Read the words after your chosen end to check.
- "score" 1-10: would a stranger stop scrolling and watch to the end? Be strict and compare the
  candidates with each other; 7+ only if you would bet on it; 5-6 = clearly interesting but not a sure
  hit; 1-4 = filler. Score the moment itself, not how famous the streamer is.
- "type": one of "reaction", "funny", "hot_take", "advice", "story", "rant", "skill".
- "speaker": who says the key line: "streamer", "game", "chat" (chat/donation/superchat) or "other".
- "hook": title shown on screen for the whole clip, max 7 words (reactions: curiosity gap, no spoilers
  of the payoff; talking moments: the take itself, sharpened). No emojis, no hashtags. The first-pass
  idea is only a guess: if what really happens is different, write a new hook that fits the clip
  better, never keep a wrong one. Every fact in it (objects, numbers, names, actions, who said it) must
  be exactly what is said or shown: if she says "heat-seeking binoculars", never write "drone".
- "hook_evidence": proof for every fact in the hook: the exact words quoted from WORDS with their time
  ([12.5s] "..."), and/or "frame at Xs: <what is visible>". If you can't prove a detail, change the hook
  to something you can prove (more general, but still punchy) and quote that proof.
- When a gameplay moment and a talking moment are about equally good, score the gameplay one higher:
  the channel is gaming-first.
- "caption": 1-2 short sentences that match exactly what is said and shown in THIS clip, naming the
  creator(s). May use 1 emoji. No hashtags. For hot takes, end with a short question for the comments.
  Same proof rule as the hook: nothing in it that the words or frames don't show.
- "why": one short sentence.
- "spelling": the words are from speech recognition, which mishears names. Names of games, items,
  characters, creatures, places and people can be checked against on-screen text in the frames, the
  stream title and the viewer clip titles given with each candidate (e.g. heard "crocodile" but the game
  shows "Crocodon"). Return the corrections as {{"heard words": "correct spelling"}} (empty when none),
  and use the correct spelling in the hook and caption too. Only fix what you can see proof of.
Never invent things that are not in the words or frames. Follow the campaign rules: {rules}

Reply with ONLY a JSON object:
{{"clips": [{{"id": 1, "keep": true, "type": "", "speaker": "", "score": 0, "start": 0, "end": 0, "hook": "", "hook_evidence": "", "caption": "", "why": "", "spelling": {{}}}}]}}

STREAM: {stream}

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


def fix_spelling(words: list[dict], fixes: dict[str, str]) -> list[dict]:
    """Apply {"heard words": "Correct"} to subtitle words. A multi-word "heard" ("croco dawn") is
    merged into one word that spans their times; punctuation stuck to the last word is kept."""
    if not fixes:
        return words
    out, i = [], 0
    rules = sorted(((_norm(k), v) for k, v in fixes.items()), key=lambda r: -len(r[0]))
    while i < len(words):
        for heard, right in rules:
            n = len(heard)
            if n and [t for w in words[i:i + n] for t in _norm(w["word"])] == heard:
                tail = re.search(r"[.,!?…]+$", words[i + n - 1]["word"])
                out.append({**words[i], "end": words[i + n - 1]["end"],
                            "word": right + (tail.group(0) if tail else "")})
                i += n
                break
        else:
            out.append(words[i])
            i += 1
    return out


def _norm(t: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", t.lower())


def _quotes_found(evidence: str, words: list[dict]) -> bool:
    """False when the evidence quotes words that weren't said in the clip. Each quote of 2+ words must
    mostly appear in the clip's words (Whisper and Claude may differ a little). Frame-only evidence has
    nothing to check here, so it passes."""
    said = " " + " ".join(_norm(" ".join(w["word"] for w in words))) + " "
    for q in re.findall(r'["\u201c]([^"\u201d]{3,})["\u201d]', evidence):
        toks = _norm(q)
        if len(toks) < 2 or f" {' '.join(toks)} " in said:
            continue
        if sum(1 for t in toks if f" {t} " in said) / len(toks) < 0.7:
            return False
    return True


def refine(cands: list[dict], workdir, creators: str, rules: str, model: str, min_score: float,
           n: int, maybe_score: float | None = None, max_maybe: int = 0,
           max_len: int = 90, stream: str = "") -> tuple[list[dict], str]:
    """Second pass with real footage. Each cand: id, words (relative), frames [(path, t)], length,
    and the first-pass hook/caption/score. Returns the kept clips with relative start/end.

    Clips scoring >= min_score are ready to post. If there are fewer than n of those, up to
    max_maybe clips scoring >= maybe_score are added with "maybe": True for the user to judge."""
    floor = min_score if maybe_score is None else min(min_score, maybe_score)
    blocks = []
    for c in cands:
        fr = "\n".join(f"  frame at {t:4.1f}s: {p.relative_to(workdir).as_posix()}"
                       for p, t in c["frames"])
        near = "".join(f"\n  {t:5.1f}s: {title}" for t, title in c.get("viewer_titles", []))
        blocks.append(f"### Candidate {c['id']} (footage length {c['length']:.0f}s; first-pass idea: "
                      f"\"{c.get('hook', '')}\" - {c.get('why', '')})\nFRAMES:\n{fr}\n"
                      + (f"VIEWER CLIP TITLES NEAR HERE (time in this footage: title):{near}\n" if near else "")
                      + f"WORDS:\n{_words_text(c['words'])}")
    prompt = REFINE.format(creators=creators or "the streamer", k=len(cands), max_len=max_len,
                           rules=(rules or "(none)")[:1500], blocks="\n\n".join(blocks),
                           stream=stream or "(unknown)")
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
        if score < floor or e - s < 12:
            continue
        hook, ev = str(r.get("hook", ""))[:60], str(r.get("hook_evidence", ""))[:400]
        proven = _quotes_found(ev, c["words"])
        fixes = r.get("spelling") if isinstance(r.get("spelling"), dict) else {}
        fixes = {str(k).strip(): str(v).strip() for k, v in fixes.items()
                 if str(k).strip() and str(v).strip() and len(str(k)) <= 40 and len(str(v)) <= 40}
        kept.append({**c, "rel_start": s, "rel_end": e, "score": score, "spelling": fixes,
                     "maybe": score < min_score or not proven,
                     "type": str(r.get("type") or c.get("type") or "")[:20],
                     "speaker": str(r.get("speaker") or c.get("speaker") or "")[:20],
                     "hook": hook, "hook_evidence": ev, "caption": str(r.get("caption", ""))[:300],
                     "why": str(r.get("why", ""))[:200] + ("" if proven else
                            " (the title's quoted proof isn't in what was said: check the title)")})
    kept.sort(key=lambda c: c["score"], reverse=True)
    ready = [c for c in kept if not c["maybe"]][:n]
    maybes = [c for c in kept if c["maybe"]][:max(0, min(max_maybe, n - len(ready)))]
    note = f"refined with frames: {len(ready)} ready" + (f" + {len(maybes)} maybe" if maybes else "")
    return ready + maybes, f"{note} (of {len(cands)})"
