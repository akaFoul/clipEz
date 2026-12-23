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
import time

from .tools import hms

# Title patterns that stop the scroll. Each must still be true to the clip (no invented facts).
HOOK_RULES = """  - curiosity gap, no spoiler of the payoff: "He did NOT expect this", "Wait for her reaction"
  - shocked reaction: "Chat couldn't believe what she said"
  - the hot take itself, sharpened: "Most streamers quit for this reason"
  - mistake / warning: "Never trust this NPC"
  - challenge or question to the viewer: "Would you have made this jump?"
  - before / after or stakes: "One HP left and he does THIS"
  Banned (bland, gets scrolled past): "Funny moment", "Crazy moment", "Insane clip", "You won't believe",
  "Epic", "Hilarious", "Must watch", the streamer's name alone, a plain description of the game."""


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
- "start", "end": the time in the VOD as "h:mm:ss", taken from the transcript's own line times (add a few
  seconds when the moment starts or ends inside a line). Never convert them to plain seconds.
- "type": one of "reaction", "funny", "hot_take", "advice", "story", "rant", "skill".
- "speaker": who says the key line: "streamer", "game" (dialogue/NPC/subtitles read or played),
  "chat" (chat, donation or superchat), or "other" (a guest, teammate, friend).
- "score": 1-10, would a stranger scrolling Shorts stop and watch this to the end? 7+ only for
  moments you would bet on; 5-6 = clearly interesting but not a sure hit; 1-4 = filler. Small or new
  streamers have quieter streams: score the moment itself, not how big the streamer is.
- "hook": title shown on screen, max 7 words, about what THIS clip shows, built on one of these patterns:
{hook_rules}
  Lines the streamer didn't write are credited to their source ("The game just roasted her", "Chat said
  WHAT?"). Only claim what the transcript shows; numbers only if they are said. No hashtags, no emojis.
- "caption": post caption, 1-2 short sentences, must name the creator(s), may use 1 emoji, no hashtags.
  For hot takes, end with a short question that invites people to argue in the comments.
- "why": one short sentence.

Reply with ONLY a JSON object, best first:
{{"clips": [{{"start": "0:00:00", "end": "0:00:00", "type": "", "speaker": "", "score": 0, "hook": "", "caption": "", "why": ""}}]}}

CAMPAIGN: {campaign}
CREATOR(S): {creators}
CAMPAIGN RULES (excerpt):
{rules}

VOD: "{title}" by {uploader}, {duration}
{strategy}{direction}
HYPE SIGNALS (time, combined z-score, loudness z, chat z, most-replayed z, viewer-clips z, motion z,
agree; TOP = one of the 3 biggest peaks). Chat z is how hard chat reacted (each chatter counted once
every few seconds, so spam doesn't count): a high chat z with low loudness is often a quiet streamer
making a great play. Most-replayed z is from YouTube viewers rewatching that part, and viewer-clips z is
where Twitch viewers made their own clips: both are very strong evidence. Motion z is on-screen action
(scene changes, death/kill screens, sudden movement): a gameplay hint, weak on its own. "agree" is how
many signals fired together around that second: 3+ is a real moment far more often than 1 (loud alone
can be music or an ad).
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


class NoClaude(RuntimeError):
    """Claude can't be asked at all: stop instead of sending unchecked clips."""


class ClaudeLimit(NoClaude):
    """The Claude plan's usage limit is reached. The text says when it resets."""


wait_until = 0.0  # time.time() until which a question may wait for that reset (the daily run sets it)


def _claude(prompt: str, model: str, cwd: str | None = None, read_files: bool = False) -> str:
    exe = shutil.which("claude")
    if not exe:
        raise RuntimeError("claude CLI not installed")
    if not available():
        raise RuntimeError("no CLAUDE_CODE_OAUTH_TOKEN")
    cmd = [exe, "-p", "--output-format", "json", "--model", model]
    # Reading images needs the Read tool and a turn per file; nothing else is allowed.
    cmd += ["--allowedTools", "Read", "--max-turns", "60"] if read_files else ["--max-turns", "1"]
    patience, env = max(wait_until - time.time(), 0), dict(os.environ)
    if patience:  # Claude Code then waits for the reset by itself, unless the reset is further away than this
        env["CLAUDE_CODE_RETRY_WATCHDOG"] = "1"
        env["CLAUDE_CODE_RETRY_WATCHDOG_MAX_USAGE_LIMIT_WAIT_MS"] = str(int(patience * 1000))
    p = subprocess.run(cmd, input=prompt, capture_output=True, text=True, encoding="utf-8",
                       timeout=1500 + patience, cwd=cwd, env=env)
    try:
        answer = json.loads(p.stdout)
    except ValueError:
        answer = None
    if not isinstance(answer, dict):
        answer = {}
    if p.returncode == 0 and answer and not answer.get("is_error"):
        return answer.get("result", "")
    # The reason stands in the answer, not in stderr.
    said = " ".join(str(answer.get("result") or p.stderr or p.stdout).split())[-300:]
    if re.search(r"hit your .*limit|limit reached", said, re.I):
        raise ClaudeLimit(said)
    raise RuntimeError(f"claude exited {p.returncode}: {said or 'it gave no reason'}")


def _parse(text: str) -> list[dict]:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON in Claude reply")
    return json.loads(m.group(0)).get("clips", [])


def _seconds(v) -> float:
    """"1:02:03", "62:03" or 3723 -> seconds."""
    out = 0.0
    for part in str(v).strip().split(":"):
        out = out * 60 + float(part)
    return out


def _validate(clips: list[dict], duration: float, min_len: int, max_len: int, n: int,
              min_score: float | None = None) -> list[dict]:
    out: list[dict] = []
    if min_score is not None:
        clips = sorted((c for c in clips if float(c.get("score") or 0) >= min_score),
                       key=lambda c: float(c.get("score") or 0), reverse=True)
    for c in clips:
        try:
            s, e = _seconds(c["start"]), _seconds(c["end"])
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


GAMING_ONLY = """
GAMEPLAY ONLY: our channel posts only gameplay clips, so every candidate must be a moment while the
streamer is PLAYING a game: a play, a fail, a clutch, a funny game event, rage or a reaction to
something in the game, or a line said while playing. Skip just-chatting, talking to the camera between
games, reading chat or watching videos, however good the talk is. The transcript you get may already
leave out parts that are not gameplay.
"""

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


def direction_text(direction: str) -> str:
    """The user's own instructions for this run, which outrank the default rules."""
    d = (direction or "").strip()
    if not d:
        return ""
    return (f"\nEDITOR'S DIRECTION FOR THIS RUN (from the channel owner; it OUTRANKS the default rules above, "
            f"except the proof rules: still never invent anything). An exact time range given here is used "
            f"as asked:\n{d[:800]}\n")


def choose(*, segs, peaks, vod, campaign, rules_text, creators, n, min_len, max_len, model,
           loud_z=None, min_score: float = 7, strategy_text: str = "",
           audience: dict | None = None, direction: str = "", gaming_only: bool = False) -> tuple[list[dict], str]:
    """Ask Claude for the best moments. A long stream (6+ hours) is too big to read at once, so it is
    split into equal time parts; each part is read on its own and the best moments of all parts win."""
    if gaming_only:
        strategy_text += GAMING_ONLY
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
                        f"  {p.get('motion_z')}  {p.get('agree', '')}{'  TOP' if p['t'] in top else ''}"
                        for p in part_peaks) or "(none)"
        note = (f"\nPART {k + 1} OF {parts}: this stream is long, so you only get {hms(a)}-{hms(b)}. "
                "Find the best moments in this part.\n") if parts > 1 else ""
        prompt = PROMPT.format(k=max(12, n * 4) if parts == 1 else max(8, n * 3), min_len=min_len, max_len=max_len,
                               hook_rules=HOOK_RULES,
                               campaign=campaign or "(none)", creators=creators or vod.get("uploader", ""),
                               rules=(rules_text or "(none)")[:6000], title=vod["title"], uploader=vod["uploader"],
                               duration=hms(vod["duration"]), strategy=strategy_text + note, signals=sig,
                               direction=direction_text(direction),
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
so you know what is actually on screen. Frames are denser around the loudest moment and the streamer's
biggest facial reaction. Each word in WORDS is written as number|word. FACECAM lines (when given) say
where a face-emotion model saw the streamer laugh, look shocked or rage: a hint, check it in the frames.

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
- "start_word" / "end_word": the numbers of the first and last word that belong in the clip. The cut is
  made on these words (they never get chopped mid-word), so get them exactly right; "start"/"end" seconds
  only add a short silent lead-in (the play before the first word, at most 5 s) or tail (a laugh or
  reaction after the last word, at most 2 s). For a moment with no speech at all, leave them null and use the seconds.
- End on the payoff: let the laugh/scream/punchline land, then end 0.5-1 s later. Never in the middle
  of a sentence, an action or a reaction. The footage runs past the first-pass idea so you can extend
  "end" when the moment truly continues, but don't drift: once the payoff has landed, every extra second
  of chat-reading, "anyway", "okay so", a sigh or the next topic makes people swipe away before the end
  (which hurts the video). The best ending is the strongest line or reaction, not the calm after it.
- Never end on a new hook you don't pay off. If the last seconds open something new (a big number like
  "25 billion", a question, "here's the crazy part", someone starting a new point), the viewer is left
  wanting an answer the clip never gives. Either end BEFORE that line, or extend the clip until it is
  answered. Read the words after your chosen end to check.
- "score" 1-10: would a stranger stop scrolling and watch to the end? Be strict and compare the
  candidates with each other; 7+ only if you would bet on it; 5-6 = clearly interesting but not a sure
  hit; 1-4 = filler. Score the moment itself, not how famous the streamer is.
- "type": one of "reaction", "funny", "hot_take", "advice", "story", "rant", "skill".
- "speaker": who says the key line: "streamer", "game", "chat" (chat/donation/superchat) or "other".
- "hook": title shown on screen for the first seconds, max 7 words. No emojis, no hashtags. The
  first-pass idea is only a guess: if what really happens is different, write a new hook that fits the
  clip better, never keep a wrong one. Every fact in it (objects, numbers, names, actions, who said it)
  must be exactly what is said or shown: if she says "heat-seeking binoculars", never write "drone".
  Any number in the hook must be said in the clip. Build it on ONE of these proven patterns:
{hook_rules}
- "punch_words": 2-5 words or short phrases SAID in the clip (exactly as in WORDS) that carry the
  moment: the punchline, the shocking number, the insult, the name of the thing that goes wrong. They
  are highlighted in the subtitles, so pick words that land, never filler ("like", "the", "so").
- "payoff": true only if the clip contains its payoff (the joke lands, the play resolves, the take is
  fully stated). "needs_context": true if a stranger needs something said before the clip starts to
  understand it (who "he" is, what "that" was). Be strict: a clip with no payoff or that needs context
  should usually be trimmed differently or dropped.
- "hook_evidence": proof for every fact in the hook: the exact words quoted from WORDS with their time
  ([12.5s] "..."), and/or "frame at Xs: <what is visible>". If you can't prove a detail, change the hook
  to something you can prove (more general, but still punchy) and quote that proof.
- "gameplay": true only if a video game is being PLAYED on screen for most of the clip and the moment is
  about the game or the streamer's reaction while playing (a play, a fail, a funny game event, rage,
  a clutch). False for just chatting, talking to the camera, reading chat, menus/lobbies or watching
  something.{gaming_rule}
- "caption": 1-2 short sentences that match exactly what is said and shown in THIS clip, naming the
  creator(s). May use 1 emoji. No hashtags. For hot takes, end with a short question for the comments.
  Same proof rule as the hook: nothing in it that the words or frames don't show. This is the Instagram
  caption.
- "yt_title": the YouTube Shorts title, 40-60 characters (it gets cut off on phones after that): the hook
  idea plus the creator's name, searchable words (game name) when they fit. No hashtags (added later).
- "x_text": the post for X, at most 200 characters, punchy, names the creator, may use 1 emoji, no hashtags.
- "alt_hooks": 2 more on-screen titles for this clip, each on a DIFFERENT pattern from the list than
  "hook" (for posting the same clip with another title elsewhere). Same proof rule; numbers only if said.
- "why": one short sentence.
- "spelling": the words are from speech recognition, which mishears names. Names of games, items,
  characters, creatures, places and people can be checked against on-screen text in the frames, the
  stream title and the viewer clip titles given with each candidate (e.g. heard "crocodile" but the game
  shows "Crocodon"). Return the corrections as {{"heard words": "correct spelling"}} (empty when none),
  and use the correct spelling in the hook and caption too. Only fix what you can see proof of.
Never invent things that are not in the words or frames. Follow the campaign rules: {rules}
{direction}
Reply with ONLY a JSON object:
{{"clips": [{{"id": 1, "keep": true, "gameplay": true, "type": "", "speaker": "", "score": 0, "start_word": 0, "end_word": 0, "start": 0, "end": 0, "hook": "", "hook_evidence": "", "alt_hooks": [], "punch_words": [], "payoff": true, "needs_context": false, "caption": "", "yt_title": "", "x_text": "", "why": "", "spelling": {{}}}}]}}

STREAM: {stream}

CANDIDATES:
{blocks}
"""


def _words_text(words: list[dict], numbered: bool = False) -> str:
    """Words in ~2.5 s lines with their start time; numbered: each word as index|word."""
    lines, cur, t0 = [], [], None
    for k, w in enumerate(words):
        if t0 is None:
            t0 = w["start"]
        cur.append(f"{k}|{w['word']}" if numbered else w["word"])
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
           max_len: int = 90, stream: str = "", rerank_model: str = "",
           direction: str = "", gaming_only: bool = False) -> tuple[list[dict], str]:
    """Second pass with real footage. Each cand: id, words (relative), frames [(path, t)], length,
    and the first-pass hook/caption/score. Returns the kept clips with relative start/end, ordered
    by a head-to-head ranking when `rerank_model` is given.

    Clips scoring >= min_score are ready to post. If there are fewer than n of those, up to
    max_maybe clips scoring >= maybe_score are added with "maybe": True for the user to judge."""
    floor = min_score if maybe_score is None else min(min_score, maybe_score)
    blocks = []
    for c in cands:
        fr = "\n".join(f"  frame at {t:4.1f}s: {p.relative_to(workdir).as_posix()}"
                       for p, t in c["frames"])
        near = "".join(f"\n  {t:5.1f}s: {title}" for t, title in c.get("viewer_titles", []))
        faces = "; ".join(f"{r['label']} at {r['t']:.1f}s" for r in c.get("reactions") or [])
        blocks.append(f"### Candidate {c['id']} (footage length {c['length']:.0f}s; first-pass idea: "
                      f"\"{c.get('hook', '')}\" - {c.get('why', '')})\nFRAMES:\n{fr}\n"
                      + (f"FACECAM: {faces}\n" if faces else "")
                      + (f"VIEWER CLIP TITLES NEAR HERE (time in this footage: title):{near}\n" if near else "")
                      + f"WORDS:\n{_words_text(c['words'], numbered=True)}")
    prompt = REFINE.format(creators=creators or "the streamer", k=len(cands), max_len=max_len, hook_rules=HOOK_RULES,
                           rules=(rules or "(none)")[:1500], blocks="\n\n".join(blocks),
                           stream=stream or "(unknown)", direction=direction_text(direction),
                           gaming_rule=(" Our channel posts ONLY gameplay clips: a clip with \"gameplay\": false "
                                        "is dropped, so look at the frames carefully." if gaming_only else
                                        " When a gameplay moment and a talking moment are about equally good, "
                                        "score the gameplay one higher: the channel is gaming-first."))
    out = _parse(_claude(prompt, model, cwd=str(workdir), read_files=True))
    by_id = {c["id"]: c for c in cands}
    kept = []
    dropped_talk = 0
    for r in out:
        c = by_id.get(r.get("id"))
        if not c or not r.get("keep", True):
            continue
        if gaming_only and r.get("gameplay") is False:
            dropped_talk += 1
            continue
        try:
            score = float(r.get("score") or 0)
            # Missing seconds are fine when word numbers are given: the words then decide alone.
            s = float(r["start"]) if r.get("start") is not None else float("inf")
            e = float(r["end"]) if r.get("end") is not None else float("-inf")
        except (TypeError, ValueError):
            continue
        s, e = word_bounds(c["words"], r.get("start_word"), r.get("end_word"), s, e)
        if s == float("inf") or e == float("-inf"):
            continue  # neither words nor seconds given for one end
        s, e = max(0.0, s), min(c["length"], e)
        if score < floor or e - s < 8:
            continue
        hook, ev = str(r.get("hook", ""))[:60], str(r.get("hook_evidence", ""))[:400]
        in_clip = [w for w in c["words"] if w["end"] > s and w["start"] < e + 2]
        fixes = r.get("spelling") if isinstance(r.get("spelling"), dict) else {}
        alts = [str(h)[:60] for h in (r.get("alt_hooks") if isinstance(r.get("alt_hooks"), list) else [])
                if str(h).strip() and _numbers_said(str(h), fix_spelling(in_clip, fixes))][:2]
        fixes = {str(k).strip(): str(v).strip() for k, v in fixes.items()
                 if str(k).strip() and str(v).strip() and len(str(k)) <= 40 and len(str(v)) <= 40}
        # Checks that make a clip "maybe" (the user decides), each with the reason shown in Telegram.
        problems = []
        if not _quotes_found(ev, c["words"]):
            problems.append("the title's quoted proof isn't in what was said: check the title")
        if not _numbers_said(hook, fix_spelling(in_clip, fixes)):
            problems.append("a number in the title isn't said in the clip")
        if r.get("payoff") is False:
            problems.append("the payoff may be missing")
        if r.get("needs_context") is True:
            problems.append("may need context from before the clip")
        kept.append({**c, "rel_start": s, "rel_end": e, "score": score, "spelling": fixes,
                     "maybe": score < min_score or bool(problems),
                     "type": str(r.get("type") or c.get("type") or "")[:20],
                     "speaker": str(r.get("speaker") or c.get("speaker") or "")[:20],
                     "hook": hook, "hook_evidence": ev, "caption": str(r.get("caption", ""))[:300],
                     "alt_hooks": alts, "yt_title": str(r.get("yt_title") or "")[:100],
                     "x_text": str(r.get("x_text") or "")[:240],
                     "punch": punch_words(r.get("punch_words"), fix_spelling(in_clip, fixes)),
                     "why": str(r.get("why", ""))[:200] + "".join(f" ({p})" for p in problems)})
    kept.sort(key=lambda c: c["score"], reverse=True)
    ranked = ""
    if rerank_model and len(kept) >= 2:
        kept, ranked = rerank(kept, creators, rerank_model)
    ready = [c for c in kept if not c["maybe"]][:n]
    maybes = [c for c in kept if c["maybe"]][:max(0, min(max_maybe, n - len(ready)))]
    note = (f"refined with frames: {len(ready)} ready" + (f" + {len(maybes)} maybe" if maybes else "")
            + (f", {dropped_talk} dropped as not gameplay" if dropped_talk else ""))
    return ready + maybes, f"{note} (of {len(cands)}){'; ' + ranked if ranked else ''}"


def word_bounds(words: list[dict], start_word, end_word, start: float, end: float,
                most: float = 5.0, most_tail: float = 2.0) -> tuple[float, float]:
    """Clip start/end from Claude's word numbers (models copy numbers well and do arithmetic badly, so
    the words decide the cut). Its seconds may only add a silent lead-in of up to `most` s and a tail
    of up to `most_tail` s (long tails made clips feel unfinished); a second that would cut into the
    first/last word is ignored."""
    def idx(v):
        try:
            k = int(v)
        except (TypeError, ValueError):
            return None
        return k if 0 <= k < len(words) else None
    i, j = idx(start_word), idx(end_word)
    if i is not None and j is not None and j < i:
        i, j = j, i
    if i is not None:
        ws = words[i]["start"] - 0.25
        start = ws if start > ws else max(start, ws - most)
    if j is not None:
        we = words[j]["end"] + 0.4
        end = we if end < we else min(end, we + most_tail)
    return start, end


GAMEPLAY_CHECK = """Below are {k} small frames sampled across a livestream (time in the stream: file). Open every
file with the Read tool. For each, decide whether a video game is being PLAYED on screen right then:
the game world, a HUD, a character the streamer controls, a match in progress. Not gameplay: just
chatting at the camera, a game menu, lobby or loading screen, a desktop, a video or website being
watched, a "be right back" or starting screen, IRL footage.

Reply with ONLY a JSON object: {{"frames": [{{"t": seconds, "gameplay": true, "game": "name or empty"}}]}}

{files}
"""


def gameplay_check(frames: list[tuple], workdir, model: str) -> list[dict]:
    """[(path, t)] -> [{"t", "gameplay", "game"}]: which sampled moments of the stream show a game being
    played. Empty when Claude isn't available or the answer can't be read."""
    if not frames or not available():
        return []
    files = "\n".join(f"  {hms(t)} ({t:.0f} s): {p.relative_to(workdir).as_posix()}" for p, t in frames)
    try:
        text = _claude(GAMEPLAY_CHECK.format(k=len(frames), files=files), model, cwd=str(workdir), read_files=True)
        m = re.search(r"\{.*\}", text, re.S)
        rows = json.loads(m.group(0)).get("frames", []) if m else []
    except Exception:
        return []
    times = [t for _, t in frames]
    out = []
    for r in rows:
        try:
            t = float(r.get("t"))
        except (TypeError, ValueError):
            continue
        t = min(times, key=lambda x: abs(x - t))  # snap to a frame we actually sent
        out.append({"t": t, "gameplay": bool(r.get("gameplay")), "game": str(r.get("game") or "")[:40]})
    return out


CHECKLIST = """Below are the rules of a paid clipping campaign. The clipper posts its clips on our gaming clip
channel "{channel}" (YouTube Shorts, Instagram Reels, X). Pull out what a clipper must DO or AVOID to get
paid, as a short checklist in plain English, most important first, max 10 lines, each under 120
characters. Include: account requirements (dedicated/new account, follower minimums, username, niche),
what footage and which parts may be used, what must be on screen or in the caption (names, tags,
hashtags), audience/region rules, deadlines (e.g. submit within X minutes), and anything that gets
clips rejected or accounts banned. Skip generic payout explanations. Never add rules that are not there.

Reply with ONLY a JSON object: {{"checklist": ["...", "..."], "account_warning": "one line if our channel
may not qualify (e.g. they want a dedicated account), else empty"}}

RULES:
{rules}
"""


def checklist(rules: str, model: str, channel: str) -> dict:
    """{"checklist": [...], "account_warning": str} for a campaign's rules; {} if unavailable."""
    if not (rules or "").strip() or not available():
        return {}
    try:
        text = _claude(CHECKLIST.format(rules=rules[:15000], channel=channel), model)
        m = re.search(r"\{.*\}", text, re.S)
        d = json.loads(m.group(0)) if m else {}
    except Exception:
        return {}
    items = [str(x)[:160] for x in d.get("checklist") or [] if str(x).strip()][:10]
    return {"checklist": items, "account_warning": str(d.get("account_warning") or "")[:200]} if items else {}


RERANK = """You pick which vertical clips (YouTube Shorts / Reels / X) to post from a stream by {creators}.
Our channel is gaming-first and the audience is English-speaking strangers who have never seen this
streamer. Compare ALL the clips below with each other and rank every one, best first: which would a
stranger scrolling Shorts most likely stop for, watch to the end and share? Judge the moment itself,
how fast it hooks, whether it pays off, and whether it makes sense with zero context. The order the
clips are listed in means nothing. When two are equally good, the gameplay moment goes first.

Reply with ONLY a JSON object: {{"order": [ids, best first], "why": "one short sentence on the top pick"}}

{blocks}
"""


def rerank(clips: list[dict], creators: str, model: str) -> tuple[list[dict], str]:
    """Head-to-head ranking: Claude sees all finalists together and orders them, twice, the second
    time listed in reverse (to cancel its bias toward what it read first). Final order blends the
    per-clip score order (60%) and the average head-to-head place (40%)."""
    def block(c):
        s, e = c["rel_start"], c["rel_end"]
        words = [{**w, "start": w["start"] - s, "end": w["end"] - s} for w in c["words"]
                 if w["end"] > s and w["start"] < e]
        return (f"### Clip {c['id']} ({e - s:.0f} s, {c.get('type') or '?'}, key line from "
                f"{c.get('speaker') or '?'}; title: \"{c.get('hook', '')}\")\n{_words_text(words)}")

    places: dict = {c["id"]: [] for c in clips}
    for seq in (clips, clips[::-1]):
        try:
            text = _claude(RERANK.format(creators=creators or "the streamer",
                                         blocks="\n\n".join(block(c) for c in seq)), model)
            m = re.search(r"\{.*\}", text, re.S)
            order = [int(x) for x in json.loads(m.group(0)).get("order", [])] if m else []
        except Exception:  # ranking is a bonus: never lose the clips over it
            continue
        pos = {cid: i for i, cid in enumerate(dict.fromkeys(x for x in order if x in places))}
        for cid in places:
            places[cid].append(pos.get(cid, len(clips)))
    if not any(places.values()):
        return clips, "head-to-head ranking failed"
    by_score = {c["id"]: i for i, c in enumerate(clips)}  # clips arrive sorted by score
    final = {cid: 0.6 * by_score[cid] + 0.4 * sum(p) / len(p) for cid, p in places.items() if p}
    out = sorted(clips, key=lambda c: (final.get(c["id"], by_score[c["id"]]), by_score[c["id"]]))
    for c in out:
        c["h2h"] = places[c["id"]]
    return out, f"ranked head-to-head ({len(next(iter(places.values())))} passes)"


_NUM_WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen twenty".split())}
_NUM_WORDS.update({w: 10 * i for i, w in enumerate("thirty forty fifty sixty seventy eighty ninety".split(), 3)})
_SCALE = {"hundred": 100, "thousand": 1e3, "grand": 1e3, "million": 1e6, "mil": 1e6, "billion": 1e9,
          "trillion": 1e12}
_SUFFIX = {"": 1, "k": 1e3, "m": 1e6, "b": 1e9, "bn": 1e9}


def _values(text: str) -> set[float]:
    """Numbers in a text, as values: "25 billion", "25B", "twenty five", "10k", "10,000"."""
    vals: set[float] = set()
    cur = None
    for t in re.findall(r"\d[\d,]*(?:\.\d+)?(?:bn|[kmb])?\b|[a-z]+", text.lower()):
        m = re.fullmatch(r"(\d[\d,]*(?:\.\d+)?)(bn|[kmb])?", t)
        if m:
            if cur is not None:
                vals.add(cur)
            try:
                cur = float(m.group(1).replace(",", "")) * _SUFFIX[m.group(2) or ""]
            except ValueError:
                cur = None
        elif t in _NUM_WORDS:
            n = _NUM_WORDS[t]
            if cur is not None and cur >= 20 and cur % 10 == 0 and cur < 100 and n < 10:
                cur += n  # "twenty five"
            else:
                if cur is not None:
                    vals.add(cur)
                cur = float(n)
        elif t in _SCALE and cur is not None:
            vals.add(cur)  # "25 billion" also counts as 25
            cur *= _SCALE[t]
        elif cur is not None:
            vals.add(cur)
            cur = None
    if cur is not None:
        vals.add(cur)
    return vals


def _numbers_said(hook: str, words: list[dict]) -> bool:
    """False when the title has a number that isn't said in the clip (a classic invented detail).
    "One" is skipped: it's mostly a word ("this one"), not a claim."""
    wanted = {v for v in _values(re.sub(r"\bone\b", "", hook.lower())) if v != 1}
    if not wanted:
        return True
    said = _values(" ".join(w["word"] for w in words))
    return all(any(abs(v - s) <= 0.01 * max(v, 1) for s in said) for v in wanted)


_FILLER = set("a an the and but so or to of in on it is was i you he she we they like just um uh "
               "yeah ok okay oh this that my your".split())


def punch_words(raw, words: list[dict], most: int = 5) -> list[str]:
    """Claude's punch words, kept only if they are really said in the clip (normalized tokens)."""
    said = " " + " ".join(t for w in words for t in _norm(w["word"])) + " "
    out = []
    for p in raw if isinstance(raw, list) else []:
        toks = _norm(str(p))
        if len(toks) == 1 and toks[0] in _FILLER:
            continue
        if toks and len(toks) <= 4 and f" {' '.join(toks)} " in said and " ".join(toks) not in out:
            out.append(" ".join(toks))
    return out[:most]
