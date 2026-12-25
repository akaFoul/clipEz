"""The editor and the reviewer (both Claude).

edit():   looks at the scenes where a clip already earned money, a story is told that already won, or viewers clipped
          most (pictures + every word), finds the moment in them, cuts it on exact words and titles it the way winning
          clips are. That evidence decides where to look; the editor decides how to cut, and which of the other scenes
          are worth it.
review(): sees each *finished* clip for the first time, like a viewer, and catches mistakes: a title that
          isn't true, a slow start, a late end, a cut-off face. It may ask for one better cut or title. It
          stands in for the check the channel owner did by hand.

Neither is trusted to say what will do well. Tried in December 2026 on streams whose winning moments were
known (1.8M, 1.3M, 76k views): left to its own taste the editor scored them 6 or skipped them, and a strict
reviewer dropped them. From pictures and text you can't hear the voices or feel the timing.
"""
from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np

from . import pick, render
from .tools import ffmpeg, short

SHEET_W = 1568  # widest picture Claude looks at without shrinking it
GRAB_FPS = 5    # frames for the pictures are taken from the video read at this rate
PLATFORMS = {"youtube": "YouTube", "tiktok": "TikTok", "instagram": "Instagram", "x": "X"}

# What the best-paid clips of these campaigns were called (December 2026, with their views).
WINNERS = """  1.8M  Jynxzi gets roasted by his teammate
  1.4M  “Dude who even are you?”
  1.3M  Emiru got visibly embarrassed after accidentally inviting her IRL friend instead of ExtraEmily
  678k  Khanada reported HutchMF for using the Doctor Doom gauntlets
  529k  Bro forgot the rules just after landing
  440k  Kid asked Clix for a PC, got a JBL headset instead
  286k  “i'm gonna beat the bricks off you”
  245k  Emiru's brother wants every VOD of him gone
   98k  Jynxzi got a FULL background check mid-match
   76k  Jason found Thor's hammer but he's NOT worthy
   53k  Emiru asks ExtraEmily what exactly is she viewing
   46k  Nobody sniped you bro
   34k  Bro got way too hyped over an emote"""

EDITOR = """You pick and cut clips from gaming livestreams for YouTube Shorts, Instagram Reels and X. The channel is
paid only when a clip passes 10,000 views, so a clip that is merely fine is worth nothing. Viewers are
English-speaking strangers who are scrolling: they don't know the streamer and give you one second.

Below are {k} SCENES from {what}. For each scene you get:
- a PICTURE: frames in time order, each labelled with its second in that scene. Open every picture with
  the Read tool before you judge anything.
- why it is here. PROVEN: somebody else's clip of this moment already earned money in this campaign, with its
  views and seconds. STORY: other clippers' Shorts telling the same story already passed 10,000 views, with how
  often and what they were called. Or how many people watching live pressed "clip", which seconds they kept, and the
  titles they typed (jokes and guesses, often a good hint at what was funny, not always true). READ: a first reader
  who saw only the words found a moment there; just a hint.
- every word heard, as number|word, with seconds from the start of that scene's footage. Speech recognition
  mishears names and doesn't say who is talking.

WHERE TO CLIP: strangers' views and the live viewers know better than you or anybody reading along. A PROVEN
moment wins again: one minute of a Jynxzi stream gave four different people 1.8 million, 1.4 million, 286,000 and
98,000 views, one of them three days after the first. And in 5 of 7 streams the scene clipped by the most viewers
held a moment that later got 17,000 to 1.3 million views. A STORY that won for others wins about three times as often
as one that was tried without success. Editors who had only the words and stills called the same moments ordinary:
you can't hear the voices or feel the timing. So:
- From every scene marked ★ (PROVEN, a winning STORY, or the most clipped of its stream) return its best moment, even
  if it looks plain to you. Leave a ★ scene out only when it isn't gameplay, isn't allowed, nobody could follow it, or
  the STORY isn't really in it.
- In a PROVEN scene that is the very moment of the winning clip: stay close to its seconds (a slow start or end may
  go). In a STORY scene the clip and its title tell exactly that story, so that a stranger gets it at once.
- Your title must be your own, in other words than theirs.
- From the other scenes return only moments you are sure about.
- At most {n} in all, best first. A scene can hold two separate moments. The seconds most viewers kept are the
  first place to look, but check the whole scene: a moment often starts earlier or pays off later.

WHAT WORKS (measured on the best-paid clips of campaigns like this one):
- One thing happens and anybody gets it: a teammate roasts the streamer, a friend betrays them, a plan falls
  apart in seconds, somebody says something absurd with a straight face, a kid or a random stranger is savage,
  a real scream or a laugh nobody can stop, an unbelievable win or loss, a record or a long streak.
- Something private slips out: an embarrassing mistake, a real friend or family member gets involved, a confession.
- Something new or rare in the game is tried for the first time (an item, a weapon, a skin, a place), and it goes
  wrong or is wilder than expected. Players of that game share these.
- People talking to each other beat one person commentating. A face reacting beats a calm face.
- Short: 10 to 16 seconds is best. Half of the Shorts that long passed 10,000 views, and only a quarter of those over
  20 seconds. Cut down to the one exchange or action the title promises; longer, up to 45, only when nobody would get
  it otherwise. It opens on the line or action that starts the moment, never on silence or on the end of something
  else, and stops right after the laugh, the scream or the last funny line. Every extra second makes people swipe away.
- No homework: if a stranger needs to know what was said before, who "he" is, or how the game works, either
  start earlier so it is clear, or let the title say it, or leave the scene out.
WHAT FAILS: chat inside jokes, greetings, thank-yous for subs, plans and scheduling, reading menus, shop or
patch talk, ordinary kills, "that was crazy" with nothing crazy on screen, a story whose ending is missing,
anything where you can't say in one sentence what happened.

SCORE each pick 1-10 as that stranger:
  9-10  you would send it to a friend right now
  7-8   you would watch to the end and smile, gasp or argue about it
  5-6   only fans of this streamer would care
  1-4   filler
Score only what you see, ★ or not: how many viewers clipped it is added afterwards.

CUTTING: "start_word" and "end_word" are the numbers of the first and last word that belong in the clip;
the cut is made exactly there. "lead": seconds to show before the first word (0 unless something visible has
to be seen first, at most 4). "tail": seconds after the last word for a laugh or a reaction (at most 2, 0.5 is
normal). For a moment without speech leave the word numbers null and give "start" and "end" in seconds.
The first line has to belong to the moment: no leftover talk about something else in front of it.
"cut_silence": true when people are only talking and nothing worth seeing happens while they are quiet; silences
over a second are then shortened. False when something happens on screen in them (a fight, a chase, a stare).

TITLE (on screen for the first {title_s} seconds): say in plain words what happens, so that a stranger wants to see it.
Real winners, with their views:
{winners}
- Under 60 characters, under 45 is better. Sentence case, no emoji, no hashtags.
- Either who + what happens ("QuarterJade gets caught stealing"), or the funniest line, word for word, in
  “curly quotes”. Use the name fans use.
- Give the situation, not the punchline. Never vague: no "wait for it", "he did not expect this", "insane
  moment", "you won't believe".
- It must be true. Read the words again: who did it, to whom, what exactly. A number only if it is said or
  visible.

Also required, or the pick is thrown away:
- "gameplay": a video game is being played on screen for at least half of the clip. Somebody watching a tournament
  counts while it shows the game. These don't: a table of results or statistics, a web page, commentators at their
  desk, a player's camera in full screen, a lobby, just chatting, videos, real-life footage. Our channel posts only
  gaming, and strangers swipe away from a table. Often the same moment can be cut so that the game stays on screen.
- "allowed": it follows the campaign's rules below and is safe for a brand: no hate, no sexual content, no
  mocking of tragedies, nothing that makes the creators look bad as people. Friendly roasting is fine.

CAMPAIGN RULES:
{rules}
{direction}
Reply with ONLY a JSON object:
{{"clips": [{{"scene": 1, "start_word": 0, "end_word": 0, "lead": 0, "tail": 0.5, "start": null, "end": null, "cut_silence": false,
"what": "one sentence: what happens, with who says or does it", "why": "why a stranger watches to the end",
"score": 0, "gameplay": true, "allowed": true, "title": "", "title_2": "a different title for the same clip",
"proof": "the words or the frame that prove the title", "about": "one natural sentence for the post description
that names the creator", "emoji": "the one emoji that fits its feeling, like 😭 😂 😳 💀 😮 🔥 🥹", "game": "name of the
game or empty", "spelling": {{"heard word": "correct spelling"}}}}],
"left_out": "one line: each ★ scene you returned nothing from and why; else the closest miss and why",
"before_posting": "what the rules want the person posting to do by hand, as one plain sentence under 110 characters
(an account to tag, a link to put in, a dedicated account, minimum followers); empty when there is nothing. Leave out
what is taken care of or always true: hashtags, naming the creator, #ad and paid promotion, the submission deadline,
which footage may be used, logos, a gaming account, the audience's countries, length, original editing"}}

{scenes}
"""


def _grab(video: Path, times: list[float], width: int) -> list[tuple[float, np.ndarray]]:
    """The frames at these seconds. Read in one go: jumping to each frame takes about a second."""
    cap = cv2.VideoCapture(str(video))
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    if not w or not h:
        return []
    height = int(h * width / w) // 2 * 2
    p = subprocess.Popen([ffmpeg(), "-v", "error", "-i", str(video), "-an", "-vf", f"fps={GRAB_FPS},scale={width}:{height}",
                          "-pix_fmt", "bgr24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    want, got, k = {int(max(t, 0) * GRAB_FPS) for t in times}, {}, 0
    while k <= max(want):
        buf = p.stdout.read(width * height * 3)
        if len(buf) < width * height * 3:
            break
        if k in want:
            got[k] = np.frombuffer(buf, np.uint8).reshape(height, width, 3)
        k += 1
    p.kill()
    p.stdout.close()
    p.wait()
    return [(t, got[int(max(t, 0) * GRAB_FPS)].copy()) for t in times if int(max(t, 0) * GRAB_FPS) in got]


def sheet(video: Path, times: list[float], out: Path, tiles_wide: int = 4) -> Path | None:
    """Frames of a video in one picture, in time order, each labelled with its second."""
    tiles = []
    for t, img in _grab(video, times, SHEET_W // tiles_wide // 2 * 2):
        label = f"{t:.0f}s" if t >= 10 else f"{t:.1f}s"
        (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        cv2.rectangle(img, (0, 0), (w + 14, h + 14), (0, 0, 0), -1)
        cv2.putText(img, label, (7, h + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
        tiles.append(img)
    if not tiles:
        return None
    blank = np.zeros_like(tiles[0])
    tiles += [blank] * (-len(tiles) % tiles_wide)
    rows = [np.hstack(tiles[k:k + tiles_wide]) for k in range(0, len(tiles), tiles_wide)]
    cv2.imwrite(str(out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 82])
    return out


def scene_times(length: float, core: tuple[float, float], n: int = 16) -> list[float]:
    """When to take a scene's frames: half spread over all of it, half inside the seconds most viewers kept."""
    lo, hi = 0.5, max(length - 0.7, 1.0)
    a, b = min(max(core[0], lo), hi), min(max(core[1], lo), hi)
    even = [lo + (hi - lo) * (k + 0.5) / (n - n // 2) for k in range(n - n // 2)]
    dense = [a + (b - a) * (k + 0.5) / (n // 2) for k in range(n // 2)]
    out: list[float] = []
    for t in sorted(even + dense):
        if not out or t - out[-1] >= 0.8:
            out.append(round(t, 1))
    return out


def ask(prompt: str, model: str, cwd: Path) -> dict:
    """One Claude call that may open pictures in `cwd` and must answer in JSON (asked twice if it doesn't)."""
    problem = None
    for _ in range(2):
        text = pick._claude(prompt, model, cwd=str(cwd), read_files=True)
        m = re.search(r"\{.*\}", text, re.S)
        try:
            return json.loads(m.group(0)) if m else {}
        except json.JSONDecodeError as e:
            problem = e
    raise RuntimeError(f"Claude's answer wasn't valid JSON: {problem}")


def evidence(s: dict) -> str:
    """Why a scene is worth a look: what clips of it already earned, whether its story already won, and how many
    viewers clipped it."""
    out, n, people = [], s["n"], s["people"]
    if s.get("proven"):
        best = sorted(s["proven"], key=lambda c: -c["views"])
        makers = len({c.get("by") or k for k, c in enumerate(best)})
        got = ", ".join(f"{c['views']:,} views on {PLATFORMS.get(c.get('platform'), 'social media')}" for c in best)
        out.append(f"PROVEN: this moment already got {got} as "
                   + ("somebody else's clip." if makers == 1 else f"clips of {makers} different people."))
    for st in {m["story"]["story"]: m["story"] for m in s.get("told") or [] if m.get("story") and m["points"] > 0}.values():
        out.append(f"STORY that already won: {st['won']} of {st['n']} Shorts telling it passed 10,000 views, the best "
                   f"{st['best']:,}. It is: {st['story']} They were called " + "; ".join(f"“{t}”" for t in st["titles"]) + ".")
    if people:
        place = f", number {s['place']} of {s['of']} in that stream" if s.get("place") else ""
        out.append(f"Clipped by {people} viewer{'s' if people != 1 else ''}{f' ({n} clips)' if n > people else ''}{place}.")
    return " ".join(out)


def _scene_text(s: dict) -> str:
    head = (f"### Scene {s['id']}{' ★' if s.get('star') else ''}: {s['who']}'s stream, {s['length']:.0f} s of footage. "
            f"{evidence(s)} Most kept seconds {s['core'][0]:.0f}-{s['core'][1]:.0f}.")
    if s.get("same"):
        head += (f" The same moment as scene {', '.join(map(str, s['same']))}, seen on another stream: use only the better "
                 "one. Better is where the game is large and clear (not small in a web page or behind chat) and a face reacts.")
    def listed(name, clips):
        rows = [f"  {c['t']:.0f}-{c['end']:.0f} s, {c['views']:,} views: \"{short(c['title'], 90)}\"" for c in clips if c["title"]]
        return [name, *rows] if rows else []
    return "\n".join([head, f"PICTURE: {s['sheet'].name}", *listed("CLIPS THAT ALREADY EARNED MONEY:", s.get("proven") or []),
                      *[f"READ: {m['t']:.0f}-{m['end']:.0f} s: {m['what']}" for m in (s.get("told") or [])[:4]],
                      *listed("VIEWERS' CLIPS:", s["clips"][:8]), "WORDS:", pick._words_text(s["words"], numbered=True)])


def _num(v, default: float = 0.0) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _index(v, n: int) -> int | None:
    """Claude's word number, when it is one of the n words."""
    k = _num(v, -1)
    return int(k) if k == int(k) and 0 <= k < n else None


def _spelling(r: dict) -> dict[str, str]:
    """The misheard words in an answer: {heard: correct}."""
    raw = r.get("spelling") if isinstance(r.get("spelling"), dict) else {}
    return {str(k).strip(): str(v).strip() for k, v in raw.items() if 0 < len(str(k).strip()) <= 40 and 0 < len(str(v).strip()) <= 40}


def _said(title: str, words: list[dict]) -> bool:
    """A title that quotes someone must quote words that are really in the footage."""
    return pick._quotes_found(title, words)


def clean_title(t: str) -> str:
    t = re.sub(r"#\w+", "", str(t or ""))
    t = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0F\u200D]", "", t)
    return re.sub(r"\s+", " ", t).strip(" .")


def _start_on(words: list[dict], i: int, lead: float = 0) -> float:
    """Where a clip whose first word is `i` starts: `lead` s earlier; without a lead only a little, and after the word
    before it."""
    first = words[i]["start"]
    if lead:
        return max(0.0, first - 0.15 - lead)
    before = words[i - 1]["end"] + 0.02 if i else 0.0
    return max(0.0, min(first, max(first - 0.15, before)))


def _end_on(words: list[dict], j: int, tail: float) -> float:
    """Where a clip whose last word is `j` stops: `tail` s later, but before anybody says the next word. Not even a
    tenth of a second into that one: an "I" or a "we" is no longer, and then the clip ends in the middle of a sentence."""
    end = words[j]["end"]
    following = words[j + 1]["start"] if j + 1 < len(words) else float("inf")
    return max(end, min(end + tail, following - 0.05))


def inside(words: list[dict], start: float, end: float) -> list[int]:
    """The numbers of the words that are in a cut: most of each is."""
    return [k for k, w in enumerate(words) if start <= (w["start"] + w["end"]) / 2 < end]


def _find(words: list[dict], said: list[str], t: float, last: bool) -> int | None:
    """The word that begins `said`, or ends it for the `last` words of a cut, in what another speech model heard: that one
    gives slightly different times, and now and then other words. None when they aren't there around second t."""
    heard = ["".join(pick._norm(w["word"])) for w in words]
    said = ["".join(pick._norm(w)) for w in said]
    off = lambda k: abs(words[k]["end" if last else "start"] - t)
    for n in range(len(said), 0, -1):
        part = said[-n:] if last else said[:n]
        k = min((k + n - 1 if last else k for k in range(len(words) - n + 1) if heard[k:k + n] == part), key=off, default=None)
        if k is not None and off(k) <= (1.5 if n > 1 else 0.6):  # one word alone may be said again a second later
            return k
    return None


def same_cut(p: dict, words: list[dict], at: float) -> tuple[float, float]:
    """Start and end of a pick on the final words, whose footage starts at second `at` of the stream. It begins and ends
    with the same words as on those that Claude read."""
    shift = p["at"] - at
    start, end = max(p["start"] + shift, 0), p["end"] + shift
    first, last = p.get("first"), p.get("last")
    i = _find(words, first["said"], first["t"] + shift, False) if first else None
    j = _find(words, last["said"], last["t"] + shift, True) if last else None
    return (start if i is None else _start_on(words, i, first["lead"])), (end if j is None else _end_on(words, j, last["tail"]))


def edit(scenes: list[dict], workdir: Path, what: str, rules: str, n: int, model: str,
         direction: str = "", min_len: float = 7, max_len: float = 65, note: str = "") -> tuple[list[dict], list[dict], dict]:
    """Claude's picks from the scenes. Each scene: id, who, length, words, sheet, clips, n, people, core, same. `note`: what
    is special about these scenes.
    Returns (good picks, rejected picks with "problem", {"miss": its closest miss, "before_posting": what the
    rules ask of the account}). A pick is the scene plus "start"/"end" (s in the scene's footage), title, title_2, what, why, score, about, game, spelling."""
    prompt = EDITOR.format(k=len(scenes), what=what, n=n, winners=WINNERS, title_s=render.TITLE_SECONDS,
                           rules=(rules or "(none given)")[:7000], direction=pick.direction_text(direction),
                           scenes="\n\n".join([note] * bool(note) + [_scene_text(s) for s in scenes]))
    out = ask(prompt, model, workdir)
    by_id = {s["id"]: s for s in scenes}
    good, bad = [], []
    for r in out.get("clips") or []:
        s = by_id.get(int(_num(r.get("scene"), -1)))
        if not s:
            continue
        words = s["words"]
        start = _num(r.get("start"), float("inf"))
        end = _num(r.get("end"), float("-inf"))
        i, j = _index(r.get("start_word"), len(words)), _index(r.get("end_word"), len(words))
        first = last = None
        if i is not None:
            first = {"said": [w["word"] for w in words[i:i + 3]], "t": words[i]["start"], "lead": min(max(_num(r.get("lead")), 0), 4)}
            start = _start_on(words, i, first["lead"])
        if j is not None:
            last = {"said": [w["word"] for w in words[max(j - 2, 0):j + 1]], "t": words[j]["end"], "tail": min(max(_num(r.get("tail"), 0.5), 0.3), 2)}
            end = _end_on(words, j, last["tail"])
        fixes = _spelling(r)
        spelled = pick.fix_spelling(words, fixes)
        titles = [t for t in (clean_title(r.get("title")), clean_title(r.get("title_2")))
                  if 3 <= len(t) <= 80 and (_said(t, words) or _said(t, spelled))]
        p = {**s, "start": max(0.0, start), "end": min(s["length"], end), "first": first, "last": last, "score": _num(r.get("score")),
             "title": titles[0] if titles else "", "title_2": titles[1] if len(titles) > 1 else "",
             "spelling": fixes, "cut_silence": r.get("cut_silence") is True, **{k: re.sub(r"\s+", " ", str(r.get(k) or "")).strip()[:300]
                                   for k in ("what", "why", "proof", "about", "game", "emoji")}}
        length = p["end"] - p["start"]
        problem = ("no usable start or end" if not (min_len <= length < 10**6) else
                   f"too long ({length:.0f} s)" if length > max_len else
                   "not gameplay" if r.get("gameplay") is False else
                   "against the campaign's rules" if r.get("allowed") is False else
                   "no true title" if not p["title"] else "")
        (bad if problem else good).append({**p, "problem": problem})
    good.sort(key=lambda p: -p["score"])
    return good, bad, {"miss": str(out.get("left_out") or "")[:300],
                       "before_posting": short(out.get("before_posting"), 160)}


REVIEW = """You are the last check before a clip is posted on a gaming channel (YouTube Shorts, Instagram Reels, X).
An editor chose the moment. You see the finished clip for the first time, like a viewer who doesn't know the
streamer. Catch mistakes and tighten the cut. Don't judge whether this kind of humour is for you: you can't
hear the voices or the timing, and good clips look modest as text and stills. Half a minute of two players
bickering about a name, "Jynxzi gets roasted by his teammate", got 1.8 million views.

Open these pictures with the Read tool:
- {first}: the clip's opening second, as it looks on a phone. Title on top of the picture, subtitles below it.
- {frames}: frames of the whole finished clip in time order, each labelled with its second.

STREAMER: {who}
TITLE: {title}
(on screen for the first {title_s} seconds, then it fades out on purpose: that is not a mistake)
LENGTH: {length:.0f} s{cut}
FROM THE EDITOR, who watched the scene around it (a viewer won't know this): {background}
THE STREAM'S WORDS around it, as number|word with seconds. The clip is words {i} to {j}; the words before and
after are not in it:
{words}

Answer:
- "happens": what happens in this clip, in one sentence, using only the pictures and the words that are in it.
- "clear": can a viewer tell what is going on, with the title's help?
- "title_true": is the title true for what this clip shows (who did what to whom)? Is a quoted line really said?
  Stills miss a lot: call it false when the words or pictures contradict it, not when they just don't show it.
- "start_ok": does it open on the moment itself? The first two seconds decide whether people stay: no unrelated
  talk, no silence. "end_ok": does it stop right after the best part, not before it, not seconds later, and not on the
  first words of another sentence?
- "picture_ok": {look} Is that so, with no face cut off and nothing important missing? Are title and subtitles readable,
  without covering a face? Small overlaps with game menus are fine, and so is a blurry webcam: it is small in the stream.
- "game_frames": count the frames in {frames} (there are {n}) in which a video game is being played. Not a table of
  results or statistics, a web page, commentators at their desk, a person's camera without a game under it, a lobby, a
  logo or a transition.
- "safe": nothing hateful, sexual or embarrassing for a sponsor. Friendly insults between players are fine.
- "score" 1-10, how likely a stranger watches to the end: 8-10 strong, 5-7 decent, 3-4 weak, 1-2 nothing happens.
- "fix": when a better cut or title makes it better, give "start_word" and "end_word" (you may use the words
  before and after; keep the set-up a viewer needs) and/or "title" (under 60 characters, plain words, what
  happens, with the streamer's name in it unless it is a quote, sentence case, no emoji). Leave the fields null
  when nothing needs to change; don't reword a title that is true and clear.
- "spelling": subtitle words of this clip that were misheard and look silly: names, the game, its items ("rain rot" in
  Steal the Brainrot is "Brainrot"). Only when you are sure what was said; not grammar, not style.
- "publish": false only for a real problem that a fix can't solve: nobody could follow it, nothing happens, not safe,
  or the picture is unusable. Otherwise true.

Reply with ONLY a JSON object:
{{"happens": "", "clear": true, "title_true": true, "start_ok": true, "end_ok": true, "picture_ok": true,
"game_frames": {n}, "safe": true, "score": 0, "fix": {{"start_word": null, "end_word": null, "title": null}},
"spelling": {{"heard words": "correct"}},
"publish": true, "reason": "one sentence"}}
"""


def review(clip: Path, title: str, length: float, words: list[dict], start: float, end: float, workdir: Path,
           model: str, tag: str = "clip", cut: float = 0, who: str = "", background: str = "", look: str = "") -> dict:
    """The check of a finished clip. `words`: the footage's words, wider than the clip, with `start`/`end`
    the clip's place in them; `cut`: seconds of silence taken out; `who`: the streamer; `background`: what
    the editor knew about the moment; `look`: how the picture is meant to be (render.look). "ok": nothing wrong with it.
    "gameplay": a game is played in at least half of it. "fix" comes back as {"start", "end", "title"} or {},
    "spelling" as {misheard words: correct ones}."""
    first = sheet(clip, [min(0.8, length / 3)], workdir / f"{tag}_first.jpg", tiles_wide=2)
    n = 12
    grid = sheet(clip, [length * (k + 0.5) / n for k in range(n)], workdir / f"{tag}_frames.jpg", tiles_wide=6)
    if not first or not grid:
        raise RuntimeError("the finished clip can't be read")
    own = inside(words, start, end)
    i, j = (own[0], own[-1]) if own else (0, 0)
    r = ask(REVIEW.format(first=first.name, frames=grid.name, who=who or "unknown", title=title, length=length, i=i, j=j,
                          title_s=render.TITLE_SECONDS, n=n, look=look or "The streamer's face on top, the game below.",
                          background=background or "nothing",
                          cut=f" ({cut:.0f} s of silence inside it were cut out)" if cut else "",
                          words=pick._words_text(words, numbered=True)), model, workdir)
    raw, fix = r.get("fix") if isinstance(r.get("fix"), dict) else {}, {}
    a, b = _index(raw.get("start_word"), len(words)), _index(raw.get("end_word"), len(words))
    if a is not None and a != i:
        fix["start"] = _start_on(words, a)
    if b is not None and b != j:
        fix["end"] = _end_on(words, b, 0.5)
    new = clean_title(raw.get("title"))
    if 3 <= len(new) <= 80 and new != title and _said(new, words):
        fix["title"] = new
    r["gameplay"] = r.get("gameplay") is not False and _num(r.get("game_frames"), n) >= n / 2
    ok = r.get("publish") is True and all(r.get(k) is not False for k in ("clear", "title_true", "gameplay", "safe"))
    return {**r, "score": _num(r.get("score")), "ok": ok, "fix": fix, "spelling": _spelling(r)}
