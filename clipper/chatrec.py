"""Record live Twitch chat of the campaign streamers, to use as a moment signal later.

Twitch doesn't serve chat replays for VODs any more, so we listen while they stream, using Twitch's
official chat server (IRC) in anonymous read-only mode. For each stream we save a compact file:
messages per second, "hype" messages per second (LUL, KEKW, "no way"...), and a few sample
messages around the biggest spikes, in data/chat/<login>/<stream_id>.json.gz.

    python -m clipper.chatrec watch [--max-minutes 330] [--stay]   record whoever is live
    python -m clipper.chatrec channels                             list the channels we'd watch

Runs non-stop on GitHub Actions (.github/workflows/chat-recorder.yml): each run watches for 5.5 hours
(--stay: checks who is live every 5 minutes, records whoever is) and then starts the next run itself.
GitHub's own schedule never fired reliably for this workflow, so it is only a backup.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import random
import re
import socket
import ssl
import sys
import time
from collections import defaultdict
from pathlib import Path

from finder.__main__ import load_json, save_json

from . import twitch

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
CHAT = DATA / "chat"
STREAMERS = DATA / "streamers.json"
HYPE = re.compile(r"\b(lul|lmao+|lmfao|kekw|omegalul|icant|pog+|poggers|w+|no way|holy|wtf|clip it|clip that|"
                  r"insane|crazy|bro+)\b|😂|🤣|💀|‼|!!!|\?\?\?", re.I)
MAX_CHANNELS = 40


def log(msg: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {msg}", flush=True)


# ---------- which channels ----------

def channels() -> dict[str, str]:
    """{login: user_id} of the Twitch streamers behind today's campaigns (channel links and VOD owners)."""
    latest = load_json(DATA / "latest.json", {})
    known = load_json(STREAMERS, {})
    logins: list[str] = []
    vids: list[str] = []
    for c in latest.get("us", [])[:25]:
        cache = load_json(DATA / "rules" / f"{c['id']}.json", {})
        for u in (cache.get("source_links") or []) + [c.get("description", "")]:
            for m in re.finditer(r"twitch\.tv/([A-Za-z0-9_]{3,25})(?![\w/])", u or ""):
                if m.group(1).lower() not in ("videos", "directory"):
                    logins.append(m.group(1).lower())
        logins += (cache.get("approved_channels") or [])[:12]
        for u in cache.get("video_links") or []:
            v = twitch.video_id(u)
            if v:
                vids.append(v)
    for vid in vids[:30]:
        owner = next((l for l, k in known.items() if vid in k.get("vods", [])), None)
        if owner:
            logins.append(owner)
            continue
        try:
            v = twitch.video(vid)
        except twitch.TwitchError:
            v = None
        if v:
            logins.append(v["login"])
            known.setdefault(v["login"], {"user_id": v["user_id"]}).setdefault("vods", []).append(vid)
    logins = list(dict.fromkeys(logins))[:MAX_CHANNELS]
    missing = [l for l in logins if l not in known or "user_id" not in known[l]]
    for u in twitch.users_by_login(missing) if missing else []:
        known.setdefault(u["login"], {})["user_id"] = u["id"]
    save_json(STREAMERS, known)
    return {l: known[l]["user_id"] for l in logins if known.get(l, {}).get("user_id")}


# ---------- chat connection ----------

class Chat:
    """Minimal anonymous Twitch IRC client (read-only)."""

    def __init__(self):
        self.sock = None
        self.buf = b""
        self.joined: set[str] = set()

    def connect(self):
        raw = socket.create_connection(("irc.chat.twitch.tv", 6697), timeout=30)
        self.sock = ssl.create_default_context().wrap_socket(raw, server_hostname="irc.chat.twitch.tv")
        self.sock.settimeout(5)
        nick = f"justinfan{random.randint(10000, 99999)}"  # Twitch's anonymous read-only login
        for line in ("CAP REQ :twitch.tv/tags", "PASS SCHMOOPIIE", f"NICK {nick}"):
            self._send(line)
        old, self.joined = self.joined, set()
        for ch in old:
            self.join(ch)

    def _send(self, line: str):
        self.sock.sendall((line + "\r\n").encode())

    def join(self, login: str):
        if login not in self.joined:
            self._send(f"JOIN #{login}")
            self.joined.add(login)

    def part(self, login: str):
        if login in self.joined:
            self._send(f"PART #{login}")
            self.joined.discard(login)

    def lines(self):
        try:
            data = self.sock.recv(65536)
        except socket.timeout:
            return []
        if not data:
            raise ConnectionError("chat server closed the connection")
        self.buf += data
        *done, self.buf = self.buf.split(b"\r\n")
        out = []
        for raw in done:
            line = raw.decode("utf-8", "replace")
            if line.startswith("PING"):
                self._send("PONG" + line[4:])
            elif " RECONNECT" in line:
                raise ConnectionError("chat server asked to reconnect")
            else:
                out.append(line)
        return out


_MSG = re.compile(r"^(?:@(?P<tags>\S+) )?:\S+ PRIVMSG #(?P<ch>\w+) :(?P<text>.*)$")


def parse(line: str):
    """(channel, unix time, text, user id) of a chat message, or None."""
    m = _MSG.match(line)
    if not m:
        return None
    ts, user = time.time(), ""
    for kv in (m.group("tags") or "").split(";"):
        if kv.startswith("tmi-sent-ts="):
            ts = int(kv[12:]) / 1000
        elif kv.startswith("user-id="):
            user = kv[8:]
    return m.group("ch").lower(), ts, m.group("text"), user


VOICE_COOLDOWN = 3  # one chatter counts at most once per 3 s, so a spammer can't fake a spike


# ---------- recording ----------

class Recording:
    def __init__(self, login: str, user_id: str, stream_id: str, started: float):
        self.login, self.user_id, self.stream_id, self.started = login, user_id, stream_id, started
        self.counts: dict[int, int] = defaultdict(int)
        self.hype: dict[int, int] = defaultdict(int)
        # "voices": chatters per second, each person counted at most once per VOICE_COOLDOWN s;
        # "hype" counts only those voices too.
        self.voices: dict[int, int] = defaultdict(int)
        self.last_voice: dict[str, int] = {}
        self.msgs: dict[int, list[str]] = defaultdict(list)
        self.n = 0
        self.last_live = time.time()

    def add(self, ts: float, text: str, user: str = ""):
        sec = int(ts - self.started)
        if sec < 0:
            return
        self.counts[sec] += 1
        fresh = not user or sec - self.last_voice.get(user, -10**9) >= VOICE_COOLDOWN
        if fresh:
            if user:
                self.last_voice[user] = sec
            self.voices[sec] += 1
            if HYPE.search(text):
                self.hype[sec] += 1
        if len(self.msgs[sec]) < 6:  # keep a few per second for samples
            self.msgs[sec].append(text[:100])
        self.n += 1

    def path(self) -> Path:
        return CHAT / self.login / f"{self.stream_id}.json.gz"

    def save(self):
        if not self.counts:
            return
        p = self.path()
        old = {}
        if p.exists():  # an earlier job recorded the start of this stream
            old = json.loads(gzip.decompress(p.read_bytes()))
        size = max(max(self.counts) + 1, len(old.get("counts", [])))

        def grow(key):
            return (old.get(key) or []) + [0] * (size - len(old.get(key) or []))
        counts, hype = grow("counts"), grow("hype")
        # Recordings from before voices existed have none: fill those seconds from counts.
        voices = grow("voices") if "voices" in old else (old.get("counts") or []) + [0] * (size - len(old.get("counts") or []))
        for arr, new in ((counts, self.counts), (hype, self.hype), (voices, self.voices)):
            for s, c in new.items():
                arr[s] = max(arr[s], c)  # same second recorded twice: keep one, don't add
        # Sample messages around the 40 busiest 20-second windows (for Claude to read).
        win = [sum(counts[i:i + 20]) for i in range(0, size, 10)]
        top = sorted(range(len(win)), key=lambda k: win[k], reverse=True)[:40]
        samples = dict(old.get("samples") or {})
        for k in top:
            a = k * 10
            got = [m for s in range(a, a + 20) for m in self.msgs.get(s, [])][:10]
            if got:
                samples[str(a)] = got
        rec = {"login": self.login, "user_id": self.user_id, "stream_id": self.stream_id,
               "started": self.started, "counts": counts, "voices": voices, "hype": hype, "samples": samples,
               "messages": old.get("messages", 0) + self.n, "updated": time.time()}
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(gzip.compress(json.dumps(rec, separators=(",", ":")).encode()))
        self.n = 0


def watch(max_minutes: float, poll: int = 300, stay: bool = False) -> int:
    """Record whoever is live. stay=False: stop as soon as nobody is live. stay=True: keep checking
    every `poll` s until `max_minutes` is up (the workflow then starts the next run itself)."""
    if not twitch.configured():
        log("TWITCH_CLIENT_ID / TWITCH_CLIENT_SECRET not set")
        return 2
    chans = channels()
    log(f"watching {len(chans)} channels: {', '.join(sorted(chans))}")
    ids = {v: k for k, v in chans.items()}
    deadline = time.time() + max_minutes * 60
    recs: dict[str, Recording] = {}
    chat = Chat()
    next_poll = 0.0
    idle_logged = False
    next_save = time.time() + 900
    while time.time() < deadline:
        if time.time() >= next_poll:
            next_poll = time.time() + poll
            try:
                now_live = {s["login"]: s for s in twitch.live(list(chans.values()))}
            except twitch.TwitchError as e:
                log(f"live check failed: {e}")
                now_live = {l: None for l in recs}  # keep going with what we have
            for login, s in now_live.items():
                if s and (login not in recs or recs[login].stream_id != s["stream_id"]):
                    if login in recs:
                        recs[login].save()
                    recs[login] = Recording(login, s["user_id"], s["stream_id"], s["started"])
                    log(f"live: {login} (stream {s['stream_id']}, started {dt.datetime.fromtimestamp(s['started']):%H:%M})")
                if login in recs:
                    recs[login].last_live = time.time()
            for login in list(recs):
                if login not in now_live and time.time() - recs[login].last_live > poll * 1.5:
                    recs[login].save()
                    log(f"ended: {login}")
                    chat.part(login) if chat.sock else None
                    del recs[login]
            if not recs:
                if not stay:
                    log("nobody we track is live")
                    break
                if not idle_logged:
                    log(f"nobody we track is live; checking again every {poll // 60} min")
                    idle_logged = True
                if chat.sock is not None:  # don't hold an idle connection open for hours
                    try:
                        chat.sock.close()
                    except OSError:
                        pass
                    chat.sock, chat.joined = None, set()
                time.sleep(max(0.0, min(next_poll, deadline) - time.time()))
                continue
            idle_logged = False
            if chat.sock is None:
                chat.connect()
            for login in recs:
                chat.join(login)
        try:
            for line in chat.lines():
                p = parse(line)
                if p and p[0] in recs:
                    recs[p[0]].add(p[1], p[2], p[3])
        except (ConnectionError, OSError) as e:
            log(f"chat connection dropped ({e}); reconnecting")
            time.sleep(3)
            chat.connect()
        if time.time() >= next_save:
            next_save = time.time() + 900
            for r in recs.values():
                r.save()
    for r in recs.values():
        r.save()
    log("done")
    return 0


# ---------- used by the clipper ----------

def for_vod(v: dict, seconds: int):
    """Chat recorded during the stream behind Twitch VOD `v` (from twitch.video), lined up with the
    VOD: (per-second weights, {vod_second: [sample messages]}), or (None, {})."""
    import numpy as np
    p = CHAT / v["login"] / f"{v.get('stream_id')}.json.gz"
    if not v.get("stream_id") or not p.exists():
        return None, {}
    rec = json.loads(gzip.decompress(p.read_bytes()))
    shift = int(round(v["created"] - rec["started"]))  # VOD second 0 = stream second `shift`
    # Chatters (spam-capped) when recorded, else raw message counts (older recordings).
    counts = np.asarray(rec.get("voices") or rec["counts"], dtype=np.float32)
    hype = np.asarray(rec["hype"], dtype=np.float32)
    w = counts + hype[:len(counts)]  # hype messages count double
    out = np.zeros(max(seconds, 1), dtype=np.float32)
    a = max(shift, 0)
    seg = w[a:a + seconds]
    out[max(-shift, 0):max(-shift, 0) + len(seg)] = seg[: len(out) - max(-shift, 0)]
    samples = {int(k) - shift: m for k, m in (rec.get("samples") or {}).items() if 0 <= int(k) - shift < seconds}
    return (out if out.sum() > 20 else None), samples


def main() -> int:
    ap = argparse.ArgumentParser(prog="python -m clipper.chatrec")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("watch")
    w.add_argument("--max-minutes", type=float, default=330)
    w.add_argument("--poll", type=int, default=300)
    w.add_argument("--stay", action="store_true", help="keep checking while nobody is live, until --max-minutes")
    sub.add_parser("channels")
    a = ap.parse_args()
    if a.cmd == "channels":
        for l, i in sorted(channels().items()):
            print(l, i)
        return 0
    return watch(a.max_minutes, a.poll, a.stay)


if __name__ == "__main__":
    sys.exit(main())
