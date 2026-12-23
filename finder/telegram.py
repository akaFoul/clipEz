"""Minimal Telegram Bot API client (sendMessage + getUpdates).

Errors never include the token: the URL that contains it is not echoed.
"""
from __future__ import annotations

import html
import re

import requests

API = "https://api.telegram.org/bot{token}/{method}"
LIMIT = 4000  # Telegram caps messages at 4096 chars
CAPTION = 1000  # and the text under a video at 1024, not counting the tags


class TelegramError(RuntimeError):
    pass


def esc(s: str) -> str:
    return html.escape(s or "", quote=False)


def _call(token: str, method: str, **kwargs) -> dict:
    try:
        r = requests.request("POST" if "json" in kwargs else "GET",
                             API.format(token=token.strip(), method=method), timeout=30, **kwargs)
    except requests.RequestException as e:
        raise TelegramError(f"{method}: can't reach Telegram ({type(e).__name__})") from None
    try:
        body = r.json()
    except ValueError:
        body = {}
    if r.status_code == 401 or r.status_code == 404:
        raise TelegramError(f"{method}: Telegram rejected the bot token (HTTP {r.status_code}). "
                            "Copy it again from @BotFather into the TELEGRAM_BOT_TOKEN secret.")
    if not r.ok or not body.get("ok"):
        raise TelegramError(f"{method}: HTTP {r.status_code}: {body.get('description', '')[:200]}")
    return body


def _chunks(text: str):
    buf = ""
    for line in text.split("\n"):
        if len(buf) + len(line) + 1 > LIMIT and buf:
            yield buf
            buf = ""
        buf += line + "\n"
    if buf.strip():
        yield buf


def send(token: str, chat_id: str, text: str) -> None:
    for part in _chunks(text):
        _call(token, "sendMessage", json={"chat_id": chat_id.strip(), "text": part,
                                          "parse_mode": "HTML", "disable_web_page_preview": True})


def send_video(token: str, chat_id: str, path, caption: str) -> None:
    """Upload a clip (bots may send files up to 50 MB). Text that is too long for a caption follows as a message."""
    rest = ""
    if len(html.unescape(re.sub(r"<[^>]+>", "", caption))) > CAPTION:
        caption, _, rest = caption.partition("\n")
    try:
        with open(path, "rb") as f:
            r = requests.post(API.format(token=token.strip(), method="sendVideo"),
                              data={"chat_id": chat_id.strip(), "caption": caption, "parse_mode": "HTML",
                                    "supports_streaming": "true", "width": 1080, "height": 1920},
                              files={"video": f}, timeout=300)
    except requests.RequestException as e:
        raise TelegramError(f"sendVideo: can't reach Telegram ({type(e).__name__})") from None
    if not r.ok:
        raise TelegramError(f"sendVideo: HTTP {r.status_code}: {r.json().get('description', '')[:200]}")
    if rest.strip():
        send(token, chat_id, rest)


def send_photo(token: str, chat_id: str, path, caption: str = "") -> None:
    """Upload an image (a run chart, a clip cover)."""
    try:
        with open(path, "rb") as f:
            r = requests.post(API.format(token=token.strip(), method="sendPhoto"),
                              data={"chat_id": chat_id.strip(), "caption": caption[:1024], "parse_mode": "HTML"},
                              files={"photo": f}, timeout=120)
    except requests.RequestException as e:
        raise TelegramError(f"sendPhoto: can't reach Telegram ({type(e).__name__})") from None
    if not r.ok:
        raise TelegramError(f"sendPhoto: HTTP {r.status_code}: {r.json().get('description', '')[:200]}")


def find_chats(token: str, private_only: bool = False) -> dict:
    """Chats that messaged the bot recently (Telegram keeps updates ~24h)."""
    chats = {}
    for u in _call(token, "getUpdates").get("result", []):
        chat = (u.get("message") or u.get("channel_post") or {}).get("chat")
        if chat and (not private_only or chat.get("type") == "private"):
            chats[chat["id"]] = chat.get("username") or chat.get("title") or chat.get("first_name", "")
    return chats
