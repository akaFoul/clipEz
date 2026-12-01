"""Minimal Telegram Bot API client (sendMessage + getUpdates)."""
from __future__ import annotations

import html

import requests

API = "https://api.telegram.org/bot{token}/{method}"
LIMIT = 4000  # Telegram caps messages at 4096 chars


def esc(s: str) -> str:
    return html.escape(s or "", quote=False)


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
        r = requests.post(
            API.format(token=token, method="sendMessage"),
            json={"chat_id": chat_id, "text": part, "parse_mode": "HTML", "disable_web_page_preview": True},
            timeout=30,
        )
        if not r.ok:
            raise RuntimeError(f"Telegram {r.status_code}: {r.text[:200]}")


def find_chats(token: str, private_only: bool = False) -> dict:
    """Chats that messaged the bot recently (Telegram keeps updates ~24h)."""
    r = requests.get(API.format(token=token, method="getUpdates"), timeout=30)
    r.raise_for_status()
    chats = {}
    for u in r.json().get("result", []):
        chat = (u.get("message") or u.get("channel_post") or {}).get("chat")
        if chat and (not private_only or chat.get("type") == "private"):
            chats[chat["id"]] = chat.get("username") or chat.get("title") or chat.get("first_name", "")
    return chats
