"""Daily campaign finder.

    python -m finder run              fetch, score, write report, send Telegram digest
    python -m finder run --no-send    same, without Telegram
    python -m finder telegram-setup   find your chat id after you message your bot
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

from . import contentrewards, musubi, rules, telegram

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RULES_DIR = DATA / "rules"
REPORTS = ROOT / "reports"
STATE = DATA / "state.json"
RULES_TTL_DAYS = 1   # campaigns add new streams and change rules while they run
LOOK_CLOSER = 48     # how many of the best-looking campaigns get their rules page read


# ---------- helpers ----------

def load_env() -> dict:
    """Settings from real environment variables (GitHub Actions secrets),
    overridden by a local .env file when one exists."""
    env = {k: v.strip() for k, v in os.environ.items() if k.startswith("TELEGRAM_") and v.strip()}
    f = ROOT / ".env"
    if f.exists():
        for line in f.read_text(encoding="utf8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    return env


def load_json(path: Path, default):
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def save_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf8")
    tmp.replace(path)


def clean(s: str) -> str:
    # Strip the unicode direction-isolate marks the site wraps rates in.
    return re.sub(r"[⁦-⁩]", "", s or "")


# ---------- scoring ----------

def gaming_related(c: dict, cfg: dict) -> bool:
    """Our channel is gaming-only: posting a podcast or lifestyle clip there makes gaming campaigns
    turn our clips down. Gaming/streamer categories count; other categories (Entertainment, Podcasts...)
    only when the campaign is about a stream or a game (Twitch/Kick links, game names)."""
    if c.get("category") in cfg["core_categories"]:
        return True
    kw = [k.lower() for k in cfg["streamer_keywords"]]
    text = f"{c.get('title', '')} {c.get('category', '')} {c.get('description', '')}".lower()
    return c.get("category") in cfg["other_categories_if_keyword"] and any(k in text for k in kw)


def us_candidates(campaigns: list[dict], cfg: dict) -> list[dict]:
    ours = set(cfg["our_platforms"])
    excl = [k.lower() for k in cfg["exclude_keywords"]]
    out = []
    for c in campaigns:
        plats = set(c["platforms"]) & ours
        if not plats:
            continue  # e.g. TikTok-only: unusable from India
        title_cat = f"{c['title']} {c['category']}".lower()
        if any(k in title_cat for k in excl):
            continue
        if cfg.get("skip_requires_application") and c["requires_application"]:
            continue
        if not gaming_related(c, cfg):
            continue
        if c["type"] == "pool":
            if c["pool"] < cfg["min_budget_left_usd"]:
                continue
        else:
            if c["budget_left"] < cfg["min_budget_left_usd"] or c["rate_per_1k"] < cfg["min_rate_per_1k_usd"]:
                continue
        out.append({**c, "usable_platforms": sorted(plats)})
    return out


def clippable(c: dict) -> float:
    """How well a campaign suits our clipper, from its rules page (1 before that has been read)."""
    r = c.get("rules")
    if not r:
        return 1.0
    fit = 1.0
    if any("twitch.tv/videos/" in f["url"] for f in r.get("footage") or []):
        fit *= 1.5  # says exactly which streams to clip, and Twitch works without the home PC
    if r.get("no_ai_edits"):
        fit *= 0.1  # our clips are cut and titled with AI
    if r.get("needs_logo"):
        fit *= 0.3
    if r.get("closes_at") and r["closes_at"] - time.time() < 36 * 3600:
        fit *= 0.2
    return fit


def score(c: dict, cfg: dict) -> float:
    boost = cfg["category_boost"].get(c["category"], 1.0)
    competition = 1 / (1 + c["creators"] / 300)
    # A high minimum-view bar (e.g. Lacy's 1M) is unrealistic for a new account.
    min_views = (c.get("rules") or {}).get("min_views") or 0
    reach = 1 / (1 + min_views / 100_000) * clippable(c)
    if c["type"] == "pool":
        # Pools pay the top clippers; value ~ prize money per competing clipper.
        return round(boost * reach * min(3.0, c["pool"] / (c["creators"] + 20) / 10), 3)
    rate = c.get("best_rate") or c["rate_per_1k"]
    budget = math.sqrt(min(1.0, c["budget_left"] / 3000))
    return round(rate * boost * budget * competition * reach, 3)


def enrich(c: dict, session: requests.Session, errors: list[str]) -> dict:
    """Per-platform rates + rules for one Content Rewards campaign (cached)."""
    RULES_DIR.mkdir(parents=True, exist_ok=True)
    cache = RULES_DIR / f"{c['id']}.json"
    cached = load_json(cache, None)
    # 20 h, not 24: the daily run never starts at exactly the same minute.
    fresh = cached and "footage" in cached and \
        time.time() - cached.get("fetched_at", 0) < RULES_TTL_DAYS * 86400 - 4 * 3600
    if not fresh:
        info = {"fetched_at": time.time()}
        try:
            info.update(contentrewards.campaign_details(c["id"], session))
        except Exception as e:
            errors.append(f"details {c['title'][:40]}: {e}")
        info.update(rules.fetch_rules(c["description"]))
        save_json(cache, info)
        cached = info
        time.sleep(1)
    rates = cached.get("platform_rates") or {}
    usable = {p: r for p, r in rates.items() if p in c["usable_platforms"]}
    best = max((r["rate_per_1k"] for r in usable.values()), default=None)
    return {**c, "platform_rates": usable, "best_rate": best,
            "rules": {k: v for k, v in cached.items() if k not in ("text", "platform_rates", "fetched_at")}}


# ---------- report ----------

def fmt_money(c: dict) -> str:
    if c["type"] == "pool":
        return f"${c['pool']:,.0f} pool"
    return f"{clean(c['rate_label'])}/1K · ${c['budget_left']:,.0f} left"


def rule_bits(c: dict) -> list[str]:
    r = c.get("rules") or {}
    bits = []
    if c.get("platform_rates"):
        mins = {v["min_payout"] for v in c["platform_rates"].values() if v.get("min_payout")}
        if mins:
            bits.append(f"min ${min(mins):g}/clip")
    if r.get("min_views"):
        bits.append(f"min {r['min_views']:,} views")
    if r.get("audience_rule"):
        bits.append("US/English audience")
    if r.get("submit_within"):
        bits.append(f"submit within {r['submit_within']}")
    if r.get("no_ai_edits"):
        bits.append("⛔ bans AI edits/captions, so the clipper skips it")
    elif r.get("no_ai_generated"):
        bits.append("no AI-generated")
    if r.get("closes_at"):
        bits.append(f"closes {dt.datetime.fromtimestamp(r['closes_at'], dt.timezone.utc):%b %d}")
    if c["requires_application"]:
        bits.append("needs application")
    return bits


def build_report(today: str, us: list[dict], india: list[dict], new_ids: set, errors: list[str], top_n: int, total_seen: int):
    md = [f"# Clipping campaigns · {today}", "",
          f"Scanned {total_seen} live campaigns. {len(us)} fit the US account, {len(india)} fit the Indian account.", ""]
    tg = [f"<b>🎬 Clipping campaigns · {today}</b>",
          f"{len(us)} fit the US account · {len(india)} fit the Indian account"]

    md += ["## US / English account (Content Rewards)", "",
           "| # | Campaign | Pay | Platforms | Clippers | Rules |", "|---|---|---|---|---|---|"]
    tg += ["", "<b>🇺🇸 US account</b>"]
    for i, c in enumerate(us[:top_n], 1):
        new = "🆕 " if c["id"] in new_ids else ""
        plats = ", ".join(c["usable_platforms"])
        bits = rule_bits(c)
        md.append(f"| {i} | {new}[{clean(c['title'])}]({c['url']}) · {c['category'] or '-'} | {fmt_money(c)} | "
                  f"{plats} | {c['creators']} | {'; '.join(bits) or '-'} |")
        tg.append(f"{i}. {new}<a href=\"{c['url']}\">{telegram.esc(clean(c['title'])[:60])}</a>\n"
                  f"   {telegram.esc(fmt_money(c))} · {plats} · {c['creators']} clippers"
                  + (f"\n   <i>{telegram.esc('; '.join(bits))}</i>" if bits else ""))

    md += ["", "## Indian audience account (Musubi, INR)", "",
           "| # | Campaign | Pay | Platforms | Budget used |", "|---|---|---|---|---|"]
    tg += ["", "<b>🇮🇳 Indian account</b>"]
    for i, c in enumerate(india[:top_n], 1):
        new = "🆕 " if c["id"] in new_ids else ""
        used = f"{c['budget_used_pct']}%" if c.get("budget_used_pct") is not None else "-"
        md.append(f"| {i} | {new}[{c['title']}]({c['url']}) · {c['brand']} | {c['rate_label']}/1K | "
                  f"{', '.join(c['platforms'])} | {used} |")
        tg.append(f"{i}. {new}<a href=\"{c['url']}\">{telegram.esc(c['title'][:60])}</a>\n"
                  f"   {telegram.esc(c['rate_label'])}/1K · {', '.join(c['platforms'])} · {used} used")
    if not india:
        if os.environ.get("GITHUB_ACTIONS"):
            md.append(f"| - | Musubi blocks cloud servers, so check it by hand: [{musubi.URL}]({musubi.URL}) | | | |")
            tg.append(f"Musubi blocks cloud servers. <a href=\"{musubi.URL}\">Check its campaigns here</a> (about 4, rarely change).")
        else:
            md.append("| - | none found | | | |")
            tg.append("none found")

    if errors:
        md += ["", "## Problems this run", ""] + [f"- {e}" for e in errors]
        tg += ["", "<b>⚠️ Problems</b>"] + [telegram.esc(e[:200]) for e in errors]
    return "\n".join(md) + "\n", "\n".join(tg)


# ---------- commands ----------

def cmd_run(send: bool) -> int:
    cfg = load_json(ROOT / "config.json", None)
    if cfg is None:
        print("config.json missing or invalid", file=sys.stderr)
        return 2
    env = load_env()
    today = dt.date.today().isoformat()
    state = load_json(STATE, {"seen": {}})
    errors: list[str] = []
    session = requests.Session()

    cr_all: list[dict] = []
    try:
        cr_all = contentrewards.list_campaigns(session)
        if not cr_all:
            errors.append("Content Rewards returned 0 campaigns (page layout may have changed)")
    except Exception as e:
        errors.append(f"Content Rewards: {e}")

    mu_all: list[dict] = []
    if os.environ.get("GITHUB_ACTIONS"):
        # Musubi's Cloudflare check blocks cloud servers; don't try to get around it.
        pass
    else:
        try:
            mu_all = musubi.list_campaigns()
        except Exception as e:
            errors.append(f"Musubi: {e}")

    us_cfg = cfg["tracks"]["us"]
    us = us_candidates(cr_all, us_cfg)
    us.sort(key=lambda c: score(c, us_cfg), reverse=True)  # rough sort before enriching
    top_n = cfg["report"]["top_n"]
    with ThreadPoolExecutor(3) as pool:
        us = list(pool.map(lambda c: enrich(c, session, errors), us[:max(LOOK_CLOSER, top_n * 2)]))
    for c in us:
        c["score"] = score(c, us_cfg)
    us.sort(key=lambda c: c["score"], reverse=True)

    in_cfg = cfg["tracks"]["india"]
    india = [c for c in mu_all
             if set(c["platforms"]) & set(in_cfg["our_platforms"]) and c["rate_per_1k"] >= in_cfg["min_rate_per_1k_inr"]]
    india.sort(key=lambda c: (c["rate_per_1k"], -(c.get("budget_used_pct") or 0)), reverse=True)

    seen = state["seen"]
    new_ids = {c["id"] for c in us + india if c["id"] not in seen}
    for c in cr_all + mu_all:
        seen.setdefault(c["id"], today)

    md, tg = build_report(today, us, india, new_ids, errors, top_n, len(cr_all) + len(mu_all))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"{today}.md").write_text(md, encoding="utf8")
    save_json(DATA / "latest.json", {"date": today, "us": us, "india": india, "errors": errors})
    if send:  # what counts as new is decided by the digest you actually see
        save_json(STATE, state)
    print(md)

    if send and cfg.get("telegram", {}).get("enabled"):
        token, chat = env.get("TELEGRAM_BOT_TOKEN"), env.get("TELEGRAM_CHAT_ID")
        if not token:
            print("Telegram not configured (TELEGRAM_BOT_TOKEN missing); report saved only.")
            return 0
        try:
            if not chat:
                # No chat id configured: use the private chat(s) that messaged the bot.
                # Chat ids are never printed, because CI logs of a public repo are public.
                chats = telegram.find_chats(token, private_only=True)
                if len(chats) != 1:
                    print(f"TELEGRAM PROBLEM: the bot has {len(chats)} recent private chats. "
                          + ("Send your bot a message in Telegram (Telegram forgets it after ~24h), "
                             "then run the workflow again." if not chats else
                             "More than one person messaged it; set the TELEGRAM_CHAT_ID secret."),
                          file=sys.stderr)
                    return 1
                chat = str(next(iter(chats)))
                telegram.send(token, chat,
                              "✅ ClipHustle is connected.\n\nOne last step: in the GitHub repo go to "
                              "Settings → Secrets and variables → Actions → New repository secret, "
                              f"name <code>TELEGRAM_CHAT_ID</code>, value <code>{chat}</code>.\n"
                              "(Telegram only remembers your message for about a day, so without "
                              "this secret the daily digest will stop finding you.)")
            telegram.send(token, chat, tg)
            print("Telegram digest sent.")
        except telegram.TelegramError as e:
            print(f"TELEGRAM PROBLEM: {e}", file=sys.stderr)
            return 1
    return 1 if errors and not (us or india) else 0


def cmd_telegram_setup() -> int:
    token = load_env().get("TELEGRAM_BOT_TOKEN")
    if not token:
        print("Put TELEGRAM_BOT_TOKEN=... in .env first (create a bot with @BotFather).")
        return 2
    try:
        chats = telegram.find_chats(token)
    except telegram.TelegramError as e:
        print(f"{e}\nIf it can't reach Telegram, this network is blocking it; "
              "the GitHub Actions run doesn't have that problem.")
        return 1
    if not chats:
        print("No messages found. Send any message to your bot in Telegram, then run this again.")
        return 1
    for cid, name in chats.items():
        print(f"TELEGRAM_CHAT_ID={cid}   ({name})")
    print("Copy the right line into .env.")
    return 0


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles can't print emoji otherwise
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    ap = argparse.ArgumentParser(prog="python -m finder")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--no-send", action="store_true")
    sub.add_parser("telegram-setup")
    a = ap.parse_args()
    try:
        if a.cmd == "run":
            return cmd_run(send=not a.no_send)
        return cmd_telegram_setup()
    except Exception:
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
