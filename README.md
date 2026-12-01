# clipEz

An automated clipping side hustle: find paid clipping campaigns, cut the viral moments from
streams, post them, and get paid per view.

- **Part 1, campaign finder: working.** Runs daily on GitHub Actions and sends a Telegram digest.
- **Part 2, clipper: next.** VOD → viral moments → 9:16 clip with subtitles → post → submit.

## Campaign finder

Every day at about 09:30 IST a GitHub Actions job:

1. Reads every live campaign on **Content Rewards** (contentrewards.com, paid in USD via Whop)
   and **Musubi** (musubiclip.com, Indian brands, paid in INR to UPI).
2. Splits them into two tracks:
   - **US account:** streamer and gaming campaigns that accept Instagram, YouTube or X,
     with budget left. TikTok-only campaigns are dropped because TikTok is banned in India.
     Non-English, music, UGC and betting campaigns are dropped too.
   - **Indian account:** Musubi campaigns on Instagram or YouTube.
3. For the best US campaigns, opens the campaign page and its rules page and pulls out the
   per-platform rate, minimum payout, minimum views, audience rule, posting deadline,
   hashtags and bans. The full rules text is cached in `data/rules/<id>.json` for the clipper.
4. Ranks them (rate × category × budget left ÷ competition ÷ view minimum), marks new ones 🆕,
   commits `reports/<date>.md`, and sends the digest to Telegram.

Today's report is always in [`reports/`](reports/).

### Setup (GitHub Actions)

1. Create a Telegram bot with **@BotFather** and send it any message.
2. In this repo: **Settings → Secrets and variables → Actions → New repository secret**,
   name `TELEGRAM_BOT_TOKEN`, value = the bot token.
3. **Actions → Daily campaign finder → Run workflow.** The bot replies with your chat id.
   Add it as a second secret, `TELEGRAM_CHAT_ID`.

After that it runs every day by itself; no computer needs to be on.

### Run locally

```powershell
pip install -r requirements.txt
python -m playwright install chromium-headless-shell
copy .env.example .env      # add TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID
python -m finder run        # or: python -m finder run --no-send
```

Filters and weights are in [`config.json`](config.json).

### Code

| File | What it does |
|---|---|
| `finder/contentrewards.py` | Reads Content Rewards' public campaign pages (plain HTTP, no login) |
| `finder/musubi.py` | Reads Musubi's campaign cards with headless Chromium (Cloudflare-protected page) |
| `finder/rules.py` | Fetches each campaign's rules page and extracts the key rules |
| `finder/__main__.py` | Filtering, ranking, report, Telegram digest |
| `.github/workflows/daily-finder.yml` | Daily schedule on GitHub Actions |
