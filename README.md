# clipEz

An automated clipping side hustle: find paid clipping campaigns, cut the viral moments from
streams, post them, and get paid per view.

- **Part 1, campaign finder: working.** Runs daily on GitHub Actions and sends a Telegram digest.
- **Part 2, clipper: Phase 1 working.** Footage → viral moments → 9:16 clip with subtitles → Telegram.
  Auto-posting (Phase 2) and campaign submission (Phase 3) come next.

## Clipper

Run it from **Actions → Clipper → Run workflow**. Leave everything empty to clip the top 3
campaigns in today's finder report, or give a campaign id and/or a footage link (Twitch,
YouTube, Kick VOD, or a public Google Drive file/folder). Pick **where = home** to run it on
your own PC (see [docs/home-runner.md](docs/home-runner.md)): YouTube blocks GitHub's servers.

1. Picks footage the campaign gives (listed VODs, Drive files, else the latest streams of the
   linked channels) that hasn't been clipped yet, newest stream first.
2. Downloads only its audio, transcribes it with Whisper, and measures loudness (and chat
   activity where a replay exists) to find hype peaks.
3. Claude reads the transcript, the peaks and the campaign rules, and picks the best 15–45 s
   moments: reactions, funny bits, and also talking moments (hot takes, advice, stories,
   rants) judged on the words. Then it looks at frames of each and trims them (needs the
   `CLAUDE_CODE_OAUTH_TOKEN` secret from `claude setup-token`; without it, the strongest
   peaks are used). On a stream under 48 h old it goes for the biggest moments (speed wins);
   on older ones, for good moments other clippers likely skipped. Moments scored 6+ are sent as ready; up to 2 scored 5 come as "maybe".
4. Downloads just those sections, picks a layout by face detection (face cam on top + gameplay
   below, a face-following crop, or the full frame on a blurred background), and burns in
   word-by-word subtitles. In talking clips (hot takes, advice, stories, rants) pauses over
   0.5 s are cut out.
5. Sends each clip to Telegram with the caption and hashtags ready to paste. Clips are also kept
   as a run artifact for 7 days. Clipped moments are remembered in `data/clipped.json`.

Locally: `pip install -r requirements-clipper.txt`, then
`python -m clipper run --campaign <id> --clips 2 --max-minutes 15 --no-send`.

Only clip VODs from campaigns that pay for clips, or creators who allow clipping.

## TODO (later)

- **Social-media source campaigns.** Some campaigns say "clip content from the creator's
  socials" and give no streams. Pull the creator's own long posts and videos (YouTube uploads,
  podcasts, X/Instagram videos) and recut them into new clips with our own hook and subtitles.
  Never repost them as-is: reposts break the rules and don't get paid. Today the clipper only
  falls back to the latest streams of linked Twitch/YouTube/Kick channels.
- Run the clipper on a schedule (after the whole flow is automated).
- Phase 2: auto-posting. Phase 3: campaign submission.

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
