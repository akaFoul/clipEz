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
Twitch API setup for viewer clips: [docs/twitch-app.md](docs/twitch-app.md).

1. Picks footage the campaign gives (listed VODs, Drive files, else the latest streams of the
   linked channels) that hasn't been clipped yet, newest stream first.
2. Downloads only its audio, transcribes it with Whisper, and measures loudness to find hype
   peaks, adding the audience signals it can get:
   - **Twitch viewer clips** of that VOD (where viewers clipped it, how many views, their titles),
     from Twitch's API.
   - **Live chat** recorded during the stream by the chat recorder (below). Twitch no longer
     gives out chat replays, so we record chat while they're live.
   - YouTube's **"most replayed"** graph, and YouTube chat replays, when there are any.
   - The **streamer's size and account age** (Partner/Affiliate, followers): for big streamers the
     audience signals count more; for small ones Claude relies on the transcript and gameplay.
   - **On-screen motion** from a tiny 160p copy of the VOD (scene changes, death/kill screens), so a
     quiet streamer's big play can still surface.
   Moments where several signals fire together rank higher (loud alone may be music; chat alone may be
   spam, and each chatter only counts once every 3 s).
3. Claude reads the transcript, the peaks and the campaign rules, and picks the best 15–45 s
   moments: reactions, funny bits, and also talking moments (hot takes, advice, stories,
   rants) judged on the words. A face-emotion model marks where the streamer laughs, looks shocked
   or rages. Then it looks at frames of each and trims them on exact word numbers (needs the
   `CLAUDE_CODE_OAUTH_TOKEN` secret from `claude setup-token`; without it, the strongest
   peaks are used). On a stream under 48 h old it goes for the biggest moments (speed wins);
   on older ones, for good moments other clippers likely skipped. Moments scored 6+ are sent as ready; up to 2 scored 5 come as "maybe".
4. Downloads just those sections, picks a layout by face detection (face cam on top + gameplay
   below, a face-following crop, or the full frame on a blurred background), and burns in
   word-by-word subtitles. In talking clips (hot takes, advice, stories, rants) pauses over
   0.5 s are cut out.
   Audio is levelled to −14 LUFS (what Shorts/Reels play at); swear words are masked in the
   subtitles and title (`f***`), the audio is untouched (`--no-swear-mask` to turn it off).
5. Sends each clip to Telegram with a cover image, then the text to paste: YouTube title,
   Instagram caption, X post (each with the campaign hashtags) and two other on-screen titles. After
   each VOD a chart shows every signal over the stream with the chosen clips marked. Clips are also kept
   as a run artifact for 7 days. Clipped moments are remembered in `data/clipped.json`.

Only gaming/streamer campaigns are clipped (and listed by the finder): podcast and lifestyle campaigns
would hurt the gaming channel's standing with gaming campaigns. Clips are gameplay only:
- If a campaign's reference materials give a time range ("Emiru (5:34:02 - 7:39:02)"), only that part
  of the VOD is clipped.
- Otherwise the Twitch chapters decide: Just Chatting parts are skipped.
- With no chapters, Claude looks at 16 frames to find the gameplay.

A campaign whose creator never shows gameplay (a talk-only "Streamer" campaign) is skipped for
14 days (`data/campaign_state.json`).

The first time a campaign gets clips, Telegram gets a checklist of its rules, for example "needs
a new account dedicated to the creator if you have under 100 followers". You get it again only
when the rules change.

Clips end 0.5–1 s after the payoff. The direction box in the workflow
takes your own instructions for a run ("only the boss fight", "skip 1:00:00-1:30:00").

**Moments mode** (the workflow's default) makes no clips. It sends the stream's 15 strongest moments
to Telegram:
- a link that opens about 25 s before each peak;
- which signals fired there;
- what was said;
- a chart with the moments numbered.

Watch the ones that look good, then run **Recut clip** with the VOD link, your own start and end, and
a title. Nothing is marked as clipped, so the VOD can still be clipped later.
`python -m clipper run --url <vod> --moments 15`.

Locally: `pip install -r requirements-clipper.txt`, then
`python -m clipper run --campaign <id> --clips 2 --max-minutes 15 --no-send`.

Only clip VODs from campaigns that pay for clips, or creators who allow clipping.

## Chat recorder

`.github/workflows/chat-recorder.yml` starts every 20 minutes. It finds the Twitch streamers behind
today's campaigns, checks who is live, and records their chat through Twitch's official read-only
chat (anonymous login) until they stop, for up to 5.5 h per run. If nobody is live it exits within
seconds. Each stream is saved as a small file in `data/chat/<streamer>/<stream id>.json.gz`:
messages per second, "hype" messages per second (KEKW, "no way", W...), and sample messages
around the biggest spikes. The clipper lines it up with the VOD afterwards.
**Actions → Twitch check** tests the Twitch app, the campaigns' Twitch VODs and the chat login.

## Campaign finder

Every day at about 09:30 IST a GitHub Actions job:

1. Reads every live campaign on **Content Rewards** (contentrewards.com, paid in USD via Whop)
   and **Musubi** (musubiclip.com, Indian brands, paid in INR to UPI).
2. Splits them into two tracks:
   - **US account:** streamer and gaming campaigns that accept Instagram, YouTube or X,
     with budget left. Entertainment/podcast campaigns only count when they are about a stream or
     a game (Twitch/Kick links, game names). TikTok-only campaigns are dropped because TikTok is banned in India.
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
