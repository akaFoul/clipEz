# clipEz

An automated clipping side hustle: find paid clipping campaigns, cut the viral moments from
streams, post them, and get paid per view.

- **Part 1, campaign finder.** Runs daily on GitHub Actions and sends a Telegram digest.
- **Part 2, clipper (Phase 1).** Every morning up to 3 finished clips arrive on Telegram, ready to post.
  Auto-posting (Phase 2) and campaign submission (Phase 3) come next.

## Clipper

Starts by itself every morning at 05:50 IST on GitHub's servers; the clips arrive within the hour. No PC
needs to be on. If nothing was good enough, or something broke, it says so on Telegram. When the Claude plan's
usage limit is reached, it waits up to 4 hours for the reset. (The chat recorder is its alarm clock, so keep that
workflow on: GitHub's own schedule runs 5-20 hours late here and is only the backup.)

**What you do with a clip:** download it, post it on YouTube Shorts, Instagram Reels and X with the title and
description from the message (tap to copy), tick "paid promotion", and submit each link on the campaign
page within 30 minutes.

### How a clip is made

1. **Campaigns** (`clipper/campaigns.py`). Gaming campaigns with Twitch footage from today's finder report, in the
   order of what one clip can earn there (see the campaign finder below). A campaign worth twice the next one gets
   all of the day's clips. Left out: creators who don't game, prize pools for the top few clippers, campaigns that ban
   AI edits or AI captions, that want their logo on the video, that take no clips at the moment or close within 36 hours.
2. **Streams.** The VODs the campaign lists, only inside its time ranges ("Emiru (5:34:02 - 7:39:02)"). If it
   lists none, its creators' streams since shortly before the campaign started.
3. **Scenes.** Four kinds of pointers say where to look, the strongest first. One that finds nothing doesn't stop the rest:
   - *Already paid* (`clipper/proven.py`): the campaign's best clips are found in the streams by their sound. The same
     moment earned money again for other people.
   - *Stories that already won* (`clipper/stories.py`): the campaign's Shorts on YouTube are sorted into stories, with
     how many of each passed 10,000 views. Claude then reads what was said in the streams and finds those stories.
     On 3,500 Shorts, a story whose lookalikes mostly won did so three times as often as one that was tried in vain,
     and telling it later than others did no harm.
   - *Viewers' clips* (`clipper/crowd.py`): scenes ranked by how many different people clipped them on Twitch.
   - *Reading* (`clipper/stories.py`): for a new campaign without any of that, the moments that read best. Only a
     guess, and the message on Telegram says so.

   Just Chatting parts are left out.
4. **Moment, cut and title** (`clipper/judge.py`). Claude sees pictures and every word of the top scenes, finds
   the moment in each, cuts it on exact words and writes a title that says what happens. A moment of a tournament is on
   several streams at once: the others that show it are found by their sound (`clipper/views.py`), and Claude takes the
   one that looks best.
5. **Look** (`clipper/render.py`). Only those seconds are downloaded in 1080p. Webcam on top, game below, the
   title on the line between them for the first 7 seconds, 1-3 word subtitles under it, "#ad" in the first seconds,
   long silences cut when people are only talking, sound levelled to -14 LUFS, swear words masked in the text.
   With several webcams on screen, the streamer's own is the biggest one. Two of about the same size (somebody
   watching a tournament, and the player) are shown side by side. When the picture changes during a clip (a
   broadcast goes to its commentators, a streamer switches scenes), each part gets its own framing. When a
   broadcast shows the screens of two players side by side, they go one above the other, so neither is cut off.
   Two speech models write the subtitles (`daily.heard`): where they disagree, the better one listens again, and a hole
   in the text is listened to by itself. They know the names of the campaign's players beforehand.
6. **Last check.** Claude looks at the finished clip like a viewer: is the title true, does it start and end in
   the right place, is the picture fine? It may ask for a better cut or title. A clip with a real problem isn't
   sent, and neither is one that shows a game being played for less than half of its length (tables of results,
   commentators at their desk, just talking).
7. **Telegram.** Up to 3 clips, strongest first, each with the reason it was chosen. What was sent or turned down is
   remembered in `data/clipped.json`, what was read in `data/stories` and `data/read`.

Settings (how many clips, how strict) are at the top of `clipper/daily.py`; a `"clipper"` section in
`config.json` overrides them.

### By hand

- **Actions → Clipper → Run workflow**: the same as every morning, or for one campaign id or one VOD link. The
  direction box takes your own instructions ("only the boss fight"). Pushing a change to `data/clip_now.txt`
  starts the same run.
- **Moments mode** (`mode = moments`): no clips, but a list of a stream's 15 strongest moments with links, to
  watch and choose yourself.
- **Actions → Recut clip**: VOD link, your own start, end and title. Makes that clip in the same look.
- **On your PC**: `pip install -r requirements-clipper.txt`, then
  `python -m clipper run --campaign <id> --clips 2 --no-send`. Tests: `python tests/test_daily.py`.

### Footage that isn't on Twitch

YouTube, Kick and Google Drive footage has no viewer clips, so an older path handles it: the whole audio is
transcribed, and loudness, YouTube's "most replayed" graph, chat, faces and motion mark the peaks Claude
chooses from. YouTube blocks GitHub's servers, so run it with **where = home**
([docs/home-runner.md](docs/home-runner.md)). The morning run only uses Twitch footage.

Setup of the Twitch API for viewer clips: [docs/twitch-app.md](docs/twitch-app.md). Claude needs the
`CLAUDE_CODE_OAUTH_TOKEN` secret (from `claude setup-token`).

Only clip VODs from campaigns that pay for clips, or creators who allow clipping.

## Chat recorder

`.github/workflows/chat-recorder.yml` runs non-stop, 5.5 hours at a time, each run starting the next. It
finds the Twitch streamers behind today's campaigns, checks who is live every 5 minutes, and records their
chat through Twitch's official read-only chat (anonymous login). It also starts the clipper every morning
(`.github/alarm.sh`). Each stream is saved as a small file in `data/chat/<streamer>/<stream id>.json.gz`:
messages per second, "hype" messages per second (KEKW, "no way", W...), and sample messages
around the biggest spikes. The morning clips don't use it yet: viewers' own clips point better.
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
4. Reads how each campaign's clips really do: how many were paid, with how many views, on its page, and how many of
   its Shorts passed 10,000 views on YouTube (`finder/shorts.py`).
5. Ranks them by the dollars one clip of ours can expect: the chance that it gets paid × what a paid clip earns there,
   as long as the money lasts. Marks new ones 🆕, commits `reports/<date>.md`, and sends the digest to Telegram.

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
| `finder/shorts.py` | Reads the public list of Shorts under a campaign's hashtag, with their views |
| `finder/__main__.py` | Filtering, ranking, report, Telegram digest |
| `.github/workflows/daily-finder.yml` | Daily schedule on GitHub Actions |
