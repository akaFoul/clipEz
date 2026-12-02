# Run the clipper on your home PC

YouTube blocks downloads from GitHub's servers ("Sign in to confirm you're not a bot"). Your
home internet isn't blocked, so the clipper can run on your PC instead. You still start it the
same way, from **Actions → Clipper → Run workflow**, just with **where = home**. GitHub sends
the job to a small program (the "runner") on your PC; clips still arrive on Telegram.

## One-time setup (Windows, about 15 minutes)

1. Install these, keeping the "add to PATH" options ticked:
   - [Python 3.11](https://www.python.org/downloads/) (tick **Add python.exe to PATH**)
   - [Git for Windows](https://git-scm.com/download/win) (the job's steps run in its Git Bash)
   - [Node.js LTS](https://nodejs.org/) (for Claude Code)
2. Make the repo safe for a home runner. In the repo, open **Settings → Actions → General →
   Fork pull request workflows from outside collaborators** and pick **Require approval for
   all outside collaborators**. The repo is public: without this, a stranger's pull request
   could run code on your PC.
3. Add the runner: **Settings → Actions → Runners → New self-hosted runner → Windows, x64**.
   GitHub shows commands for PowerShell. Run them in a new folder such as `C:\actions-runner`
   (not inside OneDrive or this project). When `config.cmd` asks:
   - runner group, name: press Enter
   - **labels: type `home`**
   - work folder: press Enter
   - "run as a service?": **N** (you start it only when you want to clip)

## Each time you clip

1. Open `C:\actions-runner` and double-click `run.cmd` (or run `.\run.cmd` in PowerShell). Leave
   the window open; it says *Listening for Jobs*.
2. On GitHub: **Actions → Clipper → Run workflow**, set **where** to **home**, fill the rest as
   usual, and run it.
3. When the clips are on Telegram, close the `run.cmd` window.

If no runner is listening, a "home" job just waits in the queue (up to a day) and starts as soon
as you open `run.cmd`.

The first run on your PC installs the Python packages and downloads the Whisper models (about
1 GB); later runs reuse them. A 3-hour stream takes roughly 20–40 minutes on a normal PC.

## Good to know

- The runner only does work that this repo's workflows send it, and only while `run.cmd` is open.
- The job uses your home internet: about 100 MB per Twitch/YouTube VOD (audio + the chosen
  sections), or the full file size for Google Drive footage.
- Never paste tokens into the runner window; the job gets them from the repo's secrets.
- To remove it later: **Settings → Actions → Runners → (your runner) → Remove**, then delete
  `C:\actions-runner`.
