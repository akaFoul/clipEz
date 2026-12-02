# Make a Twitch developer app (free, about 5 minutes)

The clipper will use Twitch's official API for two things:

- **Viewer clips of a stream**: which moments viewers clipped, and how many views each clip got.
  That's the audience telling us where the best moments are.
- **Streamer info**: when the account was created, and whether they're a Partner or Affiliate, so
  the clipper knows if it's a big or a new streamer.

## Steps

1. **Turn on two-factor authentication on your Twitch account** (Twitch requires it for developer
   apps): twitch.tv → profile picture → **Settings → Security and Privacy → Set Up Two-Factor
   Authentication**.
2. Open **https://dev.twitch.tv/console** and log in with the same Twitch account.
3. Click **Register Your Application** and fill in:
   - **Name**: anything unique, e.g. `clutchedcuts-clipper`
   - **OAuth Redirect URLs**: `http://localhost`
   - **Category**: `Application Integration`
   - **Client Type**: `Confidential`
   - Tick the captcha, then **Create**.
4. In the list of apps, click **Manage** next to your new app.
   - Copy the **Client ID**.
   - Click **New Secret**, confirm, and copy the **Client Secret** right away (it's only shown once).
5. Put both in the repo's secrets: github.com/akaFoul/clipEz → **Settings → Secrets and variables
   → Actions → New repository secret**:
   - `TWITCH_CLIENT_ID`: the Client ID
   - `TWITCH_CLIENT_SECRET`: the Client Secret

Don't paste the secret into chat, Telegram or any file in the repo. If it ever leaks, go back to
**Manage → New Secret**, which makes the old one stop working.

The clipper uses an "app access token" made from these two values. It can only read public
information (clips, channel info); it can't post, follow or touch your account.
