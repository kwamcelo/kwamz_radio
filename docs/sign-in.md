# Sign-in setup

One-time Supabase, Apple and Google setup for sign-in. The app signs in natively; the web upload page (`/upload`, see [data.md](data.md#export-imports)) uses Supabase's OAuth redirect, so each provider also needs a web client. Below, `<ref>` is the Supabase project ref (from `SUPABASE_URL`) and `<api>` the API's public URL.

## App (iPhone)

Supabase dashboard → Authentication → Sign In / Providers:

- **Apple** → Client IDs includes the bundle ID `kwamz.radio`.
- **Google** → Client IDs lists the web client ID first, then the iOS client ID; "Skip nonce check" on (the iOS Google SDK adds a nonce Supabase can't see).

## Web sign-in for the upload page

**Sign in with Apple on the web:**

1. developer.apple.com → Certificates, Identifiers & Profiles → Identifiers → **+** → *Services IDs* → Continue. Description `kwamz radio web`, identifier `kwamz.radio.web` → Continue → Register.
2. Open `kwamz.radio.web` → tick **Sign in with Apple** → Configure. Primary App ID: `kwamz.radio`. Domains and Subdomains: `<ref>.supabase.co`. Return URLs: `https://<ref>.supabase.co/auth/v1/callback` → Next → Done → Continue → Save.
3. Keys → **+** → name `kwamz radio sign in`, tick **Sign in with Apple** → Configure → Primary App ID `kwamz.radio` → Save → Continue → Register. Download the `.p8` (only possible once; keep it outside the repo) and note its Key ID. Your Team ID is at the top right of the portal.
4. Make the OAuth client secret (a JWT signed with that key; Apple allows at most 6 months, so set a reminder to redo this step):
   ```bash
   uv run python -c "import jwt, time, sys; t = int(time.time()); print(jwt.encode({'iss': sys.argv[1], 'iat': t, 'exp': t + 180 * 86400, 'aud': 'https://appleid.apple.com', 'sub': 'kwamz.radio.web'}, open(sys.argv[3]).read(), algorithm='ES256', headers={'kid': sys.argv[2]}))" <TEAM_ID> <KEY_ID> /path/to/AuthKey_<KEY_ID>.p8
   ```
5. Supabase → Authentication → Sign In / Providers → **Apple**: Client IDs `kwamz.radio.web,kwamz.radio` (the Services ID first, for the web flow; the bundle ID stays for the app), Secret Key (for OAuth) = the JWT from step 4 → Save. Apple's user id is the same for the Services ID and the app (same team), so a friend gets the same account on both.

**Google on the web:** Google Cloud console → APIs & Services → Credentials → the *Web application* OAuth client (the one listed first in Supabase) → Authorized redirect URIs: add `https://<ref>.supabase.co/auth/v1/callback` → Save. In Supabase → Providers → **Google**, fill in that client's Client Secret (for OAuth).

**Redirect URLs:** Supabase → Authentication → URL Configuration → Redirect URLs: add `<api>/upload` (and `http://localhost:8000/upload` for local testing). Without this, Supabase sends people back to the Site URL instead of the upload page.
