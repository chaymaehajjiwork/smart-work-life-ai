# OAuth2 credentials (git-ignored)

This directory holds **deployment secrets only**. Never commit or log its contents.

1. In Google Cloud Console, enable **Google Calendar API** and **Google Sheets API**.
2. Configure the OAuth consent screen (external or internal) and add the scopes
   `https://www.googleapis.com/auth/calendar.events` and
   `https://www.googleapis.com/auth/spreadsheets`.
3. Create an **OAuth client ID** of type *Desktop app*, download the JSON and save it as
   `client_secret.json` here (git-ignored).
4. On first Google tool use, `token.json` is created here with `0600` permissions and
   refreshed automatically. Delete it to force a new consent flow.

Placeholders:

```
credentials/
├── README.md          (this file, tracked)
├── client_secret.json (git-ignored, you create it)
└── token.json         (git-ignored, created by the OAuth flow)
```

Google libraries are imported lazily, so the whole test suite and the offline assistant
work with this directory empty. See `README.md` → "Google Calendar & Sheets" for the full
environment-variable list and consent flags.
