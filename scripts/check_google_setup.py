"""Report Google write-through readiness without making any API call.

Usage: python scripts/check_google_setup.py
Exit code 0 means every gate is open; 1 means at least one gate is still closed.
No credentials are read or printed, and no OAuth flow is started.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import get_settings  # noqa: E402


def main() -> int:
    settings = get_settings()
    checks: list[tuple[str, bool, str]] = [
        (
            "google-api-python-client",
            importlib.util.find_spec("googleapiclient") is not None,
            "python -m pip install -r requirements.txt",
        ),
        (
            "google-auth-oauthlib",
            importlib.util.find_spec("google_auth_oauthlib") is not None,
            "python -m pip install -r requirements.txt",
        ),
        (
            "credentials/client_secret.json",
            settings.client_secret_file.exists(),
            "download an OAuth Desktop-app JSON into credentials/client_secret.json",
        ),
        (
            "SWL_GOOGLE_SHEET_ID",
            bool(settings.google_sheet_id),
            "share the spreadsheet and set its ID in .env",
        ),
        (
            "SWL_UI_GOOGLE_SYNC",
            settings.ui_google_sync,
            "set SWL_UI_GOOGLE_SYNC=true in .env",
        ),
        (
            "SWL_GOOGLE_CALENDAR_WRITE_CONSENT",
            settings.google_calendar_write_consent,
            "set SWL_GOOGLE_CALENDAR_WRITE_CONSENT=true in .env",
        ),
        (
            "SWL_GOOGLE_SHEETS_WRITE_CONSENT",
            settings.google_sheets_write_consent,
            "set SWL_GOOGLE_SHEETS_WRITE_CONSENT=true in .env",
        ),
    ]

    print("Google write-through readiness")
    print("-" * 42)
    for name, ok, hint in checks:
        print(f"{'OK  ' if ok else 'MISS'}  {name}")
        if not ok:
            print(f"      -> {hint}")
    print("-" * 42)
    print(f"Assistant tasks range: {settings.google_sheet_assistant_tasks_range}")
    print(f"OAuth token present:   {settings.token_file.exists()}")
    print("Ready for real writes:" + (" yes" if all(ok for _, ok, _ in checks) else " no"))
    return 0 if all(ok for _, ok, _ in checks) else 1


if __name__ == "__main__":
    raise SystemExit(main())
