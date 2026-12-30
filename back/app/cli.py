"""Operator commands.

    python -m app.cli generate-secrets
    python -m app.cli create-admin --email admin@example.com --name "Ada Admin"
    python -m app.cli sync-due

Admins are never created through public registration — only with this command,
run by someone with access to the server and its database.

``sync-due`` runs one pass of the background sync and waits for it to finish. Use it
from cron (or a scheduled job) when the API runs with ``SYNC_SCHEDULER_ENABLED=false``,
for example behind several workers.
"""

from __future__ import annotations

import argparse
import getpass
import re
import secrets
import sys


def _generate_secrets() -> int:
    from cryptography.fernet import Fernet

    print("# Paste these into your .env file (keep them private, never commit them):")
    print(f"JWT_SECRET={secrets.token_urlsafe(48)}")
    print(f"TOKEN_ENCRYPTION_KEY={Fernet.generate_key().decode()}")
    return 0


def _read_password() -> str:
    if not sys.stdin.isatty():
        # Allows: echo "$ADMIN_PASSWORD" | python -m app.cli create-admin ...
        return sys.stdin.readline().rstrip("\n")
    first = getpass.getpass("Admin password: ")
    second = getpass.getpass("Repeat password: ")
    if first != second:
        raise SystemExit("Passwords do not match.")
    return first


def _create_admin(email: str, name: str, promote: bool) -> int:
    from app.core.database import get_session_factory
    from app.core.errors import EmailAlreadyRegisteredError
    from app.services.auth_service import create_admin

    password = "" if promote else _read_password()
    if not promote and (
        len(password) < 12 or not re.search(r"[A-Za-z]", password) or not re.search(r"\d", password)
    ):
        raise SystemExit("Admin passwords need at least 12 characters, including a letter and a number.")

    with get_session_factory()() as db:
        try:
            user = create_admin(db, full_name=name, email=email, password=password, promote_existing=promote)
        except EmailAlreadyRegisteredError:
            raise SystemExit(f"{email} already exists. Re-run with --promote to make it an admin.") from None
    print(f"Admin ready: {user.email} (id={user.id})")
    return 0


def _sync_due() -> int:
    from app.api.deps import analytics_refresher_for
    from app.core.config import get_settings
    from app.core.database import get_session_factory
    from app.services.ai_provider import build_provider
    from app.services.ml_service import InlineJobRunner
    from app.services.sync_scheduler import SyncScheduler

    settings = get_settings()
    if settings.sync_interval_minutes <= 0:
        print("SYNC_INTERVAL_MINUTES is 0: background sync is switched off.")
        return 0
    session_factory = get_session_factory()
    # Inline: this command returns when every sync it started, and the analytics refresh after it, is done.
    inline = InlineJobRunner()
    scheduler = SyncScheduler(
        session_factory=session_factory,
        settings=settings,
        runner=inline,
        on_changed=analytics_refresher_for(settings, session_factory, inline, build_provider(settings)),
    )
    print(f"Synchronised {scheduler.run_once()} data source(s) that were due.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli", description="Bizlytics AI operator commands")
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("generate-secrets", help="Print fresh JWT and token-encryption secrets")
    commands.add_parser("sync-due", help="Synchronise every data source whose scheduled sync is due, then exit")

    admin = commands.add_parser("create-admin", help="Create (or promote) an ADMIN account")
    admin.add_argument("--email", required=True)
    admin.add_argument("--name", default="Administrator")
    admin.add_argument(
        "--promote", action="store_true", help="Promote an existing account instead of creating one"
    )

    args = parser.parse_args(argv)
    if args.command == "generate-secrets":
        return _generate_secrets()
    if args.command == "sync-due":
        return _sync_due()
    return _create_admin(args.email, args.name, args.promote)


if __name__ == "__main__":
    raise SystemExit(main())
