"""Seed reviewer accounts: ``python -m api.seed [--email E ...] [--reset]``.

SPEC §3: no public sign-up, only seeded reviewers. Default: two accounts.
Passwords are generated and printed once (never stored in plain text or in
the repo). Re-running is idempotent: existing accounts are left alone unless
``--reset`` gives them a new password.
"""

from __future__ import annotations

import argparse
import secrets
from collections.abc import Sequence

from sqlalchemy import Engine, text

from api.security import hash_password
from revert_core.db import get_engine

DEFAULT_EMAILS = ("reviewer1@revert.local", "reviewer2@revert.local")

UPSERT_SQL = text(
    """
    INSERT INTO reviewers (email, password_hash) VALUES (:email, :hash)
    ON CONFLICT (email) DO UPDATE SET password_hash = excluded.password_hash
        WHERE :reset
    RETURNING id
    """
)


def seed(engine: Engine, emails: Sequence[str], reset: bool) -> dict[str, str | None]:
    """email -> new password, or None if the account existed and was kept."""
    out: dict[str, str | None] = {}
    with engine.begin() as conn:
        for email in emails:
            password = secrets.token_urlsafe(12)
            changed = conn.execute(
                UPSERT_SQL,
                {"email": email.strip().lower(), "hash": hash_password(password), "reset": reset},
            ).one_or_none()
            out[email] = password if changed is not None else None
    return out


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Create reviewer accounts.")
    parser.add_argument(
        "--email", action="append", help="reviewer email (repeatable); default: two accounts"
    )
    parser.add_argument("--reset", action="store_true", help="new password for existing ones")
    args = parser.parse_args(argv)
    result = seed(get_engine(), args.email or DEFAULT_EMAILS, args.reset)
    for email, password in result.items():
        if password is None:
            print(f"{email}: exists, unchanged (use --reset for a new password)")
        else:
            print(f"{email}: password {password}")
    print("Passwords are shown only now; store them in a password manager.")


if __name__ == "__main__":
    main()
