"""Reviewer passwords (scrypt) and access tokens (JWT, HS256).

scrypt is in the standard library (``hashlib.scrypt``) and memory-hard, so no
bcrypt/argon2 dependency is needed. Stored format::

    scrypt$<n>$<r>$<p>$<salt b64>$<hash b64>

The parameters travel with the hash, so they can be raised later without
invalidating existing passwords.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import jwt

from revert_core.config import ApiSettings
from revert_core.logging import get_logger

log = get_logger(__name__)

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1
SALT_BYTES = 16
KEY_BYTES = 32
JWT_ALGORITHM = "HS256"
ISSUER = "revert-api"


def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode()


def hash_password(password: str, salt: bytes | None = None) -> str:
    salt = salt or secrets.token_bytes(SALT_BYTES)
    key = hashlib.scrypt(
        password.encode(), salt=salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P, dklen=KEY_BYTES
    )
    return f"scrypt${SCRYPT_N}${SCRYPT_R}${SCRYPT_P}${_b64(salt)}${_b64(key)}"


def verify_password(password: str, stored: str) -> bool:
    try:
        scheme, n, r, p, salt_b64, key_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        salt, expected = base64.b64decode(salt_b64), base64.b64decode(key_b64)
        key = hashlib.scrypt(
            password.encode(), salt=salt, n=int(n), r=int(r), p=int(p), dklen=len(expected)
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(key, expected)


# Verified when the email is unknown, so a failed login takes the same time
# whether or not the account exists (no user enumeration by timing).
DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def signing_key(cfg: ApiSettings, env: str) -> str:
    """The configured secret; in dev/test a random one if none is set."""
    secret = cfg.jwt_secret.get_secret_value()
    if secret:
        return secret
    if env == "prod":
        raise ValueError("REVERT_API__JWT_SECRET must be set when REVERT_ENV=prod")
    log.warning("REVERT_API__JWT_SECRET not set; using a random key (tokens die on restart)")
    return secrets.token_urlsafe(32)


@dataclass(frozen=True)
class IssuedToken:
    token: str
    expires_at: datetime


class InvalidTokenError(Exception):
    pass


def issue_token(
    reviewer_id: int, key: str, ttl_minutes: int, now: datetime | None = None
) -> IssuedToken:
    now = now or datetime.now(UTC)
    expires = now + timedelta(minutes=ttl_minutes)
    claims = {"sub": str(reviewer_id), "iss": ISSUER, "iat": now, "exp": expires}
    return IssuedToken(jwt.encode(claims, key, algorithm=JWT_ALGORITHM), expires)


def reviewer_id_from_token(token: str, key: str) -> int:
    """The reviewer id in a valid, unexpired token; raises InvalidTokenError."""
    try:
        claims = jwt.decode(
            token,
            key,
            algorithms=[JWT_ALGORITHM],  # never trust the header's alg
            issuer=ISSUER,
            options={"require": ["sub", "exp", "iss"]},
        )
        return int(claims["sub"])
    except (jwt.PyJWTError, ValueError) as exc:
        raise InvalidTokenError(str(exc)) from exc
