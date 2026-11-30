"""Login, /auth/me, token validation, password hashing, reviewer seeding."""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime, timedelta

import jwt
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy import Engine, text

from api.security import (
    InvalidTokenError,
    hash_password,
    issue_token,
    reviewer_id_from_token,
    signing_key,
    verify_password,
)
from api.seed import seed
from revert_core.config import ApiSettings

KEY = "k" * 32


def test_password_hash_roundtrip() -> None:
    stored = hash_password("correct horse")
    assert stored.startswith("scrypt$16384$8$1$")
    assert verify_password("correct horse", stored)
    assert not verify_password("wrong", stored)
    assert hash_password("same") != hash_password("same")  # random salt


@pytest.mark.parametrize("stored", ["", "plain", "bcrypt$x$y$z$a$b", "scrypt$a$b$c$d$e"])
def test_verify_rejects_malformed_hashes(stored: str) -> None:
    assert not verify_password("x", stored)


def test_token_roundtrip_and_expiry() -> None:
    assert reviewer_id_from_token(issue_token(7, KEY, 60).token, KEY) == 7
    expired = issue_token(7, KEY, 1, now=datetime.now(UTC) - timedelta(hours=1)).token
    with pytest.raises(InvalidTokenError):
        reviewer_id_from_token(expired, KEY)
    with pytest.raises(InvalidTokenError):
        reviewer_id_from_token(issue_token(7, "other" * 8, 60).token, KEY)


def test_unsigned_token_is_rejected() -> None:
    forged = jwt.encode(
        {"sub": "1", "iss": "revert-api", "exp": datetime.now(UTC) + timedelta(hours=1)},
        key="",
        algorithm="none",
    )
    with pytest.raises(InvalidTokenError):
        reviewer_id_from_token(forged, KEY)


def test_signing_key_required_in_prod() -> None:
    with pytest.raises(ValueError, match="JWT_SECRET"):
        signing_key(ApiSettings(), "prod")
    assert signing_key(ApiSettings(jwt_secret=SecretStr("s3cret")), "prod") == "s3cret"
    assert len(signing_key(ApiSettings(), "dev")) > 20  # random dev key


def test_login_and_me(client: TestClient, reviewers: dict[str, str]) -> None:
    r = client.post(
        "/api/auth/login",
        json={"email": "Alice@Revert.test ", "password": reviewers["alice@revert.test"]},
    )
    assert r.status_code == 200
    body = r.json()
    assert body["token_type"] == "bearer"  # noqa: S105 - OAuth2 token type
    assert body["expires_at"]

    me = client.get("/api/auth/me", headers={"Authorization": f"Bearer {body['access_token']}"})
    assert me.status_code == 200
    assert me.json()["email"] == "alice@revert.test"


@pytest.mark.parametrize(
    ("email", "password"),
    [("alice@revert.test", "wrong"), ("nobody@revert.test", "whatever")],
)
def test_bad_login_is_401_with_one_message(
    client: TestClient, reviewers: dict[str, str], email: str, password: str
) -> None:
    r = client.post("/api/auth/login", json={"email": email, "password": password})
    assert r.status_code == 401
    assert r.json()["detail"] == "invalid email or password"


def test_me_requires_a_valid_token(client: TestClient) -> None:
    assert client.get("/api/auth/me").status_code == 401
    bad = client.get("/api/auth/me", headers={"Authorization": "Bearer not-a-jwt"})
    assert bad.status_code == 401
    assert bad.headers["www-authenticate"] == "Bearer"


def test_token_of_deleted_reviewer_is_rejected(
    client: TestClient, api_db: Engine, auth_header: Callable[[str], dict[str, str]]
) -> None:
    header = auth_header("alice@revert.test")
    with api_db.begin() as conn:
        conn.execute(text("DELETE FROM reviewers WHERE email = 'alice@revert.test'"))
    assert client.get("/api/auth/me", headers=header).status_code == 401


def test_seed_is_idempotent_and_reset_rotates(api_db: Engine) -> None:
    first = seed(api_db, ["a@revert.test", "b@revert.test"], reset=False)
    assert all(first.values())
    again = seed(api_db, ["a@revert.test"], reset=False)
    assert again == {"a@revert.test": None}
    rotated = seed(api_db, ["a@revert.test"], reset=True)
    new_password = rotated["a@revert.test"]
    assert new_password and new_password != first["a@revert.test"]
    with api_db.connect() as conn:
        stored = conn.execute(
            text("SELECT password_hash FROM reviewers WHERE email = 'a@revert.test'")
        ).scalar_one()
        assert conn.execute(text("SELECT count(*) FROM reviewers")).scalar_one() == 2
    assert verify_password(new_password, stored)
