import pytest

from revert_core.config import Settings


def test_defaults_match_spec_thresholds() -> None:
    s = Settings(_env_file=None)
    assert (s.edit_war.min_reverts, s.edit_war.min_users) == (3, 2)
    assert (s.edit_war.window_minutes, s.edit_war.cooldown_minutes) == (60, 120)
    assert (s.spike.min_edit_count, s.spike.min_z_score) == (5, 4.0)
    assert s.labeler.revert_horizon_hours == 48
    assert s.wikimedia.api_batch_size == 50


def test_nested_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REVERT_SPIKE__MIN_Z_SCORE", "3.5")
    assert Settings(_env_file=None).spike.min_z_score == 3.5


def test_user_agent_requires_contact_email() -> None:
    s = Settings(_env_file=None)
    with pytest.raises(ValueError):
        _ = s.wikimedia.user_agent
    s.wikimedia.contact_email = "you@example.com"  # .env.example placeholder
    with pytest.raises(ValueError):
        _ = s.wikimedia.user_agent
    s.wikimedia.contact_email = "dev@example.org"
    assert s.wikimedia.user_agent == (
        "Revert/0.1 (https://github.com/AnngadKhuranaa/wikipedia-vandalism-detector; "
        "dev@example.org)"
    )
