"""MediaWiki compare client (etiquette, cache, retries) and diff sanitising."""

from __future__ import annotations

import asyncio

import httpx2
import pytest

from api.diffs import DiffUnavailableError, MediaWikiDiffs, sanitize_diff
from revert_core.config import ApiSettings, WikimediaSettings

ROWS = (
    '<tr><td colspan="2" class="diff-lineno">Line 1:</td></tr>'
    '<tr><td class="diff-marker" data-marker="\u2212"></td>'  # MediaWiki uses U+2212
    '<td class="diff-deletedline" onclick="steal()"><div>old <del class="diffchange">x</del>'
    '<script>alert(1)</script><a href="javascript:alert(1)">link</a>'
    "<img src=x onerror=alert(1)><style>body{}</style></div></td></tr>"
)
WM = WikimediaSettings(
    contact_email="maintainer@revert.dev", backoff_initial_seconds=0.001, backoff_max_seconds=0.01
)


def test_sanitize_keeps_diff_structure_and_strips_active_content() -> None:
    html = sanitize_diff(ROWS)
    assert html.startswith('<table class="diff"><tbody><tr><td colspan="2" class="diff-lineno">')
    assert 'data-marker="\u2212"' in html
    assert '<del class="diffchange">x</del>' in html
    for bad in ("<script", "onclick", "javascript:", "<a ", "<img", "onerror", "<style"):
        assert bad not in html
    assert "link" in html  # link text survives, the link does not


def run_diffs(
    handler: object, cfg: ApiSettings | None = None, wm: WikimediaSettings = WM
) -> tuple[MediaWikiDiffs, list[httpx2.Request]]:
    seen: list[httpx2.Request] = []

    def record(request: httpx2.Request) -> httpx2.Response:
        seen.append(request)
        return handler(request)  # type: ignore[operator, no-any-return]

    http = httpx2.AsyncClient(
        transport=httpx2.MockTransport(record), headers={"User-Agent": wm.user_agent}
    )
    return MediaWikiDiffs(wm, cfg or ApiSettings(), http=http), seen


def ok(_: httpx2.Request) -> httpx2.Response:
    return httpx2.Response(200, json={"compare": {"body": ROWS}})


def test_request_params_user_agent_and_cache() -> None:
    diffs, seen = run_diffs(ok)

    async def scenario() -> None:
        first = await diffs.diff_html(10, 11)
        assert first == await diffs.diff_html(10, 11)  # cached
        await diffs.diff_html(11, 12)

    asyncio.run(scenario())
    assert len(seen) == 2
    params = dict(seen[0].url.params)
    assert params["action"] == "compare"
    assert (params["fromrev"], params["torev"]) == ("10", "11")
    assert params["maxlag"] == "5"
    assert seen[0].headers["user-agent"].startswith("Revert/0.1 (")


def test_retries_on_503_and_maxlag_then_succeeds() -> None:
    responses = iter(
        [
            httpx2.Response(503),
            httpx2.Response(200, json={"error": {"code": "maxlag", "info": "lagged"}}),
            httpx2.Response(200, json={"compare": {"body": ROWS}}),
        ]
    )
    diffs, seen = run_diffs(lambda _: next(responses))
    assert "diff-lineno" in asyncio.run(diffs.diff_html(1, 2))
    assert len(seen) == 3


def test_gives_up_after_max_retries() -> None:
    diffs, seen = run_diffs(lambda _: httpx2.Response(429), ApiSettings(diff_max_retries=1))
    with pytest.raises(DiffUnavailableError, match="giving up after 2 attempts"):
        asyncio.run(diffs.diff_html(1, 2))
    assert len(seen) == 2


@pytest.mark.parametrize(
    "response",
    [
        httpx2.Response(200, json={"error": {"code": "nosuchrevid", "info": "x"}}),
        httpx2.Response(404),
        httpx2.Response(200, json={"compare": {}}),
    ],
)
def test_non_retryable_errors(response: httpx2.Response) -> None:
    diffs, seen = run_diffs(lambda _: response)
    with pytest.raises(DiffUnavailableError):
        asyncio.run(diffs.diff_html(1, 2))
    assert len(seen) == 1


def test_missing_contact_email_is_a_diff_error_not_a_crash() -> None:
    diffs = MediaWikiDiffs(WikimediaSettings(contact_email=""), ApiSettings())
    with pytest.raises(DiffUnavailableError, match="CONTACT_EMAIL"):
        asyncio.run(diffs.diff_html(1, 2))
