"""Tests for the Gemini startup check messages (no network used)."""

import pytest

from brain import health


class _FakeApiError(Exception):
    """Stands in for google.genai.errors.APIError, which carries an HTTP code."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def test_missing_key_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(health, "load_dotenv", lambda: None)
    monkeypatch.setenv("GEMINI_API_KEY", "your_key_here")

    ok, message = health.check_gemini()

    assert not ok
    assert "key missing" in message.lower()


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (_FakeApiError(404, "models/x is not found"), "was not found"),
        (_FakeApiError(400, "API key not valid. Please pass a valid API key."), "rejected"),
        (_FakeApiError(429, "RESOURCE_EXHAUSTED"), "backup key"),
        (ConnectionError("getaddrinfo failed"), "No internet"),
        (TimeoutError("timed out"), "No internet"),
    ],
)
def test_errors_become_plain_sentences(error: Exception, expected: str) -> None:
    assert expected in health._explain(error, "gemini-x")
