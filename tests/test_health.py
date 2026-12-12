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
def test_errors_become_plain_sentences(
    error: Exception, expected: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEMINI_MODEL", "gemini-x")
    assert expected in health._explain(error, "gemini-x")


def test_pick_flash_model_prefers_newest_stable_flash() -> None:
    from types import SimpleNamespace

    from brain.planner import pick_flash_model

    # The exact list Bhumi's key returned on 2026-12-12, plus a speech model.
    names = [
        "models/gemini-2.5-flash",
        "models/gemini-2.5-flash-lite",
        "models/gemini-2.5-flash-image",
        "models/gemini-3.1-flash-lite",
        "models/gemini-3.1-flash-image",
        "models/gemini-3.1-flash-lite-image",
        "models/gemini-3.5-flash",
        "models/gemini-3.5-flash-lite",
        "models/gemini-omni-flash-preview",
        "models/gemini-3.6-flash",
        "models/gemini-3.7-flash",
        "models/gemini-3.8-flash",
        "models/gemini-2.5-flash-preview-tts",
    ]
    client = SimpleNamespace(
        models=SimpleNamespace(
            list=lambda: [
                SimpleNamespace(name=n, supported_actions=["generateContent"]) for n in names
            ]
        )
    )
    assert pick_flash_model(client) == "gemini-3.8-flash"


def test_check_switches_to_fallback_when_model_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    import google.genai

    def _missing(model: str) -> None:
        raise _FakeApiError(404, f"Model is not found: models/{model}")

    fake_client = SimpleNamespace(
        models=SimpleNamespace(
            get=_missing,
            list=lambda: [
                SimpleNamespace(name="models/gemini-2.5-flash", supported_actions=None)
            ],
        )
    )
    monkeypatch.setattr(health, "load_dotenv", lambda: None)
    monkeypatch.setenv("GEMINI_API_KEY", "real-looking-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    monkeypatch.setattr(google.genai, "Client", lambda **_kwargs: fake_client)

    ok, message = health.check_gemini()

    assert ok and "gemini-2.5-flash" in message
    import os

    assert os.environ["GEMINI_MODEL"] == "gemini-2.5-flash"
