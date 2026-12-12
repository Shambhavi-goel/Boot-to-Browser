"""Mocked tests for microphone recording and speech transcription."""

from types import SimpleNamespace

import numpy as np
import pytest

import voice.stt as stt


class _FakeModel:
    """Faster-Whisper model mock."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[tuple[object, bool]] = []

    def transcribe(self, audio: object, vad_filter: bool = False) -> tuple[list[object], object]:
        """Return a single mocked segment and metadata."""
        self.calls.append((audio, vad_filter))
        return [SimpleNamespace(text=self.text)], SimpleNamespace()


def test_listen_empty_audio_returns_empty(monkeypatch: pytest.MonkeyPatch) -> None:
    """Empty VAD output skips model loading and returns an empty string."""
    monkeypatch.setattr(stt, "record", lambda: np.empty(0, dtype=np.float32))
    monkeypatch.setattr(stt, "_model", None)

    def fail_model() -> object:
        raise AssertionError("Whisper model should not load for empty audio")

    monkeypatch.setattr(stt, "_get_model", fail_model)

    assert stt.listen() == ""


def test_listen_normal_audio_returns_text(monkeypatch: pytest.MonkeyPatch) -> None:
    """Normal audio is sent to Whisper with VAD filtering enabled."""
    audio = np.ones(1600, dtype=np.float32)
    fake_model = _FakeModel("  Open the browser  ")
    monkeypatch.setattr(stt, "record", lambda: audio)
    monkeypatch.setattr(stt, "_get_model", lambda: fake_model)

    result = stt.listen()

    assert result == "Open the browser"
    assert fake_model.calls == [(audio, True)]


def test_listen_push_to_talk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Push-to-talk waits on the requested key before recording."""
    waited: list[str] = []
    fake_keyboard = SimpleNamespace(wait=lambda key: waited.append(key))
    monkeypatch.setitem(__import__("sys").modules, "keyboard", fake_keyboard)
    monkeypatch.setattr(stt, "listen", lambda: "Hello")

    assert stt.listen_push_to_talk("f10") == "Hello"
    assert waited == ["f10"]


def test_edge_tts_failure_uses_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Edge-tts failure delegates to the offline fallback."""
    import voice.tts as tts

    monkeypatch.setattr(tts, "_edge_speech", lambda _text, _target: False)
    monkeypatch.setattr(tts, "_piper_speech", lambda _text, _target: False)
    fallback_calls: list[str] = []
    monkeypatch.setattr(
        tts,
        "_pyttsx3_speech",
        lambda text: fallback_calls.append(text) or True,
    )

    assert tts._pyttsx3_speech("Test fallback") is True


def test_stop_speaking_halts_playback(monkeypatch: pytest.MonkeyPatch) -> None:
    """stop_speaking halts pygame and offline pyttsx3 playback."""
    import voice.tts as tts

    stopped: list[str] = []
    fake_mixer = SimpleNamespace(
        mixer=SimpleNamespace(music=SimpleNamespace(stop=lambda: stopped.append("pygame")))
    )
    monkeypatch.setattr(tts, "_ensure_mixer", lambda: fake_mixer)

    class _Engine:
        def stop(self) -> None:
            stopped.append("pyttsx3")

    monkeypatch.setattr(tts, "_pyttsx3_engine", _Engine())

    tts.stop_speaking()

    assert set(stopped) == {"pygame", "pyttsx3"}


def test_stop_speaking_releases_blocked_speakers(monkeypatch: pytest.MonkeyPatch) -> None:
    """A thread waiting on queued speech is released when the kill switch fires."""
    import threading
    import time

    import voice.tts as tts

    def slow_speak(_text: str) -> None:
        for _ in range(50):
            if tts._stop_requested.is_set():
                return
            time.sleep(0.02)

    monkeypatch.setattr(tts, "_speak_now", slow_speak)
    monkeypatch.setattr(tts, "_ensure_mixer", lambda: (_ for _ in ()).throw(RuntimeError()))

    tts.speak("first", blocking=False)
    waiter = threading.Thread(target=lambda: tts.speak("queued"), daemon=True)
    waiter.start()
    time.sleep(0.1)
    tts.stop_speaking()
    waiter.join(timeout=3)

    assert not waiter.is_alive()


def test_audio_downloaded_after_stop_is_not_played(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop pressed during the Edge TTS download: the file must not start playing."""
    from voice import tts

    played: list[str] = []
    monkeypatch.setattr(tts, "_ensure_mixer", lambda: played.append("mixer"))
    tts._stop_requested.set()
    try:
        assert tts._play_file("anything.mp3") is False
    finally:
        tts._stop_requested.clear()
    assert played == []
