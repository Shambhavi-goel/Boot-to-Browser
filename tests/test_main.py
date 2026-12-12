"""Mocked tests for the voice and text entry point."""

import sys

import pytest

import main


@pytest.fixture(autouse=True)
def _gemini_ok(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip the real Gemini startup check in these tests."""
    monkeypatch.setattr(main, "check_gemini", lambda: (True, "Gemini is ready"))


def test_text_mode_stops_early_when_gemini_check_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A missing key is spoken once and no task is attempted."""
    spoken: list[str] = []
    ran: list[str] = []
    monkeypatch.setattr(main, "check_gemini", lambda: (False, "Gemini key missing."))
    monkeypatch.setattr(main, "run_task", lambda goal: ran.append(goal))
    monkeypatch.setattr(main, "speak", lambda text, **_kwargs: spoken.append(text))
    monkeypatch.setattr(sys, "argv", ["main.py", "--text", "Open browser"])

    main.main()

    assert spoken == ["Gemini key missing."]
    assert ran == []


def test_text_mode_runs_task_and_speaks_status(monkeypatch: pytest.MonkeyPatch) -> None:
    """The --text flag runs one task without starting voice hardware."""
    spoken: list[str] = []
    monkeypatch.setattr(main, "run_task", lambda goal: {"status": "done", "steps": 1})
    monkeypatch.setattr(main, "speak", lambda text, **_kwargs: spoken.append(text))
    monkeypatch.setattr(main, "start_killswitch", lambda **_kwargs: None)
    monkeypatch.setattr(main, "stop_killswitch", lambda: None)
    monkeypatch.setattr(sys, "argv", ["main.py", "--text", "Open browser", "--no-browser"])

    main.main()

    assert spoken == ["Done."]


def test_status_messages() -> None:
    """End-of-task messages speak answers, questions and cancellations."""
    assert main._status_message({"status": "done", "message": "It is sunny."}) == "It is sunny."
    assert main._status_message({"status": "cancelled"}) == "Okay, I cancelled that."
    assert main._status_message({"status": "needs_user", "message": "Sign in?"}) == "Sign in?"
    assert main._status_message({"status": "failed"}).startswith("I'm stuck")
    assert "Task saved" in main._status_message({"status": "aborted"})


def test_voice_loop_handles_exit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Voice mode exits cleanly when push-to-talk returns quit."""
    started: list[str] = []
    stopped: list[str] = []
    spoken: list[str] = []

    monkeypatch.setattr(main, "start_killswitch", lambda: started.append("started"))
    monkeypatch.setattr(main, "stop_killswitch", lambda: stopped.append("stopped"))
    monkeypatch.setattr(main, "listen_push_to_talk", lambda _key: "quit")
    monkeypatch.setattr(main, "speak", lambda text, **_kwargs: spoken.append(text))
    monkeypatch.setattr("startup.boot.run_boot_sequence", lambda: main.speak("Co-pilot ready"))
    monkeypatch.setattr(sys, "argv", ["main.py"])

    main.main()

    assert started == ["started"]
    assert stopped == ["stopped"]
    assert spoken[:2] == ["Co-pilot ready", "Goodbye"]


def test_voice_loop_handles_task_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    """A task exception speaks a short error and continues until exit."""
    transcripts = iter(["Open browser", "quit"])
    spoken: list[str] = []

    monkeypatch.setattr(main, "start_killswitch", lambda: None)
    monkeypatch.setattr(main, "stop_killswitch", lambda: None)
    monkeypatch.setattr(main, "listen_push_to_talk", lambda _key: next(transcripts))
    monkeypatch.setattr(
        main, "run_task", lambda _goal: (_ for _ in ()).throw(RuntimeError("failed"))
    )
    monkeypatch.setattr(main, "speak", lambda text, **_kwargs: spoken.append(text))
    monkeypatch.setattr(
        "startup.boot.run_boot_sequence",
        lambda: main.speak("Co-pilot ready"),
    )
    monkeypatch.setattr(sys, "argv", ["main.py"])

    main.main()

    assert "Sorry, that task failed" in spoken
    assert "Goodbye" in spoken
