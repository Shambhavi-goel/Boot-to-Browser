"""Tests for confirmation, kill-switch, and action logging safety modules."""

from PIL import Image

import graph
import safety.log as action_log
from safety.gate import build_prompt, confirm_with_user, is_yes, needs_confirmation
from safety.killswitch import is_aborted, is_stop_command, reset_abort, trigger_abort
from schema import Action, Element, Observation


def _obs_with(label: str) -> Observation:
    """Observation containing one element with the given label."""
    return Observation(
        image_path="unused.png",
        elements=[Element(id=1, bbox=(0, 0, 10, 10), label=label)],
        screen_size=(100, 100),
    )


def test_sensitive_keyword_detection() -> None:
    """Sensitive flags, sensitive button labels and typed text require confirmation."""
    flagged = Action(thought="Do normal task", action="click", is_sensitive=True)
    assert needs_confirmation(flagged) is True
    submit = Action(thought="Clicking submit", action="click", target_id=1)
    assert needs_confirmation(submit, _obs_with("Submit")) is True
    assert needs_confirmation(Action(thought="x", action="press", text="delete")) is True
    assert needs_confirmation(Action(thought="Open menu", action="click")) is False
    # Routine wording in the planner's thought does not trigger the gate.
    search = Action(thought="Submit the search", action="click", target_id=1)
    assert needs_confirmation(search, _obs_with("Search")) is False


def test_yes_no_parsing() -> None:
    """Only a clear yes confirms; any no-word cancels."""
    assert is_yes("Yes.") is True
    assert is_yes("yeah go ahead") is True
    assert is_yes("No.") is False
    assert is_yes("yes, no wait") is False
    assert is_yes("") is False


def test_prompt_names_the_button() -> None:
    """The spoken question names the button about to be pressed."""
    submit = Action(thought="Clicking submit", action="click", target_id=1)
    assert build_prompt(submit, _obs_with("Submit")) == (
        "Do you want me to press Submit? Say yes or no."
    )


def test_confirm_with_user_no_reply(monkeypatch) -> None:
    """Empty confirmation replies are denied."""
    monkeypatch.setattr("voice.speak", lambda _text: None, raising=False)
    monkeypatch.setattr("voice.stt.listen", lambda: "")
    monkeypatch.setattr("voice.tts.speak", lambda _text: None)

    assert confirm_with_user("Continue? Say confirm.") is False


def test_confirm_with_user_accepts_confirm(monkeypatch) -> None:
    """A reply containing confirm is accepted."""
    monkeypatch.setattr("voice.tts.speak", lambda _text: None)
    monkeypatch.setattr("voice.stt.listen", lambda: "Yes, confirm")

    assert confirm_with_user("Continue? Say confirm.") is True


def test_abort_flag_toggles() -> None:
    """Trigger and reset update the thread-safe abort flag."""
    reset_abort()
    assert is_aborted() is False
    trigger_abort()
    assert is_aborted() is True
    reset_abort()
    assert is_aborted() is False


def test_action_log_round_trip(monkeypatch, tmp_path) -> None:
    """Action records append and round-trip through JSONL helpers."""
    log_path = tmp_path / "actions.jsonl"
    monkeypatch.setattr(action_log, "ACTION_LOG", log_path)
    action = Action(thought="Click submit", action="click", target_id=1)

    action_log.log_action(1, action, True, {"act": 25})
    action_log.log_action(2, action, False, {"act": 30})

    records = action_log.read_recent(2)

    assert len(records) == 2
    assert records[-1]["result"] is False
    assert "click" in action_log.summarize_for_speech(2)


def test_graph_ends_when_confirmation_denied(monkeypatch, tmp_path) -> None:
    """Denied sensitive confirmation prevents act and ends the graph."""
    from safety.killswitch import reset_abort

    reset_abort()
    image_path = tmp_path / "screen.png"
    Image.new("RGB", (320, 180), "white").save(image_path)
    observation = Observation(
        image_path=str(image_path),
        elements=[Element(id=1, bbox=(20, 20, 100, 80), label="Delete")],
        screen_size=(320, 180),
    )

    monkeypatch.setattr(graph, "observe", lambda: observation)
    monkeypatch.setattr(
        graph,
        "plan",
        lambda _goal, _obs, _history: Action(
            thought="Delete these files",
            action="press",
            text="delete",
            is_sensitive=True,
        ),
    )
    monkeypatch.setattr(graph, "confirm_with_user", lambda _prompt: False)
    monkeypatch.setattr(graph, "log_action", lambda *_args: None)
    monkeypatch.setattr(graph, "execute", lambda *_args: (_ for _ in ()).throw(AssertionError()))
    monkeypatch.setattr(graph, "speak", lambda *_args, **_kwargs: None)

    initial = {
        "goal": "Delete files",
        "history": [],
        "observation": None,
        "action": None,
        "step_count": 0,
        "retry_count": 0,
        "status": "running",
        "stage_latency_ms": {},
    }

    final = graph.agent_graph.invoke(initial)

    assert final["status"] == "cancelled"
    assert final["step_count"] == 0


def test_stop_command_detection() -> None:
    """Only short utterances containing a stop word count as a stop command."""
    assert is_stop_command("Stop.") is True
    assert is_stop_command("stop it now") is True
    assert is_stop_command("") is False
    assert is_stop_command("Stopped.") is False
    assert is_stop_command("search wikipedia for the nearest bus stop") is False


def test_confirmation_times_out_without_running(monkeypatch) -> None:
    """If the user stays silent past the timeout, the answer is no."""
    import time

    monkeypatch.setattr("voice.tts.speak", lambda _text: None)
    monkeypatch.setattr("voice.stt.listen", lambda: (time.sleep(1), "yes")[1])

    assert confirm_with_user("Submit? Say yes or no.", timeout=0.2) is False


def test_confirm_rejects_no_and_unrelated(monkeypatch) -> None:
    """'No' and unrelated speech never confirm."""
    monkeypatch.setattr("voice.tts.speak", lambda _text: None)
    for reply in ["No.", "what's the weather", "hmm"]:
        monkeypatch.setattr("voice.stt.listen", lambda reply=reply: reply)
        assert confirm_with_user("Submit? Say yes or no.") is False


def test_stop_saves_task_state(monkeypatch, tmp_path) -> None:
    """Stopping a task writes the goal and progress to last_task.json."""
    import json

    from schema import StepRecord

    monkeypatch.setattr(action_log, "LAST_TASK", tmp_path / "last_task.json")
    history = [
        StepRecord(
            step=1,
            action=Action(thought="Click search", action="click", target_id=3),
            success=True,
            latency_ms={"act": 10},
        )
    ]

    path = action_log.save_task_state("Search Wikipedia", "aborted", history)
    saved = json.loads(path.read_text(encoding="utf-8"))

    assert saved["goal"] == "Search Wikipedia"
    assert saved["steps_completed"] == 1
    assert saved["steps"][0]["action"]["target_id"] == 3
