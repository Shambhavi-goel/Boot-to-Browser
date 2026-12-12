"""Tests for prompt building and Gemini-backed planning."""

from types import SimpleNamespace

from PIL import Image

from brain.planner import plan
from brain.prompts import build_user_prompt
from schema import Action, Element, Observation, StepRecord


class _FakeResponse:
    """Minimal Gemini response mock."""

    def __init__(self, text: str) -> None:
        self.text = text


class _FakeModels:
    """Mock of client.models with a configurable response sequence."""

    def __init__(self, responses: list[str]) -> None:
        self.responses = [_FakeResponse(text) for text in responses]
        self.calls: list[list[object]] = []
        self.configs: list[object] = []

    def generate_content(self, model: str, contents: list[object], config: object) -> _FakeResponse:
        """Return the next mocked response."""
        self.calls.append(contents)
        self.configs.append(config)
        if len(self.calls) > len(self.responses):
            return self.responses[-1]
        return self.responses[len(self.calls) - 1]


def _observation(tmp_path, elements: list[Element] | None = None) -> Observation:
    """Create a synthetic annotated screenshot and observation."""
    image_path = tmp_path / "annotated.png"
    Image.new("RGB", (320, 180), "white").save(image_path)
    return Observation(
        image_path=str(image_path),
        elements=elements or [Element(id=1, bbox=(10, 20, 100, 80), label="Submit")],
        screen_size=(320, 180),
    )


def _mock_gemini(monkeypatch, responses: list[str]) -> _FakeModels:
    """Install a mocked google-genai client and environment."""
    import brain.planner as planner

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("GEMINI_MODEL", "test-model")
    fake_models = _FakeModels(responses)
    monkeypatch.setattr(planner, "_get_client", lambda _key: SimpleNamespace(models=fake_models))
    return fake_models


def test_build_user_prompt_is_compact() -> None:
    """The prompt includes the goal, last five steps, and element IDs."""
    elements = [Element(id=2, bbox=(1, 2, 3, 4), label="Search")]
    history = [
        StepRecord(
            step=1,
            action=Action(thought="Search", action="click", target_id=2),
            success=True,
            latency_ms={"plan": 100},
        )
    ]

    prompt = build_user_prompt("Open the page", elements, history)

    assert "Goal: Open the page" in prompt
    assert "1: click" in prompt
    assert "2: Search" in prompt


def test_plan_valid_json(monkeypatch, tmp_path) -> None:
    """A valid JSON response becomes an Action."""
    model = _mock_gemini(
        monkeypatch,
        ['{"thought":"Click submit","action":"click","target_id":1}'],
    )
    action = plan("Submit", _observation(tmp_path), [])

    assert action.action == "click"
    assert action.target_id == 1
    assert len(model.calls) == 1


def test_plan_fenced_json(monkeypatch, tmp_path) -> None:
    """Markdown fences are stripped before Pydantic validation."""
    _mock_gemini(
        monkeypatch,
        ['```json\n{"thought":"Wait","action":"wait"}\n```'],
    )

    action = plan("Wait", _observation(tmp_path), [])

    assert action.action == "wait"


def test_plan_retries_malformed_then_fixed(monkeypatch, tmp_path) -> None:
    """Malformed output causes one retry with the validation error appended."""
    model = _mock_gemini(
        monkeypatch,
        ["not json", '{"thought":"Done","action":"done","goal_complete":true}'],
    )

    action = plan("Finish", _observation(tmp_path), [])

    assert action.action == "done"
    assert action.goal_complete is True
    assert len(model.calls) == 2


def test_plan_total_failure_returns_ask_user(monkeypatch, tmp_path) -> None:
    """Two invalid responses return the safe fallback action."""
    _mock_gemini(monkeypatch, ["bad", "still bad"])

    action = plan("Unknown", _observation(tmp_path), [])

    assert action.action == "ask_user"
    assert action.text


def test_plan_requests_structured_json(monkeypatch, tmp_path) -> None:
    """Gemini is asked for JSON matching the Action schema."""
    model = _mock_gemini(monkeypatch, ['{"thought":"Wait","action":"wait"}'])

    plan("Wait", _observation(tmp_path), [])

    config = model.configs[0]
    assert config.response_mime_type == "application/json"
    assert config.response_schema is Action


def test_plan_without_api_key_asks_user(monkeypatch, tmp_path) -> None:
    """A missing API key returns the safe fallback without calling Gemini."""
    monkeypatch.setenv("GEMINI_API_KEY", "")

    action = plan("Anything", _observation(tmp_path), [])

    assert action.action == "ask_user"


_VALID = '{"thought": "Clicking Submit", "action": "click", "target_id": 1}'


class _ServerError(Exception):
    """Stands in for google.genai.errors.ServerError."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def test_planner_asks_gemini_3_for_low_thinking(monkeypatch, tmp_path) -> None:
    """Thinking is turned down so each step answers in seconds, not 20-30 s."""
    fake = _mock_gemini(monkeypatch, [_VALID])
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")

    plan("Submit the form", _observation(tmp_path), [])

    thinking = fake.configs[0].thinking_config
    assert thinking is not None and str(thinking.thinking_level).upper().endswith("LOW")


def test_planner_retries_once_after_gemini_timeout(monkeypatch, tmp_path) -> None:
    """A 504 DEADLINE_EXCEEDED gets one more try instead of failing the step."""
    import brain.planner as planner

    fake = _mock_gemini(monkeypatch, [_VALID])
    original = fake.generate_content
    calls: list[int] = []

    def _flaky(**kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise _ServerError(504, "504 DEADLINE_EXCEEDED")
        return original(**kwargs)

    fake.generate_content = _flaky
    monkeypatch.setattr(planner.time, "sleep", lambda _seconds: None)

    action = plan("Submit the form", _observation(tmp_path), [])

    assert action.action == "click" and len(calls) == 2


def test_planner_drops_thinking_if_model_rejects_it(monkeypatch, tmp_path) -> None:
    """An older model that refuses the thinking setting still gets an answer."""
    import brain.planner as planner

    fake = _mock_gemini(monkeypatch, [_VALID])
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    monkeypatch.setattr(planner, "_thinking_supported", True)
    original = fake.generate_content

    def _picky(**kwargs):
        if kwargs["config"].thinking_config is not None:
            raise _ServerError(400, "Thinking level is not supported for this model.")
        return original(**kwargs)

    fake.generate_content = _picky

    action = plan("Submit the form", _observation(tmp_path), [])

    assert action.action == "click"
    assert planner._thinking_supported is False


def test_planner_switches_model_when_overloaded(monkeypatch, tmp_path) -> None:
    """503 'high demand' twice on one model: the next step uses another Flash model."""
    import brain.planner as planner

    fake = _mock_gemini(monkeypatch, [_VALID])
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")
    monkeypatch.setattr(planner.time, "sleep", lambda _seconds: None)
    monkeypatch.setattr(planner, "_tried_models", set())
    fake.list = lambda: [
        SimpleNamespace(name="models/gemini-3.8-flash", supported_actions=None),
        SimpleNamespace(name="models/gemini-3.7-flash", supported_actions=None),
    ]
    original = fake.generate_content
    used: list[str] = []

    def _busy(**kwargs):
        used.append(kwargs["model"])
        if kwargs["model"] == "gemini-3.8-flash":
            raise _ServerError(503, "503 UNAVAILABLE. high demand")
        return original(**kwargs)

    fake.generate_content = _busy

    action = plan("Submit the form", _observation(tmp_path), [])

    assert action.action == "click"
    assert used == ["gemini-3.8-flash", "gemini-3.8-flash", "gemini-3.7-flash"]
    import os

    assert os.environ["GEMINI_MODEL"] == "gemini-3.7-flash"


def test_our_own_read_timeout_counts_as_busy() -> None:
    """httpx ReadTimeout (our 20 s limit) is retried / switched like a 504."""
    from brain.planner import _is_temporary_server_error

    class ReadTimeout(Exception):
        pass

    assert _is_temporary_server_error(ReadTimeout("The read operation timed out"))
    assert not _is_temporary_server_error(ValueError("bad input"))


def test_speed_script_lists_flash_models_newest_first() -> None:
    from scripts.gemini_speed import _flash_models

    names = ["gemini-2.5-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite", "gemini-3.7-flash"]
    client = SimpleNamespace(
        models=SimpleNamespace(
            list=lambda: [
                SimpleNamespace(name=f"models/{n}", supported_actions=None) for n in names
            ]
        )
    )
    assert _flash_models(client) == ["gemini-3.8-flash", "gemini-3.7-flash", "gemini-2.5-flash"]
