"""Gemini-backed action planning for the vision-guided agent loop.

Uses Google's current `google-genai` SDK with structured output: Gemini is given the
Action schema and must return JSON that matches it, so replies always parse.
"""

import json
import logging
import os
import time
from typing import Any

from dotenv import load_dotenv
from PIL import Image
from pydantic import ValidationError

from brain.prompts import SYSTEM_PROMPT, build_user_prompt
from schema import Action, Observation, StepRecord

logger = logging.getLogger("boot_to_browser")
load_dotenv()

DEFAULT_MODEL = "gemini-flash-latest"
# google-genai 3.x calls Gemini's "v1" API by default, where shortcut names such as
# gemini-flash-latest do not exist. "v1beta" has them and every feature we use.
API_VERSION = "v1beta"
REQUEST_TIMEOUT_MS = 20_000  # a healthy Flash reply takes a few seconds
_SKIP_MODEL_WORDS = ("lite", "tts", "image", "live", "audio", "embedding", "exp", "learnlm")
_FALLBACK_ACTION = Action(
    action="ask_user",
    thought="I could not decide what to do next",
    text="I could not work out the next step. Could you rephrase the goal?",
)
_client: Any | None = None
_tried_models: set[str] = set()  # models that were not found or overloaded this run
_client_key: str | None = None


def _strip_markdown_fence(text: str) -> str:
    """Strip a surrounding Markdown JSON fence when present."""
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 2:
            lines = lines[1:]
            if lines and lines[-1].strip() == "```":
                lines = lines[:-1]
            return "\n".join(lines).strip()
    return stripped


def _is_rate_limit(error: Exception) -> bool:
    """Detect common HTTP 429 and quota/rate-limit exceptions."""
    status_code = getattr(error, "status_code", None)
    code = getattr(error, "code", None)
    message = str(error).lower()
    return (
        status_code == 429
        or code == 429
        or "429" in message
        or "rate limit" in message
        or "resource_exhausted" in message
    )


def _get_client(api_key: str) -> Any:
    """Create the Gemini client once and reuse it for every step."""
    global _client, _client_key
    if _client is None or _client_key != api_key:
        from google import genai
        from google.genai import types

        _client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version=API_VERSION, timeout=REQUEST_TIMEOUT_MS),
        )
        _client_key = api_key
    return _client


def is_model_not_found(error: Exception) -> bool:
    """Return whether Gemini rejected the model name (HTTP 404)."""
    code = getattr(error, "code", None) or getattr(error, "status_code", None)
    return code == 404 or "not found" in str(error).lower()


def _version_key(name: str) -> tuple[int, ...]:
    """Turn 'models/gemini-2.5-flash' into (2, 5) so newer models sort higher."""
    import re

    return tuple(int(part) for part in re.findall(r"\d+", name.split("/")[-1])[:3])


def pick_flash_model(client: Any, exclude: tuple[str, ...] = ()) -> str | None:
    """Pick the newest plain Flash model this key can use, or None.

    Stable models beat previews; lite, speech, image and experimental models are skipped.
    """
    candidates: list[str] = []
    for model in client.models.list():
        name = str(getattr(model, "name", "") or "")
        short = name.split("/")[-1].lower()
        actions = getattr(model, "supported_actions", None) or []
        if "flash" not in short or any(word in short for word in _SKIP_MODEL_WORDS):
            continue
        if actions and "generateContent" not in actions:
            continue
        if name.split("/")[-1] in exclude:
            continue
        candidates.append(name.split("/")[-1])
    if not candidates:
        return None
    candidates.sort(key=lambda name: ("preview" not in name, _version_key(name)), reverse=True)
    return candidates[0]


# Gemini 3 models "think" before answering. For picking one click that took 20-30 s
# a step and hit timeouts, so thinking is kept low (GEMINI_THINKING=minimal/low/medium/high).
THINKING_LEVEL = os.getenv("GEMINI_THINKING", "low").strip().upper()
_thinking_supported = True


def _thinking_config(model_name: str) -> Any | None:
    """Return the thinking setting for this model, or None to use Gemini's default."""
    from google.genai import types

    if not _thinking_supported or not THINKING_LEVEL:
        return None
    if "gemini-2" in model_name:
        # Gemini 2.x uses a token budget instead of levels; 0 turns thinking off.
        return types.ThinkingConfig(thinking_budget=0)
    return types.ThinkingConfig(thinking_level=THINKING_LEVEL)


def _generate_once(client: Any, model_name: str, prompt: str, image: Image.Image) -> str:
    """Call Gemini once, forcing a JSON reply that matches the Action schema."""
    global _thinking_supported
    from google.genai import types

    def _call(thinking: Any | None) -> str:
        response = client.models.generate_content(
            model=model_name,
            contents=[prompt, image],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=Action,
                thinking_config=thinking,
            ),
        )
        return str(response.text or "")

    thinking = _thinking_config(model_name)
    try:
        return _call(thinking)
    except Exception as error:
        code = getattr(error, "code", None) or getattr(error, "status_code", None)
        if thinking is None or code != 400 or "think" not in str(error).lower():
            raise
        # This model does not accept the thinking setting: stop sending it.
        logger.warning("Model %s rejected the thinking setting; using its default", model_name)
        _thinking_supported = False
        return _call(None)


def _is_temporary_server_error(error: Exception) -> bool:
    """Gemini was busy or too slow (HTTP 500/503/504): worth one more try."""
    if isinstance(error, TimeoutError) or "timeout" in type(error).__name__.lower():
        return True  # our own 30 s limit ran out (httpx ReadTimeout)
    code = getattr(error, "code", None) or getattr(error, "status_code", None)
    text = str(error).upper()
    return code in (500, 503, 504) or "DEADLINE_EXCEEDED" in text or "UNAVAILABLE" in text


def _generate(client: Any, model_name: str, prompt: str, image: Image.Image) -> str:
    """Generate content, retrying once when Gemini is rate limited, busy or too slow."""
    try:
        return _generate_once(client, model_name, prompt, image)
    except Exception as error:
        if _is_rate_limit(error):
            logger.warning("Gemini rate limit encountered; retrying once")
        elif _is_temporary_server_error(error):
            logger.warning("Gemini was busy or timed out (%s); retrying once", error)
        else:
            raise
        time.sleep(2)
        return _generate_once(client, model_name, prompt, image)


def plan(goal: str, obs: Observation, history: list[StepRecord]) -> Action:
    """Choose the next action from the goal, annotated screenshot, and history."""
    started = time.perf_counter()
    api_key = os.getenv("GEMINI_API_KEY")
    model_name = os.getenv("GEMINI_MODEL") or DEFAULT_MODEL

    if not api_key or api_key == "your_key_here":
        logger.error("GEMINI_API_KEY is missing; set it in .env")
        return _FALLBACK_ACTION.model_copy(deep=True)

    try:
        client = _get_client(api_key)
        prompt = build_user_prompt(goal, obs.elements, history)

        with Image.open(obs.image_path) as opened:
            image = opened.convert("RGB")

        last_error: Exception | str | None = None
        # Up to 2 tries for a valid reply, plus 1 extra if the model name has to change.
        for attempt in range(3):
            attempt_prompt = prompt
            if last_error is not None:
                attempt_prompt = f"{prompt}\nPrevious response error: {last_error}"

            try:
                raw_text = _generate(client, model_name, attempt_prompt, image)
                cleaned = _strip_markdown_fence(raw_text)
                action = Action.model_validate(json.loads(cleaned))
                logger.info(
                    "brain.plan_latency_ms=%d action=%s target=%s thought=%s",
                    round((time.perf_counter() - started) * 1000),
                    action.action,
                    action.target_id,
                    action.thought,
                )
                return action
            except (json.JSONDecodeError, ValidationError) as error:
                logger.warning("Gemini response validation failed (attempt %d)", attempt + 1)
                if last_error is not None:
                    break  # second invalid reply: give up
                last_error = error
            except Exception as error:
                fallback = None
                if is_model_not_found(error) or _is_temporary_server_error(error):
                    # Name not found, or still overloaded after the retry: use another model.
                    fallback = pick_flash_model(client, exclude=(model_name, *_tried_models))
                    _tried_models.add(model_name)
                if fallback and fallback != model_name:
                    logger.warning(
                        "Model %s failed (%s); switching to %s", model_name, error, fallback
                    )
                    os.environ["GEMINI_MODEL"] = fallback  # use it for the rest of this run
                    model_name = fallback
                    continue
                logger.exception("Gemini planning request failed (model=%s)", model_name)
                break
    except Exception:
        logger.exception("Gemini planner could not initialize")

    logger.info("brain.plan_latency_ms=%d", round((time.perf_counter() - started) * 1000))
    return _FALLBACK_ACTION.model_copy(deep=True)
