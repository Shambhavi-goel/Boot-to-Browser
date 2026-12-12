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
REQUEST_TIMEOUT_MS = 30_000
_FALLBACK_ACTION = Action(
    action="ask_user",
    thought="I could not decide what to do next",
    text="I could not work out the next step. Could you rephrase the goal?",
)
_client: Any | None = None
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
            http_options=types.HttpOptions(timeout=REQUEST_TIMEOUT_MS),
        )
        _client_key = api_key
    return _client


def _generate_once(client: Any, model_name: str, prompt: str, image: Image.Image) -> str:
    """Call Gemini once, forcing a JSON reply that matches the Action schema."""
    from google.genai import types

    response = client.models.generate_content(
        model=model_name,
        contents=[prompt, image],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=Action,
        ),
    )
    return str(response.text or "")


def _generate(client: Any, model_name: str, prompt: str, image: Image.Image) -> str:
    """Generate content, retrying once when Gemini reports rate limiting."""
    try:
        return _generate_once(client, model_name, prompt, image)
    except Exception as error:
        if not _is_rate_limit(error):
            raise
        logger.warning("Gemini rate limit encountered; retrying once")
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

        last_error: Exception | str = "No valid JSON response"
        for attempt in range(2):
            attempt_prompt = prompt
            if attempt == 1:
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
                last_error = error
                logger.warning("Gemini response validation failed (attempt %d)", attempt + 1)
            except Exception:
                logger.exception("Gemini planning request failed (model=%s)", model_name)
                break
    except Exception:
        logger.exception("Gemini planner could not initialize")

    logger.info("brain.plan_latency_ms=%d", round((time.perf_counter() - started) * 1000))
    return _FALLBACK_ACTION.model_copy(deep=True)
