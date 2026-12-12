"""Startup check that Gemini is reachable before the co-pilot says it is ready.

Without this, a missing key or a wrong model name only shows up on the first task
as "I could not work out the next step", which is confusing on stage. The check
asks Gemini for the model's details (no tokens are used) and turns any failure into
one plain sentence that can be printed and spoken.
"""

import logging
import os

from dotenv import load_dotenv

from brain.planner import API_VERSION, DEFAULT_MODEL, is_model_not_found, pick_flash_model

logger = logging.getLogger("boot_to_browser")
CHECK_TIMEOUT_MS = 10_000


def _model_name() -> str:
    """Use the same model the planner will use."""
    return os.getenv("GEMINI_MODEL") or DEFAULT_MODEL


def _is_network_error(error: Exception) -> bool:
    """Recognise 'no internet' errors from httpx/requests without importing them."""
    if isinstance(error, (ConnectionError, TimeoutError)):
        return True
    name = type(error).__name__.lower()
    text = str(error).lower()
    return (
        "connect" in name
        or "timeout" in name
        or "getaddrinfo" in text
        or "name or service not known" in text
        or "network is unreachable" in text
    )


def _explain(error: Exception, model_name: str) -> str:
    """Turn a Gemini error into one sentence the user can act on."""
    if _is_network_error(error):
        return (
            "No internet connection, so Gemini cannot be reached. "
            "Connect to Wi-Fi or the hotspot."
        )

    code = getattr(error, "code", None) or getattr(error, "status_code", None)
    text = str(error).lower()
    if code == 404 or "not found" in text:
        if os.getenv("GEMINI_MODEL"):
            return (
                f"Gemini model {model_name} was not found. "
                "Leave GEMINI_MODEL blank in .env to use the default."
            )
        return "No Gemini Flash model is available to this API key. Check the key in AI Studio."
    if code in (401, 403) or "api key not valid" in text or "permission" in text:
        return "The Gemini API key was rejected. Check GEMINI_API_KEY in .env."
    if code == 429 or "resource_exhausted" in text or "quota" in text:
        return "The Gemini key is out of free quota for now. Switch to the backup key in .env."
    if code == 400 and "key" in text:
        return "The Gemini API key was rejected. Check GEMINI_API_KEY in .env."
    return f"Gemini check failed: {type(error).__name__}."


def check_gemini() -> tuple[bool, str]:
    """Return (ok, message). The message is short enough to speak aloud."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    model_name = _model_name()

    if not api_key or api_key.strip() in {"", "your_key_here"}:
        return False, "Gemini key missing. Add GEMINI_API_KEY to the .env file."

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(
            api_key=api_key,
            http_options=types.HttpOptions(api_version=API_VERSION, timeout=CHECK_TIMEOUT_MS),
        )
        try:
            client.models.get(model=model_name)
        except Exception as error:
            if not is_model_not_found(error):
                raise
            # The name is wrong or retired: switch to the newest Flash model instead.
            fallback = pick_flash_model(client)
            if not fallback:
                raise
            logger.warning("Model %s not found; using %s", model_name, fallback)
            os.environ["GEMINI_MODEL"] = fallback  # the planner reads this on every step
            return True, f"Gemini is ready, using {fallback} because {model_name} was not found."
    except Exception as error:  # every failure becomes a spoken sentence
        logger.warning("Gemini startup check failed: %r", error)
        return False, _explain(error, model_name)

    logger.info("Gemini startup check passed (model=%s)", model_name)
    return True, f"Gemini is ready, using {model_name}."


if __name__ == "__main__":
    ok, message = check_gemini()
    print(("OK: " if ok else "PROBLEM: ") + message)
    raise SystemExit(0 if ok else 1)
