"""Confirmation checks for sensitive actions."""

import re
import threading

from schema import Action, Element, Observation

CONFIRMATION_KEYWORDS = (
    "send",
    "pay",
    "payment",
    "transfer",
    "delete",
    "remove",
    "submit",
    "confirm",
    "purchase",
    "buy",
    "password",
    "otp",
)
_KEYWORD_PATTERN = re.compile(r"\b(" + "|".join(CONFIRMATION_KEYWORDS) + r")\b", re.IGNORECASE)
_YES = re.compile(r"\b(yes|yeah|yep|confirm|confirmed|go ahead|sure|okay|ok)\b", re.IGNORECASE)
_NO = re.compile(r"\b(no|nope|don'?t|do not|cancel|stop|wait)\b", re.IGNORECASE)


def _target(action: Action, obs: Observation | None) -> Element | None:
    """Return the element the action targets, if any."""
    if obs is None or action.target_id is None:
        return None
    return next((element for element in obs.elements if element.id == action.target_id), None)


def needs_confirmation(action: Action, obs: Observation | None = None) -> bool:
    """Return whether an action requires explicit user confirmation.

    Triggers when the planner flags the action as sensitive, or when the button being
    clicked / the text being typed contains a sensitive word (Submit, Pay, Delete...).
    The planner's free-text thought is not scanned, so routine steps such as
    "submit the search" do not interrupt the user.
    """
    if action.action in {"done", "ask_user", "wait", "scroll"}:
        return False
    if action.is_sensitive:
        return True

    target = _target(action, obs)
    searchable = " ".join(
        value for value in (target.label if target else None, action.text) if value
    )
    return bool(_KEYWORD_PATTERN.search(searchable))


def build_prompt(action: Action, obs: Observation | None = None) -> str:
    """Build a clear spoken yes/no confirmation question."""
    target = _target(action, obs)
    if action.action == "type" and action.text:
        question = f"Do you want me to type {action.text}?"
    elif action.action == "click" and target is not None and target.label:
        question = f"Do you want me to press {target.label}?"
    elif action.thought:
        question = f"{action.thought.rstrip('.?')}. Should I go ahead?"
    else:
        question = f"Should I {action.action}?"
    return f"{question} Say yes or no."


def is_yes(answer: str) -> bool:
    """Return True only for a clear yes; any no-word wins."""
    if not answer or _NO.search(answer):
        return False
    return bool(_YES.search(answer))


def confirm_with_user(prompt: str, timeout: float = 8.0) -> bool:
    """Speak a prompt and wait up to `timeout` seconds for a spoken yes.

    Silence, a timeout, or any no-word means the action does NOT run.
    """
    from voice.stt import listen
    from voice.tts import speak

    speak(prompt)

    reply: list[str] = []

    def _listen() -> None:
        reply.append(listen())

    listener = threading.Thread(target=_listen, daemon=True)
    listener.start()
    listener.join(timeout=timeout)

    if listener.is_alive() or not reply:
        return False
    return is_yes(reply[0])
