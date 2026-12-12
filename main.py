"""Voice-driven command-line entry point for the autonomous agent."""

import argparse
import logging
import os
from pathlib import Path

# Run from the project folder even when started by Task Scheduler (whose working
# directory is C:\Windows\System32), so logs/, models/ and .env are found.
os.chdir(Path(__file__).resolve().parent)

from brain.health import check_gemini  # noqa: E402
from graph import RECURSION_LIMIT, agent_graph  # noqa: E402
from safety.killswitch import (  # noqa: E402
    is_aborted,
    reset_abort,
    start_killswitch,
    stop_killswitch,
)
from safety.log import save_task_state  # noqa: E402
from utils.log_setup import setup_logging  # noqa: E402
from voice.stt import listen_push_to_talk  # noqa: E402
from voice.tts import speak  # noqa: E402

logger = logging.getLogger("boot_to_browser")


def run_task(goal: str) -> dict[str, object]:
    """Run one goal through the agent graph and return summary information."""
    reset_abort()
    initial_state = {
        "goal": goal,
        "history": [],
        "observation": None,
        "action": None,
        "step_count": 0,
        "retry_count": 0,
        "status": "running",
        "stage_latency_ms": {},
    }
    final_state = agent_graph.invoke(initial_state, config={"recursion_limit": RECURSION_LIMIT})
    if final_state.get("status") == "aborted":
        save_task_state(goal, "aborted", final_state.get("history", []))

    latencies: dict[str, int] = {}
    for record in final_state.get("history", []):
        for stage, latency in record.latency_ms.items():
            latencies.setdefault(stage, 0)
            latencies[stage] += latency

    return {
        "status": final_state.get("status", "failed"),
        "steps": final_state.get("step_count", 0),
        "latencies": latencies,
        "message": final_state.get("final_message", ""),
    }


def _status_message(result: dict[str, object]) -> str:
    """Translate a task result into what the co-pilot says at the end."""
    status = result.get("status")
    message = str(result.get("message") or "").strip()
    if status == "done":
        return message or "Done."
    if status == "needs_user":
        return message or "I need your help to continue."
    if status == "cancelled":
        return "Okay, I cancelled that."
    if status == "aborted":
        # The kill switch already said "Stopped."; the mouse fail-safe did not.
        return "Task saved." if is_aborted() else "Stopped. Task saved."
    return "I'm stuck. Please try saying it a different way."


def _announce(result: dict[str, object]) -> None:
    """Speak the end-of-task message, if any."""
    message = _status_message(result)
    if message:
        speak(message)


def _run_text_mode(goal: str, open_browser: bool = True) -> None:
    """Run one typed goal. Opens the co-pilot browser first so the agent does not act
    on the PowerShell window, and enables Ctrl+Shift+X like voice mode."""
    start_killswitch(listen_for_voice=False)
    browser = None
    try:
        if open_browser:
            from startup.boot import run_boot_sequence

            browser = run_boot_sequence(announce=False)
        _announce(run_task(goal))
        if browser is not None:
            input("Press Enter here to close the co-pilot browser...")
    except Exception:
        logger.exception("Text task failed")
        speak("Sorry, that task failed")
    finally:
        stop_killswitch()
        if browser is not None:
            try:
                browser.close()
            except Exception:
                logger.exception("Could not close the browser")


def main() -> None:
    """Run one text goal or start the voice command loop."""
    parser = argparse.ArgumentParser(description="Boot-to-Browser agent")
    parser.add_argument("--text", help="Run one typed goal and exit")
    parser.add_argument(
        "--no-browser",
        action="store_true",
        help="with --text: act on the current screen instead of opening the co-pilot browser",
    )
    parser.add_argument(
        "--check", action="store_true", help="Only check the Gemini key, model and internet"
    )
    args = parser.parse_args()
    setup_logging()

    # Catch a missing key, wrong model name or no internet before the first task.
    gemini_ok, gemini_message = check_gemini()
    print(("OK: " if gemini_ok else "PROBLEM: ") + gemini_message)
    if args.check:
        raise SystemExit(0 if gemini_ok else 1)

    if args.text:
        if not gemini_ok:
            speak(gemini_message)
            return
        _run_text_mode(args.text, open_browser=not args.no_browser)
        return

    start_killswitch()
    from startup.boot import run_boot_sequence

    browser = run_boot_sequence()
    if not gemini_ok:
        # Keep listening (the user can still say "exit"), but say why tasks will fail.
        speak(gemini_message)

    try:
        while True:
            try:
                goal = listen_push_to_talk("f9")
                if not goal:
                    continue

                if goal.lower().strip() in {"exit", "quit"}:
                    speak("Goodbye")
                    return

                speak("Okay.", blocking=False)
                _announce(run_task(goal))
            except Exception:
                logger.exception("Voice task failed")
                speak("Sorry, that task failed")
    finally:
        stop_killswitch()
        try:
            browser.close()
        except Exception:
            logger.exception("Could not close the browser")


if __name__ == "__main__":
    main()
