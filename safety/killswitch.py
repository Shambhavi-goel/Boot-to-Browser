"""Thread-safe application abort state and interrupt listeners."""

import logging
import re
import time
from threading import Event, Lock, Thread

logger = logging.getLogger("boot_to_browser")
_STOP_WORDS = re.compile(r"\b(stop|halt|cancel)\b", re.IGNORECASE)

_abort_lock = Lock()
_aborted = False
_listening = False
_listener_stop = Event()
_listener_thread: Thread | None = None
_hotkey_handle: object | None = None


def is_aborted() -> bool:
    """Return whether a global abort has been requested."""
    with _abort_lock:
        return _aborted


def trigger_abort() -> None:
    """Stop speech and set the global abort flag."""
    global _aborted
    with _abort_lock:
        _aborted = True

    try:
        from voice.tts import stop_speaking

        stop_speaking()
    except (ImportError, AttributeError):
        pass

    try:
        from voice.tts import speak

        # Non-blocking: this runs inside the keyboard hook thread.
        speak("Stopped.", blocking=False)
    except (ImportError, AttributeError):
        pass


def reset_abort() -> None:
    """Clear the global abort state."""
    global _aborted
    with _abort_lock:
        _aborted = False


def is_stop_command(reply: str) -> bool:
    """Return whether a transcript is a short spoken stop command like "stop"."""
    words = reply.strip().split()
    return 0 < len(words) <= 4 and bool(_STOP_WORDS.search(reply))


def _spoken_stop_listener() -> None:
    """Keep listening for a short spoken "stop" and abort each time it is heard."""
    try:
        import sounddevice  # noqa: F401

        from voice.stt import listen
    except ImportError:
        return

    while not _listener_stop.is_set():
        try:
            reply = listen()
        except Exception:
            logger.exception("Spoken stop listener error")
            time.sleep(1)
            continue

        if is_stop_command(reply):
            logger.info("Spoken stop command heard: %s", reply)
            trigger_abort()
            time.sleep(1)


def start_killswitch(listen_for_voice: bool = True) -> None:
    """Start the Ctrl+Shift+X hotkey and (optionally) the spoken-stop listener."""
    global _hotkey_handle, _listener_thread, _listening

    if listen_for_voice and not _listening:
        _listening = True
        _listener_stop.clear()
        _listener_thread = Thread(target=_spoken_stop_listener, daemon=True)
        _listener_thread.start()

    try:
        import keyboard

        _hotkey_handle = keyboard.add_hotkey("ctrl+shift+x", trigger_abort)
    except ImportError:
        pass


def stop_killswitch() -> None:
    """Stop both kill-switch listening mechanisms."""
    global _hotkey_handle, _listener_thread, _listening

    _listener_stop.set()
    _listener_thread = None
    _listening = False

    if _hotkey_handle is not None:
        try:
            import keyboard

            keyboard.remove_hotkey(_hotkey_handle)
        except (ImportError, AttributeError):
            pass
        _hotkey_handle = None
