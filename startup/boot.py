"""Startup sequence for the voice co-pilot and browser."""

from actions.browser import BrowserSession
from voice.tts import play_chime, speak


def run_boot_sequence(start_page: str = "https://www.google.com") -> BrowserSession:
    """Open the browser, then play the chime and announce that the co-pilot is ready."""
    browser = BrowserSession()
    browser.start()
    browser.open(start_page)

    play_chime()
    speak("Co-pilot ready. Press F9 and tell me what to do.")
    return browser
