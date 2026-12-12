"""Startup sequence for the voice co-pilot and browser."""

from actions.browser import BrowserSession
from voice.tts import play_chime, speak


def run_boot_sequence(
    start_page: str = "https://www.google.com", announce: bool = True
) -> BrowserSession:
    """Open the browser, then play the chime and announce that the co-pilot is ready."""
    browser = BrowserSession()
    browser.start()
    browser.open(start_page)
    # Give the window a moment to appear in front before the first screenshot.
    browser.page.wait_for_timeout(1500)

    play_chime()
    if announce:
        speak("Co-pilot ready. Press F9 and tell me what to do.")
    return browser
