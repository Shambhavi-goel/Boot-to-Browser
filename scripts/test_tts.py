"""B4: check speech output, the offline fallback, and that Stop cuts speech quickly.

How to run (inside the venv, from the project folder):
    python scripts/test_tts.py

You should hear, in order:
  1. a chime
  2. "Co-pilot ready" (twice: the 2nd time comes from the cache, so it starts faster)
  3. a long paragraph that gets cut off after about 2 seconds (the Stop test)
  4. a sentence in the offline voice (Edge TTS is switched off on purpose)
Each check prints PASS or FAIL.
"""

import os
import sys
import time
from pathlib import Path

# Make "import voice..." work when this file is run as scripts/test_tts.py.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from utils.log_setup import setup_logging  # noqa: E402
from voice import tts  # noqa: E402

PARAGRAPH = (
    "Chandrayaan 3 is the third mission in India's lunar exploration programme. "
    "Its lander and rover touched down near the Moon's south pole in August 2023. "
    "India became the fourth country to land on the Moon, and the first near its south pole."
)


def check(name: str, passed: bool, detail: str = "") -> bool:
    """Print one PASS/FAIL line and return the result."""
    print(f"{'PASS' if passed else 'FAIL'}  {name}  {detail}")
    return passed


def main() -> None:
    """Run the four speech checks."""
    setup_logging()
    results: list[bool] = []

    # 1. Chime (generated in memory, no file needed).
    tts.play_chime()
    results.append(check("chime played", True, "(did you hear two short beeps?)"))

    # 2. Normal speech, then the same phrase again from the cache.
    started = time.perf_counter()
    tts.speak("Co-pilot ready")
    first = time.perf_counter() - started
    started = time.perf_counter()
    tts.speak("Co-pilot ready")
    second = time.perf_counter() - started
    # Real speech takes at least ~0.3 s to play; an instant return means nothing was heard.
    results.append(
        check("speech works", 0.3 < first < 10, f"first {first:.1f} s, cached {second:.1f} s")
    )

    # 3. Stop test: start a long paragraph, press "stop" after 2 s, time how fast it goes quiet.
    # Download the paragraph first, so Stop lands while it is actually playing (Stop
    # during a download already plays nothing; the download just finishes silently).
    tts._edge_speech(PARAGRAPH, tts._cache_path(PARAGRAPH, ".mp3"))
    tts.speak(PARAGRAPH, blocking=False)
    tts.speak("You should NOT hear this queued sentence.", blocking=False)
    time.sleep(2)
    stop_pressed = time.perf_counter()
    tts.stop_speaking()
    tts.wait_until_quiet(timeout=5)
    stop_time = time.perf_counter() - stop_pressed
    results.append(check("stop cuts speech within 1 s", stop_time < 1.0, f"({stop_time:.2f} s)"))

    # 4. Offline fallback: pretend Edge TTS (which needs internet) is down.
    original = tts._edge_speech
    tts._edge_speech = lambda _text, _target: False
    try:
        started = time.perf_counter()
        tts.speak("This is the offline voice. It works without internet.")
        took = time.perf_counter() - started
        results.append(check("offline fallback speaks", took > 0.5, f"({took:.1f} s)"))
    finally:
        tts._edge_speech = original

    print(f"\n{sum(results)}/{len(results)} checks passed")


if __name__ == "__main__":
    main()
