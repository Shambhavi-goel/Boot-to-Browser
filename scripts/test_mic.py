"""B2: check that the microphone and speech recognition work (no Gemini needed).

How to run (inside the venv, from the project folder):
    python scripts/test_mic.py              # one round of the 4 test phrases
    python scripts/test_mic.py --rounds 3   # repeat 3 times for a better score

For each phrase: press Enter, say the phrase, then stay quiet. Recording stops
by itself after a short silence. The script prints what Whisper heard, how long
transcription took, and a final score.

Speed tip: set WHISPER_DEVICE=cuda in .env to use the NVIDIA GPU. If that fails,
the script falls back to the CPU automatically and says so.
"""

import argparse
import os
import re
import sys
import time
from pathlib import Path

# Make "import voice..." work when this file is run as scripts/test_mic.py.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

from utils.log_setup import setup_logging  # noqa: E402
from voice import stt  # noqa: E402

# The phrases the demo depends on: a goal, a search, the safety "yes", and "stop".
TEST_PHRASES = ["open google", "search for weather", "yes", "stop"]


def _words(text: str) -> list[str]:
    """Lower-case a transcript and keep only its words (drops punctuation)."""
    return re.findall(r"[a-z0-9']+", text.lower())


def is_match(expected: str, heard: str) -> bool:
    """A phrase counts as correct when every expected word was heard."""
    heard_words = set(_words(heard))
    return all(word in heard_words for word in _words(expected))


def main() -> None:
    """Record each test phrase, transcribe it, and print a score."""
    parser = argparse.ArgumentParser(description="Microphone + Whisper test")
    parser.add_argument("--rounds", type=int, default=1, help="how many times to repeat")
    args = parser.parse_args()
    setup_logging()

    # 1. Load the speech model once and time it (the first load downloads it).
    print(
        f"Loading Whisper '{os.getenv('WHISPER_MODEL', 'base')}' "
        f"(WHISPER_DEVICE={os.getenv('WHISPER_DEVICE', 'cpu')}) ..."
    )
    started = time.perf_counter()
    model = stt._get_model()
    device = getattr(getattr(model, "model", None), "device", "unknown")
    print(f"Model ready in {time.perf_counter() - started:.1f} s on {device}\n")

    # 2. Ask for each phrase, record, transcribe, and check it.
    results: list[tuple[str, str, bool, int]] = []
    for round_number in range(1, args.rounds + 1):
        print(f"--- Round {round_number} of {args.rounds} ---")
        for phrase in TEST_PHRASES:
            input(f'Press Enter, then say: "{phrase}" ')
            audio = stt.record()
            started = time.perf_counter()
            segments, _ = model.transcribe(audio, vad_filter=True)
            heard = " ".join(segment.text for segment in segments).strip()
            elapsed_ms = round((time.perf_counter() - started) * 1000)
            correct = is_match(phrase, heard)
            results.append((phrase, heard, correct, elapsed_ms))
            mark = "OK  " if correct else "MISS"
            print(f"  {mark} heard: {heard!r}  ({elapsed_ms} ms)")

    # 3. Summary: accuracy and average transcription time.
    correct_count = sum(1 for result in results if result[2])
    average_ms = sum(result[3] for result in results) / max(1, len(results))
    print(f"\nScore: {correct_count}/{len(results)} correct, "
          f"average transcription {average_ms:.0f} ms")
    if correct_count < len(results):
        print("Tip: use a headset mic, speak a little slower, or try WHISPER_MODEL=small.")


if __name__ == "__main__":
    main()
