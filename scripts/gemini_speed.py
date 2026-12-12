"""Time each Gemini Flash model your key can use, with a real agent-sized request.

Gemini models get slow or overloaded at different times of day. Run this before
rehearsing and before going on stage, then put the fastest working model in .env:
    GEMINI_MODEL=<fastest model>

Run from the project folder:
    python scripts/gemini_speed.py            # every Flash model, 2 tries each
    python scripts/gemini_speed.py --tries 3  # more tries for steadier numbers
"""

import argparse
import os
import sys
import time
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from dotenv import load_dotenv  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from brain import planner  # noqa: E402
from brain.prompts import SYSTEM_PROMPT  # noqa: E402
from schema import Action  # noqa: E402

PROMPT = (
    "Goal: Open Wikipedia and search for Chandrayaan 3\n"
    "Last 5 steps:\nnone\n"
    "Elements:\n1: Search Wikipedia\n2: empty text field\n3: Search\n4: Main page"
)


def _test_image() -> Image.Image:
    """The newest screenshot in logs/, or a simple drawn page if there is none."""
    shots = sorted((PROJECT_DIR / "logs").glob("obs_*.png"), key=lambda p: p.stat().st_mtime)
    if shots:
        with Image.open(shots[-1]) as image:
            return image.convert("RGB")
    image = Image.new("RGB", (1280, 720), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((400, 300, 880, 350), outline="black", width=3)
    draw.text((410, 315), "Search Wikipedia", fill="gray")
    return image


def _flash_models(client) -> list[str]:
    """All plain Flash models, newest first (same rules as the planner's fallback)."""
    names: list[str] = []
    while True:
        name = planner.pick_flash_model(client, exclude=tuple(names))
        if not name:
            return names
        names.append(name)


def _time_model(client, model: str, image: Image.Image) -> tuple[float | None, str]:
    """Return (seconds, note) for one request; seconds is None if it failed."""
    from google.genai import types

    started = time.perf_counter()
    try:
        response = client.models.generate_content(
            model=model,
            contents=[PROMPT, image],
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=Action,
                thinking_config=planner._thinking_config(model),
            ),
        )
        Action.model_validate_json(response.text or "")
        return time.perf_counter() - started, "ok"
    except Exception as error:  # show the reason, keep testing the others
        reason = " ".join(str(error).split())[:90]
        return None, f"{type(error).__name__}: {reason}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Find the fastest Gemini Flash model now")
    parser.add_argument("--tries", type=int, default=2, help="requests per model")
    args = parser.parse_args()

    os.chdir(PROJECT_DIR)
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or api_key == "your_key_here":
        print("PROBLEM: GEMINI_API_KEY is missing in .env")
        return

    client = planner._get_client(api_key)
    image = _test_image()
    models = _flash_models(client)
    print(f"Testing {len(models)} models, {args.tries} tries each.")
    print(f"Thinking level: {planner.THINKING_LEVEL}\n")

    best: tuple[float, str] | None = None
    for model in models:
        times: list[float] = []
        note = "ok"
        for _ in range(args.tries):
            seconds, note = _time_model(client, model, image)
            if seconds is None:
                break
            times.append(seconds)
        if len(times) == args.tries:
            average = sum(times) / len(times)
            print(f"  {model:<28} {average:5.1f} s   ({', '.join(f'{t:.1f}' for t in times)})")
            if best is None or average < best[0]:
                best = (average, model)
        else:
            print(f"  {model:<28}  FAILED  {note}")

    if best:
        print(f"\nFastest working model: {best[1]} ({best[0]:.1f} s per step).")
        print(f"Put this line in .env:  GEMINI_MODEL={best[1]}")
    else:
        print("\nNo model answered. Check the internet connection and try again in a minute.")


if __name__ == "__main__":
    main()
