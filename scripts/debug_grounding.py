"""S3: check that the mouse lands on the box the planner picks.

If Windows display scaling (125%, 150%) makes the screenshot and the mouse use
different pixel sizes, every click lands in the wrong place even though Gemini chose
the right box. This script finds that problem before the demo.

What it does:
1. Compares the screenshot size with the size pyautogui uses for the mouse.
2. Waits a few seconds so you can bring the browser to the front.
3. Takes one observation (the same numbered boxes the agent sees).
4. Saves logs/grounding_check.png: the real screenshot with a red cross where the
   mouse would go for every box. Open it and check each cross sits on its control.
5. Glides the mouse over a few boxes (no clicking) while printing their numbers,
   then asks you how many were wrong.

Run it from the project folder:
    python scripts/debug_grounding.py                # hover over boxes 1-10
    python scripts/debug_grounding.py --boxes 3,7,12 # hover over chosen boxes
    python scripts/debug_grounding.py --no-hover     # only save the picture
"""

import argparse
import sys
import time
from pathlib import Path

# Make "import vision" work when the script is run as scripts/debug_grounding.py.
PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from PIL import ImageDraw  # noqa: E402

from schema import Element, Observation  # noqa: E402


def _centre(element: Element) -> tuple[int, int]:
    """Same centre the agent clicks (see actions/desktop.py)."""
    x1, y1, x2, y2 = element.bbox
    return (x1 + x2) // 2, (y1 + y2) // 2


def check_scaling(screen_size: tuple[int, int], mouse_size: tuple[int, int]) -> str | None:
    """Return a warning if the screenshot and the mouse disagree on screen size."""
    if screen_size == mouse_size:
        return None
    scale_x = screen_size[0] / mouse_size[0]
    return (
        f"Screenshot is {screen_size[0]}x{screen_size[1]} but the mouse thinks the screen is "
        f"{mouse_size[0]}x{mouse_size[1]} (about {scale_x:.2f}x). Clicks will miss. "
        "Fix: Settings > Display > Scale = 100%, or run Python with DPI awareness."
    )


def save_crosshair_image(obs: Observation, real_image, out_path: Path) -> None:
    """Draw every box and a cross at its click point on the full-size screenshot."""
    canvas = real_image.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for element in obs.elements:
        x1, y1, x2, y2 = element.bbox
        cx, cy = _centre(element)
        draw.rectangle((x1, y1, x2, y2), outline=(64, 220, 255), width=2)
        draw.line((cx - 10, cy, cx + 10, cy), fill=(255, 0, 0), width=3)
        draw.line((cx, cy - 10, cx, cy + 10), fill=(255, 0, 0), width=3)
        draw.rectangle((x1, max(0, y1 - 18), x1 + 30, y1), fill=(0, 0, 0))
        draw.text((x1 + 3, max(0, y1 - 17)), str(element.id), fill=(255, 255, 255))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def _parse_boxes(text: str | None, elements: list[Element]) -> list[Element]:
    """Pick the boxes to hover over: the given numbers, or the first 10."""
    if not text:
        return elements[:10]
    wanted = {int(part) for part in text.split(",") if part.strip().isdigit()}
    return [element for element in elements if element.id in wanted]


def main() -> None:
    parser = argparse.ArgumentParser(description="Check that clicks land on the right box")
    parser.add_argument("--boxes", help="Comma-separated box numbers to hover, e.g. 3,7,12")
    parser.add_argument("--delay", type=int, default=5, help="Seconds to switch windows")
    parser.add_argument("--no-hover", action="store_true", help="Do not move the mouse")
    args = parser.parse_args()

    import os

    os.chdir(PROJECT_DIR)

    import pyautogui

    from vision import marks

    # 1. Scaling check.
    screen = marks.grab_screen()
    mouse_size = tuple(pyautogui.size())
    warning = check_scaling(screen.size, mouse_size)
    print(f"Screenshot size: {screen.size[0]}x{screen.size[1]}")
    print(f"Mouse screen size: {mouse_size[0]}x{mouse_size[1]}")
    print("PROBLEM: " + warning if warning else "OK: sizes match.")

    # 2. Time to switch to the browser.
    print(f"\nSwitch to the browser now. Capturing in {args.delay} seconds...")
    time.sleep(args.delay)

    # 3. One observation, the same as the agent's.
    real_image = marks.grab_screen()
    obs = marks.observe()
    print(f"\nFound {len(obs.elements)} boxes. Numbered screenshot: {obs.image_path}")
    for element in obs.elements:
        print(f"  {element.id:>3}: {element.label[:70]}")

    # 4. Picture with the click points.
    out_path = Path("logs") / "grounding_check.png"
    save_crosshair_image(obs, real_image, out_path)
    print(f"\nClick points saved to {out_path}. Each red cross should sit on its control.")

    if args.no_hover:
        return

    # 5. Hover tour (never clicks). Moving the mouse to a corner stops it.
    chosen = _parse_boxes(args.boxes, obs.elements)
    print("\nWatch the pointer. It will rest on each box for 1.5 seconds (no clicks).")
    time.sleep(1)
    pyautogui.FAILSAFE = True
    for element in chosen:
        x, y = _centre(element)
        print(f"  -> box {element.id}: {element.label[:50]}")
        pyautogui.moveTo(x, y, duration=0.4)
        landed = tuple(pyautogui.position())
        if abs(landed[0] - x) > 3 or abs(landed[1] - y) > 3:
            print(f"     pointer ended at {landed}, expected {(x, y)}")
        time.sleep(1.5)

    if not chosen:
        print("No matching boxes to hover over.")
        return
    answer = input(f"\nHow many of the {len(chosen)} boxes did the pointer MISS? ").strip()
    missed = int(answer) if answer.isdigit() else 0
    hit = max(0, len(chosen) - missed)
    print(f"Grounding check: {hit}/{len(chosen)} correct ({100 * hit / len(chosen):.0f}%).")
    if missed:
        print("If the misses are all shifted the same way, it is display scaling (see step 1).")
        print("If only some miss, the box itself is wrong: look at logs/grounding_check.png.")


if __name__ == "__main__":
    main()
