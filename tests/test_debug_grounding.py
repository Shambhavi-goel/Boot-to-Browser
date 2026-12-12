"""Tests for the S3 click-alignment helpers (no mouse or screen needed)."""

from pathlib import Path

from PIL import Image

from schema import Element, Observation
from scripts.debug_grounding import check_scaling, save_crosshair_image


def test_scaling_ok_when_sizes_match() -> None:
    assert check_scaling((1920, 1080), (1920, 1080)) is None


def test_scaling_warns_on_windows_125_percent() -> None:
    warning = check_scaling((1920, 1080), (1536, 864))
    assert warning is not None and "1.25x" in warning


def test_crosshair_image_is_saved(tmp_path: Path) -> None:
    obs = Observation(
        image_path="unused.png",
        elements=[Element(id=1, bbox=(10, 30, 110, 60), label="Search")],
        screen_size=(200, 100),
    )
    out = tmp_path / "check.png"
    save_crosshair_image(obs, Image.new("RGB", (200, 100), "white"), out)
    image = Image.open(out)
    assert image.size == (200, 100)
    assert image.getpixel((60, 45)) == (255, 0, 0)  # cross at the click point
