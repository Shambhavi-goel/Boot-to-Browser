"""Lightweight visual verification helpers."""

import numpy as np
from PIL import Image

# A pixel counts as changed when any colour channel moves by more than this.
PIXEL_DELTA = 40
# How many changed pixels mean "the screen reacted". Typing a short word changes
# thousands of pixels; a blinking text cursor changes only ~30, so it is ignored.
MIN_CHANGED_PIXELS = 120


def screen_changed(
    before_img: Image.Image,
    after_img: Image.Image,
    min_pixels: int = MIN_CHANGED_PIXELS,
) -> bool:
    """Return whether enough pixels changed between two screenshots.

    Counting changed pixels (instead of averaging the whole screen) catches small but
    real changes such as text typed into a field, a ticked box or a new message line.
    """
    if before_img.size != after_img.size:
        return True

    before = np.asarray(before_img.convert("RGB"), dtype=np.int16)
    after = np.asarray(after_img.convert("RGB"), dtype=np.int16)
    changed = np.abs(before - after).max(axis=2) > PIXEL_DELTA
    return int(changed.sum()) >= min_pixels
