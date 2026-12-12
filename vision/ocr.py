"""Lazy OCR for captured screen images.

Speed matters: reading every line of text on a busy screen took 30-40 seconds on a
laptop CPU. Finding where text is takes well under a second; reading it is the slow
part, and the long lines (paragraphs) are what make it slow. So we:
  1. find every text box (fast),
  2. read only the short ones: buttons, links, labels, field hints,
  3. keep long lines as boxes labelled "text line". Gemini reads paragraphs from the
     screenshot itself, so nothing is lost for "read me the first paragraph".
"""

import logging
import os
from typing import Any

from PIL import Image

logger = logging.getLogger("boot_to_browser")
_engine: Any | None = None

# Text wider than this (in the 1280 px model image) is a sentence, not a control.
SHORT_TEXT_MAX_WIDTH = int(os.getenv("OCR_SHORT_TEXT_PX", "420"))
MAX_TEXTS_TO_READ = int(os.getenv("OCR_MAX_READ", "40"))
MIN_CONFIDENCE = 0.5
LONG_TEXT_LABEL = "text line"


def _get_engine() -> Any:
    """Load the RapidOCR engine once on first use."""
    global _engine
    if _engine is None:
        from rapidocr_onnxruntime import RapidOCR

        _engine = RapidOCR()
    return _engine


def _bbox(points: Any) -> tuple[int, int, int, int]:
    """Turn four corner points into (x1, y1, x2, y2)."""
    xs = [int(point[0]) for point in points]
    ys = [int(point[1]) for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _fast_ocr(engine: Any, array: Any) -> list[dict[str, object]]:
    """Find all text boxes, but only read the short ones."""
    boxes, _ = engine.text_detector(array)
    if boxes is None or len(boxes) == 0:
        return []
    boxes = engine.sorted_boxes(boxes)

    # Read the narrowest boxes first (buttons, links, labels), up to MAX_TEXTS_TO_READ.
    widths = [(_bbox(points)[2] - _bbox(points)[0], index) for index, points in enumerate(boxes)]
    narrow = [index for width, index in sorted(widths) if width <= SHORT_TEXT_MAX_WIDTH]
    short_ids = sorted(narrow[:MAX_TEXTS_TO_READ])

    readings: dict[int, tuple[str, float]] = {}
    if short_ids:
        crops = engine.get_crop_img_list(array, [boxes[i] for i in short_ids])
        results, _ = engine.text_recognizer(crops)
        for index, (text, confidence) in zip(short_ids, results, strict=False):
            readings[index] = (str(text), float(confidence))

    detections: list[dict[str, object]] = []
    for index, points in enumerate(boxes):
        if index in readings:
            text, confidence = readings[index]
            if confidence < MIN_CONFIDENCE or not text.strip():
                continue
        else:
            text, confidence = LONG_TEXT_LABEL, 1.0
        detections.append({"text": text, "bbox": _bbox(points), "conf": confidence})
    return detections


def _full_ocr(engine: Any, array: Any) -> list[dict[str, object]]:
    """Read every text box (slow); used only if the fast path is unavailable."""
    result, _ = engine(array)
    if not result:
        return []
    return [
        {"text": str(text), "bbox": _bbox(points), "conf": float(confidence)}
        for points, text, confidence in result
    ]


def run_ocr(img: Image.Image) -> list[dict[str, object]]:
    """Run OCR and return text, bounding boxes, and confidences."""
    import numpy as np

    engine = _get_engine()
    array = np.asarray(img.convert("RGB"))
    try:
        return _fast_ocr(engine, array)
    except Exception:  # a RapidOCR version without these parts: read everything
        logger.warning("Fast OCR unavailable; reading all text", exc_info=True)
        return _full_ocr(engine, array)
