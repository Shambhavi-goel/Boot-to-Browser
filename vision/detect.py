"""Detect clickable screen regions using YOLO or an OpenCV fallback."""

import os
from pathlib import Path

from PIL import Image

from vision.ocr import run_ocr

# Too many boxes make the screenshot unreadable and confuse the planner, so only
# the most useful MAX_BOXES are kept (override with MAX_BOXES in .env).
MAX_BOXES = int(os.getenv("MAX_BOXES", "60"))
MIN_SIDE_PX = 8  # boxes thinner than this are specks, not controls
MAX_REGION_FRACTION = 0.25  # shape boxes covering >25% of the screen are panels


def _iou(first: tuple[int, int, int, int], second: tuple[int, int, int, int]) -> float:
    """Calculate intersection-over-union for two boxes."""
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    if right <= left or bottom <= top:
        return 0.0

    intersection = (right - left) * (bottom - top)
    first_area = (first[2] - first[0]) * (first[3] - first[1])
    second_area = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / (first_area + second_area - intersection)


def _opencv_boxes(img: Image.Image) -> list[dict[str, object]]:
    """Find reasonably sized rectangular regions with Canny and contours."""
    import cv2
    import numpy as np

    array = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(array, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    boxes: list[dict[str, object]] = []
    width, height = img.size
    for contour in contours:
        x1, y1, box_width, box_height = cv2.boundingRect(contour)
        x2 = x1 + box_width
        y2 = y1 + box_height
        if box_width < 18 or box_height < 18:
            continue
        if box_width > width * 0.95 and box_height > height * 0.95:
            continue
        if box_width * box_height < 400:
            continue
        boxes.append({"bbox": (x1, y1, x2, y2), "kind": "region"})
    return boxes


def _merge_detections(detections: list[dict[str, object]]) -> list[dict[str, object]]:
    """Remove duplicate boxes using an IoU threshold."""
    merged: list[dict[str, object]] = []
    for detection in detections:
        bbox = detection["bbox"]
        if not isinstance(bbox, tuple):
            continue
        kept_boxes = [kept["bbox"] for kept in merged if isinstance(kept["bbox"], tuple)]
        if any(_iou(bbox, kept_box) > 0.5 for kept_box in kept_boxes):
            continue
        merged.append(detection)
    return merged


def _contains(outer: tuple[int, int, int, int], inner: tuple[int, int, int, int]) -> bool:
    """Return whether the inner box lies (almost) entirely inside the outer box."""
    pad = 3
    return (
        inner[0] >= outer[0] - pad
        and inner[1] >= outer[1] - pad
        and inner[2] <= outer[2] + pad
        and inner[3] <= outer[3] + pad
    )


def _area(box: tuple[int, int, int, int]) -> int:
    """Pixel area of a box."""
    return max(0, box[2] - box[0]) * max(0, box[3] - box[1])


def _same_centre(
    first: tuple[int, int, int, int], second: tuple[int, int, int, int], tolerance: int = 8
) -> bool:
    """Return whether two boxes share (almost) the same centre point."""
    return (
        abs((first[0] + first[2]) - (second[0] + second[2])) <= 2 * tolerance
        and abs((first[1] + first[3]) - (second[1] + second[3])) <= 2 * tolerance
    )


def _describe_regions(
    regions: list[dict[str, object]],
    texts: list[dict[str, object]],
    image_size: tuple[int, int],
) -> list[dict[str, object]]:
    """Name shape-only boxes from the text inside them and drop big containers.

    An outlined box with no text that is wide and short is almost always an empty
    input field, so it is labelled "empty text field" to help the planner.
    """
    width, height = image_size
    described: list[dict[str, object]] = []
    region_boxes = [r["bbox"] for r in regions if isinstance(r["bbox"], tuple)]
    for region in regions:
        bbox = region["bbox"]
        if not isinstance(bbox, tuple):
            continue
        x1, y1, x2, y2 = bbox
        # Edges of single letters: the OCR text box already covers them.
        if any(
            isinstance(text["bbox"], tuple) and _contains(text["bbox"], bbox) for text in texts
        ):
            continue
        # The drawing inside an icon button: same click point as the button around it.
        if any(
            _area(other) > 1.5 * _area(bbox)
            and _contains(other, bbox)
            and _same_centre(other, bbox)
            for other in region_boxes
        ):
            continue
        inside = [
            text for text in texts
            if isinstance(text["bbox"], tuple) and _contains(bbox, text["bbox"])
        ]
        # Large panels that wrap many texts are layout containers, not controls.
        if len(inside) >= 4 and (x2 - x1) * (y2 - y1) > 0.04 * width * height:
            continue

        box_width, box_height = x2 - x1, y2 - y1
        if inside:
            joined = " ".join(str(text.get("text", "")) for text in inside).strip()
            label = f"box containing: {joined[:50]}"
        elif box_width >= 4 * box_height and 16 <= box_height <= 70:
            label = "empty text field"
        else:
            label = str(region.get("kind", "region"))
        described.append({**region, "text": label})
    return described


def _priority(detection: dict[str, object]) -> int:
    """Rank how useful a box is to the planner (lower number = keep first).

    0: named controls (icons from YOLO, text fields, boxes with text inside)
    1: OCR text, which is usually a link, button label or heading
    2: unnamed shape regions, which are often just decoration
    """
    kind = detection.get("kind")
    if kind == "text":
        return 1
    if kind == "region" and detection.get("text") in (None, "", "region"):
        return 2
    return 0


def _filter_and_cap(
    detections: list[dict[str, object]],
    image_size: tuple[int, int],
    max_boxes: int = MAX_BOXES,
) -> list[dict[str, object]]:
    """Drop tiny and huge boxes, keep the best max_boxes, and number them in reading order."""
    width, height = image_size
    screen_area = width * height
    kept: list[dict[str, object]] = []
    for detection in detections:
        bbox = detection.get("bbox")
        if not isinstance(bbox, tuple) or len(bbox) != 4:
            continue
        box_width, box_height = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if box_width < MIN_SIDE_PX or box_height < MIN_SIDE_PX:
            continue
        # Large text blocks are fine (a paragraph to read); large shapes are panels.
        if (
            detection.get("kind") != "text"
            and box_width * box_height > MAX_REGION_FRACTION * screen_area
        ):
            continue
        kept.append(detection)

    # Keep the most useful boxes first; ties go to whatever is higher on screen.
    kept.sort(key=lambda item: (_priority(item), item["bbox"][1], item["bbox"][0]))
    kept = kept[:max_boxes]

    # Number boxes top-to-bottom, left-to-right, so the numbers on the screenshot
    # are easy to follow. Rows are 30 px bands of the box centre, so a row of
    # slightly uneven buttons still counts as one row.
    kept.sort(key=lambda item: ((item["bbox"][1] + item["bbox"][3]) // 60, item["bbox"][0]))
    return kept


def detect_elements(img: Image.Image) -> list[dict[str, object]]:
    """Detect elements, merging vision detections and OCR boxes."""
    detections: list[dict[str, object]] = []
    weights = Path("models") / "icon_detect.pt"

    if weights.is_file():
        try:
            from ultralytics import YOLO

            model = YOLO(str(weights))
            results = model.predict(source=img, imgsz=640, device="cpu", verbose=False)
            for result in results:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    kind = model.names.get(int(box.cls[0]), "icon")
                    detections.append(
                        {
                            "bbox": (int(x1), int(y1), int(x2), int(y2)),
                            "kind": str(kind),
                        }
                    )
        except Exception:
            detections.extend(_opencv_boxes(img))
    else:
        detections.extend(_opencv_boxes(img))

    texts = [
        {"bbox": ocr_box["bbox"], "kind": "text", "text": ocr_box["text"]}
        for ocr_box in run_ocr(img)
    ]
    detections = _describe_regions(detections, texts, img.size)

    # Text first, so the readable OCR box wins when a region duplicates it.
    return _filter_and_cap(_merge_detections(texts + detections), img.size)
