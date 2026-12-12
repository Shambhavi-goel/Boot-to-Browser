"""Synthetic tests for vision capture, detection, and Set-of-Mark output."""

from pathlib import Path

import pytest
from PIL import Image, ImageDraw, ImageFont

from vision.capture import resize_for_model


def _synthetic_image(width: int = 640, height: int = 360) -> Image.Image:
    """Create an image containing two rectangular clickable regions."""
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 50, 180, 110), outline="black", width=4)
    draw.rectangle((260, 180, 430, 250), outline="black", width=4)

    try:
        font = ImageFont.truetype("arial.ttf", 18)
    except OSError:
        font = ImageFont.load_default()
    draw.text((55, 65), "Submit", fill="black", font=font)
    return image


def test_resize_for_model_preserves_aspect_ratio_and_scale() -> None:
    """Wide images are resized and report their scale."""
    image = _synthetic_image(width=2560, height=1440)

    resized, scale = resize_for_model(image, max_width=1280)

    assert resized.size == (1280, 720)
    assert scale == 0.5


def test_resize_for_model_keeps_small_image() -> None:
    """Images below the limit are copied unchanged."""
    image = _synthetic_image()

    resized, scale = resize_for_model(image)

    assert resized.size == image.size
    assert scale == 1.0
    assert resized is not image


def test_detect_elements_finds_rectangles(monkeypatch: pytest.MonkeyPatch) -> None:
    """The Canny fallback finds synthetic rectangular regions."""
    monkeypatch.setattr("vision.detect.run_ocr", lambda _image: [])
    from vision.detect import detect_elements

    detections = detect_elements(_synthetic_image())

    assert detections
    assert all("bbox" in detection and "kind" in detection for detection in detections)


def test_observe_marks_elements_and_scales_coordinates(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Observe writes a marked image and scales model boxes to real pixels."""
    image = _synthetic_image(width=1920, height=1080)
    monkeypatch.chdir(tmp_path)

    monkeypatch.setattr("vision.marks.grab_screen", lambda: image)
    monkeypatch.setattr(
        "vision.marks.resize_for_model",
        lambda image, _max_width=1280: (
            image.resize((1280, 720)),
            2 / 3,
        ),
    )
    monkeypatch.setattr(
        "vision.marks.detect_elements",
        lambda _img: [
            {"bbox": (40, 50, 180, 110), "kind": "button", "text": "Submit"},
            {"bbox": (260, 180, 430, 250), "kind": "region"},
        ],
    )

    from vision.marks import observe

    observation = observe()

    assert observation.screen_size == (1920, 1080)
    assert len(observation.elements) == 2
    assert observation.elements[0].bbox == (60, 75, 270, 165)
    assert observation.elements[0].label == "Submit"
    assert Path(observation.image_path).is_file()


def test_filter_and_cap_drops_specks_and_panels_and_caps() -> None:
    """Tiny boxes and screen-sized shapes go; text stays; at most max_boxes are kept."""
    from vision.detect import _filter_and_cap

    detections: list[dict[str, object]] = [
        {"bbox": (0, 0, 5, 5), "kind": "region"},  # speck
        {"bbox": (0, 0, 1000, 600), "kind": "region"},  # panel
        {"bbox": (0, 100, 1000, 600), "kind": "text", "text": "long paragraph"},
        {"bbox": (100, 10, 300, 40), "kind": "region", "text": "empty text field"},
    ]
    detections += [
        {"bbox": (10, 200 + i * 30, 60, 220 + i * 30), "kind": "region"} for i in range(80)
    ]

    kept = _filter_and_cap(detections, (1280, 720), max_boxes=10)

    assert len(kept) == 10
    texts = [item.get("text") for item in kept]
    assert "long paragraph" in texts and "empty text field" in texts
    assert all(item["bbox"] not in {(0, 0, 5, 5), (0, 0, 1000, 600)} for item in kept)
    # Numbered in reading order: top of the screen first.
    rows = [(item["bbox"][1] + item["bbox"][3]) // 60 for item in kept]
    assert rows == sorted(rows)


def test_letter_edges_and_icon_drawings_are_not_separate_boxes() -> None:
    """Shapes inside OCR text, and the drawing inside an icon button, are dropped."""
    from vision.detect import _describe_regions

    texts: list[dict[str, object]] = [
        {"bbox": (100, 100, 300, 130), "kind": "text", "text": "Wireless Headphones"}
    ]
    regions: list[dict[str, object]] = [
        {"bbox": (105, 103, 125, 127), "kind": "region"},  # letter "W"
        {"bbox": (10, 10, 60, 60), "kind": "region"},  # icon button
        {"bbox": (22, 22, 48, 48), "kind": "region"},  # its drawing
    ]

    described = _describe_regions(regions, texts, (1280, 720))

    assert [item["bbox"] for item in described] == [(10, 10, 60, 60)]


def test_fast_ocr_reads_only_short_text() -> None:
    """Buttons and links are read; long sentence lines are kept as 'text line' boxes."""
    import numpy as np

    from vision import ocr

    boxes = [
        np.array([[10, 10], [90, 10], [90, 30], [10, 30]]),  # short: a button
        np.array([[10, 50], [900, 50], [900, 70], [10, 70]]),  # long: a paragraph line
    ]
    read: list[int] = []

    class _Engine:
        def text_detector(self, _array):
            return boxes, 0.0

        def sorted_boxes(self, found):
            return found

        def get_crop_img_list(self, _array, chosen):
            return chosen

        def text_recognizer(self, crops):
            read.append(len(crops))
            return [("Search", 0.95)] * len(crops), 0.0

    result = ocr._fast_ocr(_Engine(), np.zeros((100, 1000, 3), dtype=np.uint8))

    assert read == [1]  # only the short box was read
    assert [item["text"] for item in result] == ["Search", "text line"]


def test_fast_ocr_uses_rapidocr_14_detect_only_mode() -> None:
    """RapidOCR 1.4 has text_det/text_rec and a detect-only call instead of text_detector."""
    import numpy as np

    from vision import ocr

    calls: list[dict[str, object]] = []

    class _Engine14:
        text_det = object()

        def __call__(self, _array, **kwargs):
            calls.append(kwargs)
            return [[[10, 10], [90, 10], [90, 30], [10, 30]]], [0.01]

        def get_crop_img_list(self, _array, chosen):
            assert chosen[0].dtype == np.float32
            return chosen

        def text_rec(self, crops):
            return [("Search", 0.9)] * len(crops), 0.0

    result = ocr._fast_ocr(_Engine14(), np.zeros((100, 200, 3), dtype=np.uint8))

    assert calls == [{"use_det": True, "use_cls": False, "use_rec": False}]
    assert [item["text"] for item in result] == ["Search"]
