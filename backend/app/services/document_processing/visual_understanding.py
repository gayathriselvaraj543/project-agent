from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf

from app.services import document_storage


def _boxes_overlap(
    x: float,
    y: float,
    box: dict[str, float],
    padding: float,
) -> bool:
    return not (
        x + padding < box["x0"]
        or x - padding > box["x1"]
        or y + padding < box["y0"]
        or y - padding > box["y1"]
    )


def _ocr_boxes_in_pixels(
    regions: list[dict[str, Any]],
    coordinate_units: str,
    dpi: int,
) -> list[dict[str, float]]:
    scale = dpi / 72 if coordinate_units == "pdf_points" else 1
    return [
        {
            "x0": float(region["bbox"]["x0"]) * scale,
            "y0": float(region["bbox"]["y0"]) * scale,
            "x1": float(region["bbox"]["x1"]) * scale,
            "y1": float(region["bbox"]["y1"]) * scale,
        }
        for region in regions
    ]


def _segment_intersection(
    first: tuple[int, int, int, int],
    second: tuple[int, int, int, int],
) -> tuple[float, float] | None:
    x1, y1, x2, y2 = first
    x3, y3, x4, y4 = second
    denominator = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denominator) < 1e-6:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denominator
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denominator
    if not (
        min(x1, x2) - 8 <= px <= max(x1, x2) + 8
        and min(x3, x4) - 8 <= px <= max(x3, x4) + 8
        and min(y1, y2) - 8 <= py <= max(y1, y2) + 8
        and min(y3, y4) - 8 <= py <= max(y3, y4) + 8
    ):
        return None
    return px, py


def _scaled_box(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    output_scale: float,
) -> dict[str, float]:
    return {
        "x0": round(x0 * output_scale, 2),
        "y0": round(y0 * output_scale, 2),
        "x1": round(x1 * output_scale, 2),
        "y1": round(y1 * output_scale, 2),
    }


def _analyze_image(
    image: np.ndarray,
    page_number: int,
    ocr_regions: list[dict[str, Any]],
    coordinate_units: str,
    output_scale: float,
) -> dict[str, Any]:
    if image is None or image.size == 0:
        return {"lines": [], "intersections": [], "contours": []}

    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    height, width = grayscale.shape[:2]
    dpi = 300 if coordinate_units == "pdf_points" else 96
    ocr_boxes = _ocr_boxes_in_pixels(ocr_regions, coordinate_units, dpi)

    masked = grayscale.copy()
    for box in ocr_boxes:
        left = max(0, int(box["x0"] - 3))
        top = max(0, int(box["y0"] - 3))
        right = min(width, int(box["x1"] + 3))
        bottom = min(height, int(box["y1"] + 3))
        cv2.rectangle(masked, (left, top), (right, bottom), 255, -1)

    _, binary = cv2.threshold(masked, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    edges = cv2.Canny(binary, 50, 150)
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi / 180,
        threshold=max(18, min(width, height) // 20),
        minLineLength=max(12, min(width, height) // 35),
        maxLineGap=max(5, min(width, height) // 70),
    )
    segments = []
    if lines is not None:
        for line in lines[:300]:
            values = np.asarray(line).reshape(-1)
            if values.size >= 4:
                segments.append(tuple(int(value) for value in values[:4]))

    intersection_points: list[tuple[float, float]] = []
    for index, first in enumerate(segments):
        for second in segments[index + 1:]:
            intersection = _segment_intersection(first, second)
            if intersection is None:
                continue
            px, py = intersection
            if not any(
                (px - old_x) ** 2 + (py - old_y) ** 2 < (14 * 14)
                for old_x, old_y in intersection_points
            ):
                intersection_points.append((px, py))

    line_candidates = [
        {
            "page_number": page_number,
            "bbox": _scaled_box(
                min(x1, x2),
                min(y1, y2),
                max(x1, x2),
                max(y1, y2),
                output_scale,
            ),
            "source_text": "Visual line segment",
            "evidence": "OpenCV probabilistic Hough line candidate",
            "confidence": None,
        }
        for x1, y1, x2, y2 in segments[:300]
    ]
    intersection_candidates = [
        {
            "page_number": page_number,
            "bbox": _scaled_box(
                max(0, px - 8),
                max(0, py - 8),
                min(width, px + 8),
                min(height, py + 8),
                output_scale,
            ),
            "source_text": "Visual line intersection",
            "evidence": "OpenCV geometric intersection of two line candidates",
            "confidence": None,
        }
        for px, py in intersection_points[:300]
    ]

    contour_candidates: list[dict[str, Any]] = []

    contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0 or area < 80:
            continue
        x, y, contour_width, contour_height = cv2.boundingRect(contour)
        if (
            contour_width < 8
            or contour_height < 8
            or contour_width > width * 0.25
            or contour_height > height * 0.25
        ):
            continue

        contour_candidates.append({
            "page_number": page_number,
            "bbox": _scaled_box(
                max(0, x),
                max(0, y),
                min(width, x + contour_width),
                min(height, y + contour_height),
                output_scale,
            ),
            "source_text": "Visual contour",
            "evidence": "OpenCV contour candidate without electrical-symbol classification",
            "confidence": None,
        })
        if len(contour_candidates) >= 300:
            break

    return {
        "lines": line_candidates,
        "intersections": intersection_candidates,
        "contours": contour_candidates,
    }


def detect_visual_elements(
    document_id: str,
    ocr_result: dict[str, Any],
) -> dict[str, Any]:
    stored_path: Path | None = None
    for extension in document_storage.FILE_TYPES:
        candidate = document_storage.STORAGE_DIR / f"{document_id}{extension}"
        if candidate.is_file():
            stored_path = candidate
            break
    if stored_path is None:
        return {"lines": [], "intersections": [], "contours": []}

    geometry: dict[str, list[dict[str, Any]]] = {
        "lines": [],
        "intersections": [],
        "contours": [],
    }
    if stored_path.suffix.lower() == ".pdf":
        with pymupdf.open(stored_path) as document:
            for page_number, page in enumerate(document, start=1):
                page_regions = next(
                    (
                        page_result["regions"]
                        for page_result in ocr_result.get("pages", [])
                        if page_result["page_number"] == page_number
                    ),
                    [],
                )
                pixmap = page.get_pixmap(dpi=300, colorspace=pymupdf.csRGB, alpha=False)
                image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                    pixmap.height,
                    pixmap.width,
                    3,
                )
                page_geometry = _analyze_image(
                    image,
                    page_number,
                    page_regions,
                    "pdf_points",
                    72 / 300,
                )
                for category in geometry:
                    geometry[category].extend(page_geometry[category])
    else:
        image_bytes = stored_path.read_bytes()
        image = cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        page_geometry = _analyze_image(
            image,
            1,
            ocr_result.get("regions", []),
            "pixels",
            1,
        )
        for category in geometry:
            geometry[category].extend(page_geometry[category])
    return geometry
