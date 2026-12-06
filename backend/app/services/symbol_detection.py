import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

import cv2
import numpy as np

from app.services import document_storage
from app.services.page_analysis import (
    PageAnalysisDocumentNotFoundError,
    PageAnalysisProcessingError,
    get_document_page_analysis,
    get_page_analysis_image,
)


class SymbolDetectionNotFoundError(Exception):
    pass


class SymbolDetectionProcessingError(Exception):
    pass


class SymbolRegionDetector(Protocol):
    name: str
    version: str

    def detect_regions(
        self,
        image: np.ndarray,
        page: dict[str, Any],
    ) -> list[dict[str, Any]]: ...


def _native_bbox_in_page_frame(
    bbox: dict[str, float], page: dict[str, Any]
) -> dict[str, float]:
    if page.get("coordinate_units") != "pdf_points":
        return {key: float(value) for key, value in bbox.items()}
    matrix = page.get("dimensions", {}).get("rotation_matrix")
    if not isinstance(matrix, list) or len(matrix) != 6:
        matrix = [1, 0, 0, 1, 0, 0]
    a, b, c, d, e, f = (float(value) for value in matrix)
    x0, y0, x1, y1 = (float(bbox[key]) for key in ("x0", "y0", "x1", "y1"))
    corners = [
        (a * x + c * y + e, b * x + d * y + f)
        for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))
    ]
    return {
        "x0": min(x for x, _ in corners),
        "y0": min(y for _, y in corners),
        "x1": max(x for x, _ in corners),
        "y1": max(y for _, y in corners),
    }


def _page_to_image_scale(
    page: dict[str, Any], image_width: int, image_height: int
) -> tuple[float, float]:
    dimensions = page.get("dimensions", {})
    page_width = float(dimensions.get("width", image_width))
    page_height = float(dimensions.get("height", image_height))
    if page_width <= 0 or page_height <= 0:
        return 1.0, 1.0
    return image_width / page_width, image_height / page_height


def _text_regions(page: dict[str, Any]) -> list[tuple[str, dict[str, float], str]]:
    regions = []
    for key, source in (
        ("native_text_regions", "native_pdf_text"),
        ("ocr_text_regions", "ocr"),
    ):
        for region in page.get(key, []):
            if not isinstance(region.get("bbox"), dict):
                continue
            bbox = region["bbox"]
            if source == "native_pdf_text":
                bbox = _native_bbox_in_page_frame(bbox, page)
            regions.append((str(region.get("text", "")).strip(), bbox, source))
    return regions


def _mask_text(
    binary: np.ndarray,
    page: dict[str, Any],
) -> np.ndarray:
    height, width = binary.shape[:2]
    scale_x, scale_y = _page_to_image_scale(page, width, height)
    masked = binary.copy()
    for _, bbox, _ in _text_regions(page):
        left = max(0, min(width, int(math.floor(bbox["x0"] * scale_x)) - 3))
        top = max(0, min(height, int(math.floor(bbox["y0"] * scale_y)) - 3))
        right = max(0, min(width, int(math.ceil(bbox["x1"] * scale_x)) + 3))
        bottom = max(0, min(height, int(math.ceil(bbox["y1"] * scale_y)) + 3))
        if right > left and bottom > top:
            cv2.rectangle(masked, (left, top), (right, bottom), 0, thickness=-1)
    return masked


class OpenCVRegionProposalDetector:
    """Produce geometry-only regions; this does not classify symbols."""

    name = "opencv_connected_region_proposals"
    version = "1"

    def detect_regions(
        self,
        image: np.ndarray,
        page: dict[str, Any],
    ) -> list[dict[str, Any]]:
        if image is None or image.size == 0:
            return []
        if image.ndim == 2:
            grayscale = image
        elif image.ndim == 3 and image.shape[2] == 4:
            grayscale = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        elif image.ndim == 3 and image.shape[2] == 3:
            grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        else:
            return []

        height, width = grayscale.shape[:2]
        binary = cv2.threshold(
            grayscale,
            0,
            255,
            cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU,
        )[1]
        binary = _mask_text(binary, page)

        horizontal_length = max(36, min(160, width // 40))
        vertical_length = max(36, min(160, height // 40))
        horizontal = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_length, 1)),
        )
        vertical = cv2.morphologyEx(
            binary,
            cv2.MORPH_OPEN,
            cv2.getStructuringElement(cv2.MORPH_RECT, (1, vertical_length)),
        )
        line_mask = cv2.bitwise_or(horizontal, vertical)
        symbol_ink = cv2.subtract(binary, line_mask)
        joining_size = max(
            7,
            min(15, round(min(width, height) * 0.004) | 1),
        )
        joined = cv2.dilate(
            symbol_ink,
            cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE,
                (joining_size, joining_size),
            ),
            iterations=1,
        )

        component_count, _, stats, _ = cv2.connectedComponentsWithStats(
            joined,
            connectivity=8,
        )
        page_area = width * height
        minimum_area = max(24, int(page_area * 0.000002))
        maximum_area = max(minimum_area + 1, int(page_area * 0.02))
        proposals = []
        for label in range(1, component_count):
            x, y, box_width, box_height, area = (int(value) for value in stats[label])
            if (
                area < minimum_area
                or area > maximum_area
                or box_width < 8
                or box_height < 8
                or box_width > width * 0.12
                or box_height > height * 0.12
            ):
                continue
            aspect_ratio = box_width / box_height
            if aspect_ratio < 0.08 or aspect_ratio > 12:
                continue
            box_area = box_width * box_height
            density = min(1.0, area / max(box_area, 1))
            balance = min(aspect_ratio, 1 / aspect_ratio)
            proposal_score = round(
                min(0.99, 0.2 + density * 0.5 + balance * 0.29),
                3,
            )
            margin = 3
            x0 = max(0, x - margin)
            y0 = max(0, y - margin)
            x1 = min(width, x + box_width + margin)
            y1 = min(height, y + box_height + margin)
            proposals.append({
                "pixel_bbox": {"x0": x0, "y0": y0, "x1": x1, "y1": y1},
                "confidence_score": proposal_score,
                "score_type": "geometric_proposal_score_not_class_probability",
                "evidence": {
                    "method": self.name,
                    "area_pixels": area,
                    "aspect_ratio": round(aspect_ratio, 3),
                    "ink_density": round(density, 3),
                    "straight_line_suppression": True,
                    "text_regions_masked": True,
                },
            })

        proposals.sort(
            key=lambda proposal: (
                proposal["pixel_bbox"]["y0"],
                proposal["pixel_bbox"]["x0"],
            )
        )
        return proposals


def _proposal_to_page_bbox(
    pixel_bbox: dict[str, int],
    page: dict[str, Any],
    image_width: int,
    image_height: int,
) -> dict[str, float]:
    dimensions = page.get("dimensions", {})
    if page.get("coordinate_units") == "pdf_points":
        scale_x = float(dimensions.get("width", image_width)) / image_width
        scale_y = float(dimensions.get("height", image_height)) / image_height
    else:
        scale_x = scale_y = 1.0
    return {
        "x0": round(pixel_bbox["x0"] * scale_x, 3),
        "y0": round(pixel_bbox["y0"] * scale_y, 3),
        "x1": round(pixel_bbox["x1"] * scale_x, 3),
        "y1": round(pixel_bbox["y1"] * scale_y, 3),
    }


def _nearby_text(
    candidate_bbox: dict[str, float],
    page: dict[str, Any],
) -> list[dict[str, Any]]:
    dimensions = page.get("dimensions", {})
    page_width = float(dimensions.get("width", 0))
    page_height = float(dimensions.get("height", 0))
    max_gap = max(8.0, min(page_width, page_height) * 0.012)
    associations = []
    for text, raw_bbox, source in _text_regions(page):
        bbox = raw_bbox
        gap_x = max(
            0.0,
            candidate_bbox["x0"] - bbox["x1"],
            bbox["x0"] - candidate_bbox["x1"],
        )
        gap_y = max(
            0.0,
            candidate_bbox["y0"] - bbox["y1"],
            bbox["y0"] - candidate_bbox["y1"],
        )
        distance = math.hypot(gap_x, gap_y)
        if distance <= max_gap:
            associations.append({
                "text": text,
                "source": source,
                "bbox": {key: round(float(value), 3) for key, value in bbox.items()},
                "distance": round(distance, 3),
                "evidence": "bounding-box edge distance within page-relative threshold",
            })
    associations.sort(key=lambda item: item["distance"])
    return associations[:3]


def _unreadable_region(page: dict[str, Any], message: str) -> dict[str, Any]:
    dimensions = page.get("dimensions", {})
    width = max(0.0, float(dimensions.get("width", 0)))
    height = max(0.0, float(dimensions.get("height", 0)))
    return {
        "id": uuid4().hex,
        "page_number": page["page_number"],
        "source_document_id": page["source_document_id"],
        "bbox": {"x0": 0.0, "y0": 0.0, "x1": width, "y1": height},
        "coordinate_units": page.get("coordinate_units", "pixels"),
        "coordinate_frame": "page_image",
        "label": "UNREADABLE",
        "component_category": None,
        "confidence_score": 0.0,
        "score_type": "geometric_proposal_score_not_class_probability",
        "status": "UNREADABLE",
        "evidence": {"message": message},
        "associated_text": [],
    }


def _detection_directory(document_id: str) -> Path:
    return document_storage.STORAGE_DIR.parent / "symbol_detection" / document_id


def _write_detection_json(path: Path, value: dict[str, Any]) -> None:
    temporary_path = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary_path.open("x", encoding="utf-8") as output:
            json.dump(value, output, indent=2)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def detect_document_symbols(
    document_id: str,
    detector: SymbolRegionDetector | None = None,
) -> dict[str, Any]:
    detector = detector or OpenCVRegionProposalDetector()
    try:
        analysis = get_document_page_analysis(document_id)
    except PageAnalysisDocumentNotFoundError as error:
        raise SymbolDetectionNotFoundError(str(error)) from error
    except PageAnalysisProcessingError as error:
        raise SymbolDetectionProcessingError(str(error)) from error

    pages = []
    for page in analysis.get("pages", []):
        detections = []
        errors = []
        try:
            image_path = get_page_analysis_image(document_id, page["page_number"])
            image_bytes = image_path.read_bytes()
            image = cv2.imdecode(
                np.frombuffer(image_bytes, dtype=np.uint8),
                cv2.IMREAD_UNCHANGED,
            )
        except (PageAnalysisDocumentNotFoundError, OSError) as error:
            image = None
            errors.append(str(error))

        if image is None or image.size == 0:
            message = errors[0] if errors else "The rendered page image is unreadable."
            detections.append(_unreadable_region(page, message))
            page_status = "unreadable"
        else:
            try:
                proposals = detector.detect_regions(image, page)
                image_height, image_width = image.shape[:2]
                for proposal in proposals:
                    pixel_bbox = proposal.get("pixel_bbox", {})
                    if not all(key in pixel_bbox for key in ("x0", "y0", "x1", "y1")):
                        continue
                    bbox = _proposal_to_page_bbox(
                        pixel_bbox,
                        page,
                        image_width,
                        image_height,
                    )
                    if (
                        bbox["x0"] < 0
                        or bbox["y0"] < 0
                        or bbox["x1"] <= bbox["x0"]
                        or bbox["y1"] <= bbox["y0"]
                        or bbox["x1"] > page["dimensions"]["width"]
                        or bbox["y1"] > page["dimensions"]["height"]
                    ):
                        continue
                    detections.append({
                        "id": uuid4().hex,
                        "page_number": page["page_number"],
                        "source_document_id": document_id,
                        "bbox": bbox,
                        "coordinate_units": page["coordinate_units"],
                        "coordinate_frame": "page_image",
                        "label": "AMBIGUOUS",
                        "component_category": None,
                        "confidence_score": round(
                            max(0.0, min(1.0, float(proposal["confidence_score"]))),
                            3,
                        ),
                        "score_type": proposal.get(
                            "score_type",
                            "geometric_proposal_score_not_class_probability",
                        ),
                        "status": "AMBIGUOUS",
                        "evidence": proposal.get("evidence", {}),
                        "associated_text": _nearby_text(bbox, page),
                    })
                page_status = "complete" if detections else "no_candidates"
            except (cv2.error, ValueError, TypeError) as error:
                errors.append(f"Region proposal failed: {error}")
                detections.append(_unreadable_region(page, errors[-1]))
                page_status = "unreadable"

        pages.append({
            "page_number": page["page_number"],
            "source_document_id": document_id,
            "coordinate_units": page.get("coordinate_units"),
            "status": page_status,
            "candidate_count": sum(item["status"] == "AMBIGUOUS" for item in detections),
            "detections": detections,
            "errors": errors,
        })

    statuses = {page["status"] for page in pages}
    overall_status = "partial" if statuses & {"unreadable", "partial"} else "complete"
    result = {
        "detection_version": 1,
        "document_id": document_id,
        "filename": analysis["filename"],
        "source_analysis_created_at": analysis["created_at"],
        "detector": {
            "name": detector.name,
            "version": detector.version,
            "method": "local geometry-based region proposals; no symbol classifier",
        },
        "score_semantics": "Geometric proposal score only; not a calibrated probability that a region is an electrical symbol.",
        "page_count": len(pages),
        "status": overall_status,
        "pages": pages,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    output_directory = _detection_directory(document_id)
    output_directory.mkdir(parents=True, exist_ok=True)
    _write_detection_json(output_directory / "detections.json", result)
    return result


def get_document_symbol_detections(document_id: str) -> dict[str, Any]:
    if document_storage.DOCUMENT_ID_PATTERN.fullmatch(document_id) is None:
        raise SymbolDetectionNotFoundError("Document not found.")
    result_path = _detection_directory(document_id) / "detections.json"
    try:
        return json.loads(result_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise SymbolDetectionNotFoundError(
            "No symbol detection result exists for this document."
        ) from error
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise SymbolDetectionProcessingError(
            "Stored symbol detection results could not be read."
        ) from error