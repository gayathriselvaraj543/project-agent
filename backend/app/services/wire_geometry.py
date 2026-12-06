import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol
from uuid import uuid4

import cv2
import numpy as np

from app.services import document_storage
from app.services.electrical_text import (
    ElectricalTextNotFoundError,
    ElectricalTextProcessingError,
    get_electrical_text,
)
from app.services.page_analysis import (
    PageAnalysisDocumentNotFoundError,
    PageAnalysisProcessingError,
    get_document_page_analysis,
    get_page_analysis_image,
)

NOT_SPECIFIED = "NOT_SPECIFIED"


class WireDetectionNotFoundError(Exception):
    pass


class WireDetectionProcessingError(Exception):
    pass


class WireSegmentDetector(Protocol):
    name: str
    version: str

    def detect_segments(
        self,
        image: np.ndarray,
        page: dict[str, Any],
    ) -> list[dict[str, Any]]: ...


def _native_bbox_in_page_frame(
    bbox: dict[str, Any], page: dict[str, Any]
) -> dict[str, float]:
    if page.get("coordinate_units") != "pdf_points":
        return {key: float(value) for key, value in bbox.items()}
    matrix = page.get("dimensions", {}).get("rotation_matrix")
    if not isinstance(matrix, list) or len(matrix) != 6:
        matrix = [1, 0, 0, 1, 0, 0]
    a, b, c, d, e, f = (float(value) for value in matrix)
    x0, y0, x1, y1 = (float(bbox[key]) for key in ("x0", "y0", "x1", "y1"))
    points = [
        (a * x + c * y + e, b * x + d * y + f)
        for x, y in ((x0, y0), (x1, y0), (x0, y1), (x1, y1))
    ]
    return {
        "x0": min(x for x, _ in points),
        "y0": min(y for _, y in points),
        "x1": max(x for x, _ in points),
        "y1": max(y for _, y in points),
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


def _mask_text_regions(image: np.ndarray, page: dict[str, Any]) -> np.ndarray:
    height, width = image.shape[:2]
    scale_x, scale_y = _page_to_image_scale(page, width, height)
    masked = image.copy()
    regions = [
        (region, False)
        for region in page.get("ocr_text_regions", [])
    ] + [
        (region, True)
        for region in page.get("native_text_regions", [])
    ]
    for region, is_native in regions:
        bbox = region.get("bbox")
        if not isinstance(bbox, dict):
            continue
        if is_native:
            bbox = _native_bbox_in_page_frame(bbox, page)
        left = max(0, min(width, int(float(bbox["x0"]) * scale_x) - 2))
        top = max(0, min(height, int(float(bbox["y0"]) * scale_y) - 2))
        right = max(0, min(width, int(float(bbox["x1"]) * scale_x) + 2))
        bottom = max(0, min(height, int(float(bbox["y1"]) * scale_y) + 2))
        if right > left and bottom > top:
            cv2.rectangle(masked, (left, top), (right, bottom), 255, thickness=-1)
    return masked


def _line_length(segment: dict[str, Any]) -> float:
    x0, y0 = segment["start_px"]
    x1, y1 = segment["end_px"]
    return math.hypot(x1 - x0, y1 - y0)


def _line_angle(segment: dict[str, Any]) -> float:
    x0, y0 = segment["start_px"]
    x1, y1 = segment["end_px"]
    return math.atan2(y1 - y0, x1 - x0)


def _orientation(segment: dict[str, Any]) -> str:
    degrees = abs(math.degrees(_line_angle(segment))) % 180
    horizontal_delta = min(degrees, 180 - degrees)
    vertical_delta = abs(degrees - 90)
    if horizontal_delta <= 7:
        return "horizontal"
    if vertical_delta <= 7:
        return "vertical"
    return "angled"


def _merge_collinear_segments(
    segments: list[dict[str, Any]],
    angle_tolerance: float = math.radians(3),
    line_tolerance: float = 3.0,
    gap_tolerance: float = 10.0,
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    for segment in sorted(segments, key=_line_length, reverse=True):
        inserted = False
        for index, existing in enumerate(merged):
            direction = np.asarray(existing["unit_direction"], dtype=np.float64)
            candidate_direction = np.asarray(segment["unit_direction"], dtype=np.float64)
            if float(np.dot(direction, candidate_direction)) < math.cos(angle_tolerance):
                continue
            perpendicular = np.asarray((-direction[1], direction[0]))
            existing_midpoint = np.mean(np.asarray((existing["start_px"], existing["end_px"])), axis=0)
            candidate_midpoint = np.mean(np.asarray((segment["start_px"], segment["end_px"])), axis=0)
            offset_first = float(np.dot(existing_midpoint, perpendicular))
            offset_second = float(np.dot(candidate_midpoint, perpendicular))
            if abs(offset_first - offset_second) > line_tolerance:
                continue
            existing_projection = [
                float(np.dot(np.asarray(point), direction))
                for point in (existing["start_px"], existing["end_px"])
            ]
            candidate_projection = [
                float(np.dot(np.asarray(point), direction))
                for point in (segment["start_px"], segment["end_px"])
            ]
            gap = max(
                0.0,
                max(min(existing_projection), min(candidate_projection))
                - min(max(existing_projection), max(candidate_projection)),
            )
            if gap > gap_tolerance:
                continue
            lower = min(existing_projection + candidate_projection)
            upper = max(existing_projection + candidate_projection)
            offset = (offset_first + offset_second) / 2
            start = direction * lower + perpendicular * offset
            end = direction * upper + perpendicular * offset
            merged[index] = {
                "start_px": (float(start[0]), float(start[1])),
                "end_px": (float(end[0]), float(end[1])),
                "unit_direction": existing["unit_direction"],
            }
            inserted = True
            break
        if not inserted:
            merged.append(segment)
    return merged


class OpenCVWireSegmentDetector:
    name = "opencv_probabilistic_hough"
    version = "1"

    def detect_segments(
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
        grayscale = _mask_text_regions(grayscale, page)
        edges = cv2.Canny(grayscale, 50, 150)
        minimum_dimension = min(width, height)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=max(12, minimum_dimension // 180),
            minLineLength=max(18, minimum_dimension // 120),
            maxLineGap=max(6, minimum_dimension // 160),
        )
        raw_segments = []
        if lines is not None:
            for line in lines[:3000]:
                values = np.asarray(line).reshape(-1)
                if values.size < 4:
                    continue
                x0, y0, x1, y1 = (float(value) for value in values[:4])
                if math.hypot(x1 - x0, y1 - y0) < max(18, minimum_dimension // 120):
                    continue
                if x0 > x1 or (x0 == x1 and y0 > y1):
                    x0, y0, x1, y1 = x1, y1, x0, y0
                length = math.hypot(x1 - x0, y1 - y0)
                raw_segments.append({
                    "start_px": (x0, y0),
                    "end_px": (x1, y1),
                    "unit_direction": ((x1 - x0) / length, (y1 - y0) / length),
                })
        return _merge_collinear_segments(raw_segments)


def _intersection_point(
    first: dict[str, Any],
    second: dict[str, Any],
) -> tuple[float, float, float, float] | None:
    p = np.asarray(first["start_px"], dtype=np.float64)
    r = np.asarray(first["end_px"], dtype=np.float64) - p
    q = np.asarray(second["start_px"], dtype=np.float64)
    s = np.asarray(second["end_px"], dtype=np.float64) - q
    denominator = float(r[0] * s[1] - r[1] * s[0])
    if abs(denominator) < 1e-6:
        return None
    q_minus_p = q - p
    first_t = float((q_minus_p[0] * s[1] - q_minus_p[1] * s[0]) / denominator)
    second_t = float((q_minus_p[0] * r[1] - q_minus_p[1] * r[0]) / denominator)
    tolerance = 0.015
    if not (-tolerance <= first_t <= 1 + tolerance and -tolerance <= second_t <= 1 + tolerance):
        return None
    point = p + first_t * r
    return float(point[0]), float(point[1]), first_t, second_t


def _dot_ink_score(grayscale: np.ndarray, point: tuple[float, float]) -> float:
    center_x, center_y = (int(round(value)) for value in point)
    height, width = grayscale.shape[:2]
    if center_x < 2 or center_y < 2 or center_x + 3 > width or center_y + 3 > height:
        return 0.0
    patch = grayscale[center_y - 2:center_y + 3, center_x - 2:center_x + 3]
    return float(np.count_nonzero(patch < 128) / patch.size)


def classify_intersection(
    segment_count: int,
    through_segment_count: int,
    dot_ink_score: float,
) -> tuple[str, str]:
    if dot_ink_score >= 0.72 and segment_count >= 2:
        return "confirmed_visual_junction", "CONFIRMED_VISUAL_JUNCTION"
    if segment_count >= 3:
        return "branch_candidate", "POSSIBLE_JUNCTION"
    if segment_count == 2 and through_segment_count == 2:
        return "simple_line_crossing", "SIMPLE_CROSSING"
    if segment_count == 2 and through_segment_count == 1:
        return "tee_candidate", "POSSIBLE_JUNCTION"
    return "uncertain_intersection", "UNCERTAIN_INTERSECTION"


def _group_intersections(
    segments: list[dict[str, Any]],
    grayscale: np.ndarray,
    merge_tolerance: float,
) -> list[dict[str, Any]]:
    hits = []
    for first_index, first in enumerate(segments):
        for second_index in range(first_index + 1, len(segments)):
            hit = _intersection_point(first, segments[second_index])
            if hit is None:
                continue
            x, y, first_t, second_t = hit
            group = next(
                (
                    item for item in hits
                    if math.hypot(item["x"] - x, item["y"] - y) <= merge_tolerance
                ),
                None,
            )
            if group is None:
                group = {"x": x, "y": y, "segment_ids": set(), "through_segment_count": 0}
                hits.append(group)
            group["segment_ids"].update((first_index, second_index))
            endpoint_tolerance = 0.06
            if endpoint_tolerance < first_t < 1 - endpoint_tolerance:
                group["through_segment_count"] += 1
            if endpoint_tolerance < second_t < 1 - endpoint_tolerance:
                group["through_segment_count"] += 1

    results = []
    for group in hits:
        point = (group["x"], group["y"])
        dot_score = _dot_ink_score(grayscale, point)
        kind, status = classify_intersection(
            len(group["segment_ids"]),
            group["through_segment_count"],
            dot_score,
        )
        results.append({
            "pixel_point": point,
            "segment_indices": sorted(group["segment_ids"]),
            "kind": kind,
            "status": status,
            "dot_ink_score": round(dot_score, 3),
            "through_segment_count": group["through_segment_count"],
            "evidence": "Local rendered-pixel geometry only; electrical connectivity is not inferred.",
            "electrical_connection": "NOT_INFERRED",
        })
    return results


def _endpoint_nodes(
    segments: list[dict[str, Any]],
    grayscale: np.ndarray,
    merge_tolerance: float,
) -> list[dict[str, Any]]:
    endpoints = []
    for index, segment in enumerate(segments):
        endpoints.extend((point, index) for point in (segment["start_px"], segment["end_px"]))
    clusters = []
    for point, segment_index in endpoints:
        cluster = next(
            (
                item for item in clusters
                if any(math.dist(point, old_point) <= merge_tolerance for old_point in item["points"])
            ),
            None,
        )
        if cluster is None:
            cluster = {"points": [], "segment_indices": set()}
            clusters.append(cluster)
        cluster["points"].append(point)
        cluster["segment_indices"].add(segment_index)

    nodes = []
    for cluster in clusters:
        segment_indices = sorted(cluster["segment_indices"])
        point_x = sum(point[0] for point in cluster["points"]) / len(cluster["points"])
        point_y = sum(point[1] for point in cluster["points"]) / len(cluster["points"])
        dot_score = _dot_ink_score(grayscale, (point_x, point_y))
        if len(segment_indices) == 1:
            kind, status = "wire_endpoint", "ENDPOINT_CANDIDATE"
        elif dot_score >= 0.72:
            kind, status = "endpoint_junction_candidate", "CONFIRMED_VISUAL_JUNCTION"
        elif len(segment_indices) >= 3:
            kind, status = "branch_candidate", "POSSIBLE_JUNCTION"
        elif len(segment_indices) == 2:
            kind, status = "bend_or_join_candidate", "UNCERTAIN_INTERSECTION"
        else:
            kind, status = "uncertain_node", "UNCERTAIN_INTERSECTION"
        nodes.append({
            "pixel_point": (point_x, point_y),
            "segment_indices": segment_indices,
            "kind": kind,
            "status": status,
            "dot_ink_score": round(dot_score, 3),
            "evidence": "Endpoint geometry and local rendered-pixel evidence only.",
            "electrical_connection": "NOT_INFERRED",
        })
    return nodes


def _pixel_to_page_point(
    point: tuple[float, float],
    page: dict[str, Any],
    image_width: int,
    image_height: int,
) -> dict[str, float]:
    scale_x, scale_y = _page_to_image_scale(page, image_width, image_height)
    return {
        "x": round(point[0] / scale_x, 3),
        "y": round(point[1] / scale_y, 3),
    }


def _pixel_to_page_bbox(
    points: list[tuple[float, float]],
    page: dict[str, Any],
    image_width: int,
    image_height: int,
) -> dict[str, float]:
    scale_x, scale_y = _page_to_image_scale(page, image_width, image_height)
    return {
        "x0": round(min(point[0] for point in points) / scale_x, 3),
        "y0": round(min(point[1] for point in points) / scale_y, 3),
        "x1": round(max(point[0] for point in points) / scale_x, 3),
        "y1": round(max(point[1] for point in points) / scale_y, 3),
    }


def _point_segment_distance(
    point: tuple[float, float],
    start: tuple[float, float],
    end: tuple[float, float],
) -> float:
    dx, dy = end[0] - start[0], end[1] - start[1]
    length_squared = dx * dx + dy * dy
    if length_squared <= 0:
        return math.dist(point, start)
    t = max(0.0, min(1.0, ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length_squared))
    projection = (start[0] + t * dx, start[1] + t * dy)
    return math.dist(point, projection)


def _nearby_electrical_text(
    start: tuple[float, float],
    end: tuple[float, float],
    page: dict[str, Any],
    text_results: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    dimensions = page.get("dimensions", {})
    threshold = max(
        6.0,
        min(float(dimensions.get("width", 0)), float(dimensions.get("height", 0))) * 0.01,
    )
    associations = []
    for text in text_results:
        bbox = text.get("bbox")
        if not isinstance(bbox, dict):
            continue
        if text.get("source") == "native_pdf_text":
            bbox = _native_bbox_in_page_frame(bbox, page)
        center = (
            (float(bbox["x0"]) + float(bbox["x1"])) / 2,
            (float(bbox["y0"]) + float(bbox["y1"])) / 2,
        )
        half_diagonal = math.hypot(
            float(bbox["x1"]) - float(bbox["x0"]),
            float(bbox["y1"]) - float(bbox["y0"]),
        ) / 2
        distance = max(0.0, _point_segment_distance(center, start, end) - half_diagonal)
        if distance <= threshold:
            associations.append({
                "electrical_text_id": text.get("id"),
                "raw_text": text.get("raw_text", ""),
                "category": text.get("category"),
                "classification_status": text.get("classification_status"),
                "normalized_value": text.get("normalized_value"),
                "bbox": text.get("bbox"),
                "distance": round(distance, 3),
                "association_type": "spatially_near_segment_not_source_destination",
            })
    associations.sort(key=lambda item: item["distance"])
    return associations[:5]


def _specified_wire_value(
    associations: list[dict[str, Any]],
    category: str,
) -> Any:
    values = [
        item["normalized_value"]
        for item in associations
        if item.get("category") == category
        and item.get("classification_status") == "CLASSIFIED"
        and item.get("normalized_value") is not None
    ]
    encoded_values = {json.dumps(value, sort_keys=True) for value in values}
    if len(encoded_values) == 1:
        return values[0]
    return NOT_SPECIFIED


def _wire_results_directory(document_id: str) -> Path:
    return document_storage.STORAGE_DIR.parent / "wire_detection" / document_id


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary_path = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary_path.open("x", encoding="utf-8") as output:
            json.dump(value, output, indent=2)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def detect_document_wires(
    document_id: str,
    detector: WireSegmentDetector | None = None,
) -> dict[str, Any]:
    detector = detector or OpenCVWireSegmentDetector()
    try:
        analysis = get_document_page_analysis(document_id)
    except PageAnalysisDocumentNotFoundError as error:
        raise WireDetectionNotFoundError(str(error)) from error
    except PageAnalysisProcessingError as error:
        raise WireDetectionProcessingError(str(error)) from error

    try:
        electrical_text = get_electrical_text(document_id)
        text_by_page = {
            page["page_number"]: page.get("results", [])
            for page in electrical_text.get("pages", [])
        }
    except ElectricalTextNotFoundError:
        electrical_text = None
        text_by_page = {}
    except ElectricalTextProcessingError as error:
        raise WireDetectionProcessingError(str(error)) from error

    output_pages = []
    for page in analysis.get("pages", []):
        page_number = page["page_number"]
        errors = []
        try:
            image_path = get_page_analysis_image(document_id, page_number)
            image = cv2.imdecode(
                np.frombuffer(image_path.read_bytes(), dtype=np.uint8),
                cv2.IMREAD_UNCHANGED,
            )
        except (PageAnalysisDocumentNotFoundError, OSError) as error:
            image = None
            errors.append(str(error))

        if image is None or image.size == 0:
            output_pages.append({
                "page_number": page_number,
                "source_document_id": document_id,
                "coordinate_units": page.get("coordinate_units"),
                "status": "unreadable",
                "segments": [],
                "nodes": [],
                "intersections": [],
                "errors": errors or ["Rendered page image could not be decoded."],
            })
            continue

        try:
            grayscale = image if image.ndim == 2 else cv2.cvtColor(
                image,
                cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY,
            )
            junction_evidence_image = _mask_text_regions(grayscale, page)
            detected_segments = detector.detect_segments(image, page)
            image_height, image_width = grayscale.shape[:2]
            minimum_dimension = min(image_width, image_height)
            intersection_pixels = _group_intersections(
                detected_segments,
                junction_evidence_image,
                max(7.0, minimum_dimension * 0.004),
            )
            node_pixels = _endpoint_nodes(
                detected_segments,
                junction_evidence_image,
                max(4.0, minimum_dimension * 0.002),
            )
        except (cv2.error, TypeError, ValueError) as error:
            output_pages.append({
                "page_number": page_number,
                "source_document_id": document_id,
                "coordinate_units": page.get("coordinate_units"),
                "status": "unreadable",
                "segments": [],
                "nodes": [],
                "intersections": [],
                "errors": [f"Wire geometry analysis failed: {error}"],
            })
            continue

        text_results = text_by_page.get(page_number, [])
        segments = []
        for index, segment in enumerate(detected_segments):
            start_point = _pixel_to_page_point(
                segment["start_px"], page, image_width, image_height
            )
            end_point = _pixel_to_page_point(
                segment["end_px"], page, image_width, image_height
            )
            start = (start_point["x"], start_point["y"])
            end = (end_point["x"], end_point["y"])
            associations = _nearby_electrical_text(start, end, page, text_results)
            pixel_bbox = _pixel_to_page_bbox(
                [segment["start_px"], segment["end_px"]],
                page,
                image_width,
                image_height,
            )
            length = math.dist(start, end)
            page_diagonal = math.hypot(
                float(page["dimensions"]["width"]),
                float(page["dimensions"]["height"]),
            )
            segment_confidence = round(
                min(0.99, 0.5 + 0.49 * length / max(page_diagonal, 1.0)),
                3,
            )
            segments.append({
                "id": uuid4().hex,
                "page_number": page_number,
                "source_document_id": document_id,
                "start": start_point,
                "end": end_point,
                "bbox": pixel_bbox,
                "coordinate_units": page.get("coordinate_units"),
                "orientation": _orientation(segment),
                "status": "CANDIDATE",
                "geometry_score": segment_confidence,
                "score_semantics": "line-geometry score; not electrical-connectivity confidence",
                "wire_colour": _specified_wire_value(associations, "wire_colour"),
                "wire_gauge": _specified_wire_value(associations, "wire_gauge"),
                "associated_text": associations,
                "electrical_connection": "NOT_INFERRED",
            })

        def segment_endpoint(point: tuple[float, float]) -> dict[str, float]:
            return _pixel_to_page_point(point, page, image_width, image_height)

        nodes = []
        for node in node_pixels:
            point = segment_endpoint(node["pixel_point"])
            radius = max(2.0, min(float(page["dimensions"]["width"]), float(page["dimensions"]["height"])) * 0.003)
            bbox = {
                "x0": max(0.0, point["x"] - radius),
                "y0": max(0.0, point["y"] - radius),
                "x1": min(float(page["dimensions"]["width"]), point["x"] + radius),
                "y1": min(float(page["dimensions"]["height"]), point["y"] + radius),
            }
            nodes.append({
                "id": uuid4().hex,
                "page_number": page_number,
                "source_document_id": document_id,
                "kind": node["kind"],
                "status": node["status"],
                "point": point,
                "bbox": bbox,
                "coordinate_units": page.get("coordinate_units"),
                "segment_ids": [segments[index]["id"] for index in node["segment_indices"]],
                "dot_ink_score": node["dot_ink_score"],
                "evidence": node["evidence"],
                "electrical_connection": "NOT_INFERRED",
            })

        intersections = []
        for intersection in intersection_pixels:
            point = segment_endpoint(intersection["pixel_point"])
            radius = max(2.0, min(float(page["dimensions"]["width"]), float(page["dimensions"]["height"])) * 0.004)
            bbox = {
                "x0": max(0.0, point["x"] - radius),
                "y0": max(0.0, point["y"] - radius),
                "x1": min(float(page["dimensions"]["width"]), point["x"] + radius),
                "y1": min(float(page["dimensions"]["height"]), point["y"] + radius),
            }
            intersections.append({
                "id": uuid4().hex,
                "page_number": page_number,
                "source_document_id": document_id,
                "kind": intersection["kind"],
                "status": intersection["status"],
                "point": point,
                "bbox": bbox,
                "coordinate_units": page.get("coordinate_units"),
                "segment_ids": [segments[index]["id"] for index in intersection["segment_indices"]],
                "dot_ink_score": intersection["dot_ink_score"],
                "through_segment_count": intersection["through_segment_count"],
                "evidence": intersection["evidence"],
                "electrical_connection": intersection["electrical_connection"],
            })

        output_pages.append({
            "page_number": page_number,
            "source_document_id": document_id,
            "coordinate_units": page.get("coordinate_units"),
            "status": "complete" if segments else "no_segments",
            "segment_count": len(segments),
            "node_count": len(nodes),
            "intersection_count": len(intersections),
            "segments": segments,
            "nodes": nodes,
            "intersections": intersections,
            "errors": errors,
        })

    statuses = {page["status"] for page in output_pages}
    overall_status = "partial" if "unreadable" in statuses else "complete"
    result = {
        "wire_geometry_version": 1,
        "document_id": document_id,
        "filename": analysis["filename"],
        "source_analysis_created_at": analysis["created_at"],
        "source_electrical_text_created_at": electrical_text.get("created_at") if electrical_text else None,
        "page_count": len(output_pages),
        "status": overall_status,
        "detector": {
            "name": detector.name,
            "version": detector.version,
            "method": "OpenCV Canny edges and probabilistic Hough line segments",
        },
        "connectivity_inference": "not implemented; visual geometry never implies electrical source-to-destination connectivity",
        "pages": output_pages,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    output_directory = _wire_results_directory(document_id)
    output_directory.mkdir(parents=True, exist_ok=True)
    _write_json(output_directory / "wire_geometry.json", result)
    return result


def get_document_wire_geometry(document_id: str) -> dict[str, Any]:
    if document_storage.DOCUMENT_ID_PATTERN.fullmatch(document_id) is None:
        raise WireDetectionNotFoundError("Document not found.")
    result_path = _wire_results_directory(document_id) / "wire_geometry.json"
    try:
        return json.loads(result_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise WireDetectionNotFoundError(
            "No wire geometry result exists for this document."
        ) from error
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise WireDetectionProcessingError(
            "Stored wire geometry could not be read."
        ) from error