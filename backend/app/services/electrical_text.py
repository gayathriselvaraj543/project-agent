import json
import math
import re
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.services import document_storage
from app.services.page_analysis import (
    PageAnalysisDocumentNotFoundError,
    PageAnalysisProcessingError,
    get_document_page_analysis,
)
from app.services.symbol_detection import (
    SymbolDetectionNotFoundError,
    SymbolDetectionProcessingError,
    get_document_symbol_detections,
)

RATING_PATTERN = re.compile(
    r"(?P<value>[+-]?\d+(?:[.,]\d+)?)\s*(?P<unit>"
    r"kV|mV|V|kA|mA|A|MW|kW|mW|W|MΩ|kΩ|Ω|ohm|MHz|kHz|Hz|"
    r"°C|°F|bar|psi|rpm|µF|μF|uF|nF|pF|F)(?![A-Za-z0-9])",
    re.IGNORECASE,
)
WIRE_GAUGE_PATTERN = re.compile(
    r"^(?:AWG\s*(?P<awg>\d{1,2})|(?P<metric>\d+(?:[.,]\d+)?)\s*"
    r"(?:mm\s*(?:2|²)|sq\.?\s*mm))$",
    re.IGNORECASE,
)
IDENTIFIER_PATTERN = re.compile(
    r"^(?P<prefix>[A-Za-z]{1,5})\s*(?P<number>\d{1,5})"
    r"(?P<suffix>(?:[/\-]\d{1,5})?)$"
)
PIN_PHRASE_PATTERN = re.compile(
    r"\b(?:pin|terminal)\s*(?:number|no\.?|#)?\s*[:\-]?\s*"
    r"(?P<label>[A-Za-z]?\d{1,4})\b",
    re.IGNORECASE,
)
WORD_PATTERN = re.compile(r"[A-Za-z]+")
ALNUM_PATTERN = re.compile(r"[A-Za-z0-9]")
CONNECTOR_PREFIXES = {"J", "X", "CN", "CON"}
REFERENCE_PREFIXES = set("ABCDEFGHJKLMNQRSTUVXYZ")
COLOR_ALIASES = {
    "black": "black", "bk": "black", "blk": "black",
    "brown": "brown", "bn": "brown",
    "blue": "blue", "bu": "blue", "bl": "blue",
    "green": "green", "gn": "green",
    "yellow": "yellow", "ye": "yellow", "yl": "yellow",
    "red": "red", "rd": "red",
    "white": "white", "wh": "white",
    "gray": "gray", "grey": "gray", "gy": "gray",
    "orange": "orange", "og": "orange",
    "violet": "violet", "purple": "violet", "vt": "violet",
    "pink": "pink", "pk": "pink",
    "turquoise": "turquoise", "tq": "turquoise",
}
COLOR_TOKEN_PATTERN = re.compile(
    r"(?<![A-Za-z])(?:" + "|".join(
        sorted((re.escape(value) for value in COLOR_ALIASES), key=len, reverse=True)
    ) + r")(?![A-Za-z])",
    re.IGNORECASE,
)
WIRE_CONTEXT_PATTERN = re.compile(r"\b(?:wire|cable|colour|color)\b", re.IGNORECASE)
CONNECTOR_CONTEXT_PATTERN = re.compile(
    r"\b(?:connector|plug|socket|header)\b", re.IGNORECASE
)
PIN_CONTEXT_PATTERN = re.compile(r"\b(?:pin|terminal)\b", re.IGNORECASE)


class ElectricalTextNotFoundError(Exception):
    pass


class ElectricalTextProcessingError(Exception):
    pass


def _normalize_decimal(value: str) -> str | None:
    try:
        number = Decimal(value.replace(",", "."))
    except InvalidOperation:
        return None
    if not number.is_finite():
        return None
    return format(number.normalize(), "f")


def _unit_name(unit: str) -> str:
    if unit == "MΩ":
        return "MΩ"
    if unit == "mΩ":
        return "mΩ"
    normalized = unit.casefold().replace(" ", "")
    return {
        "ω": "ohm",
        "kω": "kΩ",
        "ohm": "ohm",
        "μf": "uF",
        "µf": "uF",
        "°c": "°C",
        "°f": "°F",
    }.get(normalized, unit)


def classify_text_region(
    raw_text: str,
    source_confidence: float | None,
    context_text: str = "",
) -> dict[str, Any]:
    """Classify by explicit text form and nearby textual context only."""
    if not isinstance(raw_text, str) or not ALNUM_PATTERN.search(raw_text):
        return {
            "category": "unknown",
            "candidate_categories": [],
            "normalized_value": None,
            "confidence": 0.0,
            "classification_status": "UNREADABLE",
            "classification_evidence": ["No readable alphanumeric text in source region"],
        }

    text = raw_text.strip()
    context = f"{text} {context_text}".strip()
    if source_confidence is not None and source_confidence < 15 and len(text) <= 2:
        return {
            "category": "unknown",
            "candidate_categories": [],
            "normalized_value": None,
            "confidence": 0.0,
            "classification_status": "UNREADABLE",
            "classification_evidence": ["Very low OCR confidence for a short fragment"],
        }

    pin_phrase = PIN_PHRASE_PATTERN.search(text)
    if pin_phrase:
        pin_label = pin_phrase.group("label").upper()
        category = "pin_label" if re.search(r"[A-Za-z]", pin_label) else "pin_number"
        return {
            "category": category,
            "candidate_categories": [category],
            "normalized_value": pin_label,
            "confidence": 0.97,
            "classification_status": "CLASSIFIED",
            "classification_evidence": ["Explicit pin or terminal phrase in source text"],
        }
    if re.fullmatch(r"\d{1,4}", text) and PIN_CONTEXT_PATTERN.search(context_text):
        return {
            "category": "pin_number",
            "candidate_categories": ["pin_number"],
            "normalized_value": text,
            "confidence": 0.9,
            "classification_status": "CLASSIFIED",
            "classification_evidence": [
                "Numeric region spatially grouped with pin/terminal text"
            ],
        }

    gauge = WIRE_GAUGE_PATTERN.fullmatch(text)
    if gauge:
        if gauge.group("awg"):
            normalized = {"system": "AWG", "value": int(gauge.group("awg")), "unit": "AWG"}
        else:
            normalized = {
                "system": "metric",
                "value": _normalize_decimal(gauge.group("metric")),
                "unit": "mm2",
            }
        return {
            "category": "wire_gauge",
            "candidate_categories": ["wire_gauge"],
            "normalized_value": normalized,
            "confidence": 0.97,
            "classification_status": "CLASSIFIED",
            "classification_evidence": ["Explicit wire gauge unit (AWG or mm2)"],
        }

    rating = RATING_PATTERN.search(text)
    if rating:
        normalized_value = _normalize_decimal(rating.group("value"))
        normalized_unit = _unit_name(rating.group("unit"))
        exact_value = bool(normalized_value) and rating.span() == (0, len(text))
        if exact_value and re.fullmatch(r"\d+[A-Za-z]", text):
            return {
                "category": None,
                "candidate_categories": ["electrical_rating", "reference_identifier"],
                "normalized_value": None,
                "confidence": 0.5,
                "classification_status": "AMBIGUOUS",
                "classification_evidence": [
                    "Compact number-letter token could be a rating or reference identifier"
                ],
            }
        return {
            "category": "electrical_rating",
            "candidate_categories": ["electrical_rating"],
            "normalized_value": {
                "value": normalized_value,
                "unit": normalized_unit,
            },
            "confidence": 0.96 if exact_value else 0.72,
            "classification_status": "CLASSIFIED" if exact_value else "AMBIGUOUS",
            "classification_evidence": [
                "Explicit numeric value and recognized unit"
                if exact_value
                else "Value/unit substring found in a longer source region"
            ],
        }

    colors = [
        COLOR_ALIASES[match.group(0).casefold()]
        for match in COLOR_TOKEN_PATTERN.finditer(text)
    ]
    color_tokens = WORD_PATTERN.findall(text)
    if colors and len(colors) == len(color_tokens):
        explicitly_wire_context = bool(WIRE_CONTEXT_PATTERN.search(context_text))
        return {
            "category": "wire_colour" if explicitly_wire_context else None,
            "candidate_categories": ["wire_colour"] if explicitly_wire_context else ["wire_colour", "unknown"],
            "normalized_value": colors[0] if len(colors) == 1 else colors,
            "confidence": 0.94 if explicitly_wire_context else 0.55,
            "classification_status": "CLASSIFIED" if explicitly_wire_context else "AMBIGUOUS",
            "classification_evidence": [
                "Recognized color token with nearby wire/color context"
                if explicitly_wire_context
                else "Color token without evidence that it labels a wire"
            ],
        }

    identifier = IDENTIFIER_PATTERN.fullmatch(text)
    if identifier:
        prefix = identifier.group("prefix").upper()
        normalized = re.sub(r"\s+", "", text).upper()
        has_connector_context = bool(CONNECTOR_CONTEXT_PATTERN.search(context_text))
        has_pin_context = bool(PIN_CONTEXT_PATTERN.search(context_text))
        if has_pin_context:
            category = "pin_label" if prefix.isalpha() else "pin_number"
            return {
                "category": category,
                "candidate_categories": [category],
                "normalized_value": normalized,
                "confidence": 0.91,
                "classification_status": "CLASSIFIED",
                "classification_evidence": ["Identifier is spatially grouped with pin/terminal text"],
            }
        if prefix in CONNECTOR_PREFIXES:
            if has_connector_context:
                return {
                    "category": "connector_identifier",
                    "candidate_categories": ["connector_identifier"],
                    "normalized_value": normalized,
                    "confidence": 0.9,
                    "classification_status": "CLASSIFIED",
                    "classification_evidence": ["Conventional connector designator and nearby connector context"],
                }
            return {
                "category": None,
                "candidate_categories": ["connector_identifier", "reference_identifier"],
                "normalized_value": normalized,
                "confidence": 0.55,
                "classification_status": "AMBIGUOUS",
                "classification_evidence": ["Identifier form is compatible with connector and reference labels"],
            }
        if len(prefix) == 1 and not identifier.group("suffix"):
            return {
                "category": None,
                "candidate_categories": ["pin_label", "reference_identifier"],
                "normalized_value": normalized,
                "confidence": 0.5,
                "classification_status": "AMBIGUOUS",
                "classification_evidence": ["Short alphanumeric identifier could be a pin label or reference"],
            }
        if prefix[0] in REFERENCE_PREFIXES:
            return {
                "category": "reference_identifier",
                "candidate_categories": ["reference_identifier"],
                "normalized_value": normalized,
                "confidence": 0.82,
                "classification_status": "CLASSIFIED",
                "classification_evidence": ["Generic letter-plus-number reference identifier form"],
            }

    words = WORD_PATTERN.findall(text)
    context_words = WORD_PATTERN.findall(context_text)
    has_phrase_context = bool(context_words) and not re.search(r"\d", context_text)
    if (
        (len(words) >= 2 or (len(words) == 1 and has_phrase_context))
        and not re.search(r"\d", text)
    ):
        return {
            "category": None,
            "candidate_categories": ["component_label"],
            "normalized_value": None,
            "confidence": 0.48,
            "classification_status": "AMBIGUOUS",
            "classification_evidence": ["Multiword text phrase; no component semantics inferred"],
        }

    return {
        "category": "unknown",
        "candidate_categories": [],
        "normalized_value": None,
        "confidence": 0.2,
        "classification_status": "UNCLASSIFIED",
        "classification_evidence": ["No supported electrical-text pattern matched"],
    }


def _bbox_center(bbox: dict[str, float]) -> tuple[float, float]:
    return (
        (float(bbox["x0"]) + float(bbox["x1"])) / 2,
        (float(bbox["y0"]) + float(bbox["y1"])) / 2,
    )


def _same_line_context(region: dict[str, Any], regions: list[dict[str, Any]]) -> str:
    bbox = region.get("bbox", {})
    if not all(key in bbox for key in ("x0", "y0", "x1", "y1")):
        return ""
    center_x, center_y = _bbox_center(bbox)
    height = max(1.0, float(bbox["y1"]) - float(bbox["y0"]))
    context_words = []
    for nearby in regions:
        if nearby is region:
            continue
        nearby_bbox = nearby.get("bbox", {})
        if not all(key in nearby_bbox for key in ("x0", "y0", "x1", "y1")):
            continue
        nearby_x, nearby_y = _bbox_center(nearby_bbox)
        nearby_height = max(
            1.0,
            float(nearby_bbox["y1"]) - float(nearby_bbox["y0"]),
        )
        y_tolerance = max(height, nearby_height) * 0.65
        x_gap = max(
            0.0,
            float(bbox["x0"]) - float(nearby_bbox["x1"]),
            float(nearby_bbox["x0"]) - float(bbox["x1"]),
        )
        if abs(center_y - nearby_y) <= y_tolerance and x_gap <= max(height * 4, 12):
            text = str(nearby.get("text", "")).strip()
            if text:
                context_words.append(text)
    return " ".join(context_words)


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


def _box_distance(first: dict[str, float], second: dict[str, float]) -> float:
    gap_x = max(
        0.0,
        float(first["x0"]) - float(second["x1"]),
        float(second["x0"]) - float(first["x1"]),
    )
    gap_y = max(
        0.0,
        float(first["y0"]) - float(second["y1"]),
        float(second["y0"]) - float(first["y1"]),
    )
    return math.hypot(gap_x, gap_y)


def _visual_associations(
    bbox: dict[str, float], page: dict[str, Any], detections: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    dimensions = page.get("dimensions", {})
    threshold = max(
        8.0,
        min(
            float(dimensions.get("width", 0)),
            float(dimensions.get("height", 0)),
        ) * 0.012,
    )
    associations = []
    for detection in detections:
        if detection.get("status") != "AMBIGUOUS":
            continue
        candidate_bbox = detection.get("bbox")
        if not isinstance(candidate_bbox, dict):
            continue
        distance = _box_distance(bbox, candidate_bbox)
        if distance <= threshold:
            associations.append({
                "detection_id": detection.get("id"),
                "label": detection.get("label", "AMBIGUOUS"),
                "status": detection["status"],
                "bbox": candidate_bbox,
                "distance": round(distance, 3),
                "association_type": "spatially_nearby_not_attributed",
            })
    associations.sort(key=lambda item: item["distance"])
    return associations[:5]


def _read_visual_detections(document_id: str) -> dict[int, list[dict[str, Any]]]:
    try:
        result = get_document_symbol_detections(document_id)
    except SymbolDetectionNotFoundError:
        return {}
    return {
        page["page_number"]: page.get("detections", [])
        for page in result.get("pages", [])
    }


def _electrical_text_directory(document_id: str) -> Path:
    return document_storage.STORAGE_DIR.parent / "electrical_text" / document_id


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary_path = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary_path.open("x", encoding="utf-8") as output:
            json.dump(value, output, indent=2)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def extract_electrical_text(document_id: str) -> dict[str, Any]:
    try:
        analysis = get_document_page_analysis(document_id)
    except PageAnalysisDocumentNotFoundError as error:
        raise ElectricalTextNotFoundError(str(error)) from error
    except PageAnalysisProcessingError as error:
        raise ElectricalTextProcessingError(str(error)) from error

    visual_by_page = _read_visual_detections(document_id)
    output_pages = []
    for page in analysis.get("pages", []):
        page_number = page["page_number"]
        source_regions = []
        source_regions.extend(
            ("native_pdf_text", index, region)
            for index, region in enumerate(page.get("native_text_regions", []))
        )
        source_regions.extend(
            ("ocr", index, region)
            for index, region in enumerate(page.get("ocr_text_regions", []))
        )
        contextual_regions = [region for _, _, region in source_regions]
        results = []
        visual_detections = visual_by_page.get(page_number, [])
        for source, source_index, region in source_regions:
            raw_text = region.get("text", "")
            context_text = _same_line_context(region, contextual_regions)
            classification = classify_text_region(
                raw_text,
                region.get("confidence"),
                context_text,
            )
            bbox = region.get("bbox", {})
            page_bbox = (
                _native_bbox_in_page_frame(bbox, page)
                if source == "native_pdf_text"
                else bbox
            )
            results.append({
                "id": uuid4().hex,
                "page_number": page_number,
                "source_document_id": document_id,
                "source_region_index": source_index,
                "raw_text": raw_text,
                "normalized_value": classification["normalized_value"],
                "category": classification["category"],
                "candidate_categories": classification["candidate_categories"],
                "classification_status": classification["classification_status"],
                "classification_evidence": classification["classification_evidence"],
                "source": source,
                "source_confidence": region.get("confidence"),
                "confidence": classification["confidence"],
                "confidence_semantics": "rule-evidence score; not calibrated",
                "bbox": bbox,
                "coordinate_units": page.get("coordinate_units"),
                "visual_associations": _visual_associations(
                    page_bbox,
                    page,
                    visual_detections,
                ),
            })
        output_pages.append({
            "page_number": page_number,
            "source_document_id": document_id,
            "coordinate_units": page.get("coordinate_units"),
            "source_region_count": len(source_regions),
            "classified_region_count": sum(
                item["classification_status"] == "CLASSIFIED" for item in results
            ),
            "ambiguous_region_count": sum(
                item["classification_status"] == "AMBIGUOUS" for item in results
            ),
            "unreadable_region_count": sum(
                item["classification_status"] == "UNREADABLE" for item in results
            ),
            "unclassified_region_count": sum(
                item["classification_status"] == "UNCLASSIFIED" for item in results
            ),
            "results": results,
        })

    result = {
        "extraction_version": 1,
        "document_id": document_id,
        "filename": analysis["filename"],
        "source_analysis_created_at": analysis["created_at"],
        "page_count": len(output_pages),
        "source_region_count": sum(page["source_region_count"] for page in output_pages),
        "classification_method": "generic lexical and unit-pattern rules; no OCR rewriting or semantic model",
        "confidence_semantics": "Rule-evidence score from 0 to 1; source OCR confidence is retained separately and is not classification confidence.",
        "pages": output_pages,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    output_directory = _electrical_text_directory(document_id)
    output_directory.mkdir(parents=True, exist_ok=True)
    _write_json(output_directory / "electrical_text.json", result)
    return result


def get_electrical_text(document_id: str) -> dict[str, Any]:
    if document_storage.DOCUMENT_ID_PATTERN.fullmatch(document_id) is None:
        raise ElectricalTextNotFoundError("Document not found.")
    result_path = _electrical_text_directory(document_id) / "electrical_text.json"
    try:
        return json.loads(result_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise ElectricalTextNotFoundError(
            "No electrical text extraction exists for this document."
        ) from error
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ElectricalTextProcessingError(
            "Stored electrical text results could not be read."
        ) from error