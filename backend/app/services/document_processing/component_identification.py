import json
import logging
import re
from typing import Any
from uuid import uuid4

from app.services import document_storage
from app.services.document_processing.ocr_extraction import (
    OCRDocumentNotFoundError,
    process_document_ocr,
)
from app.services.document_processing.visual_understanding import detect_visual_elements

logger = logging.getLogger(__name__)

CONNECTOR_PATTERN = re.compile(
    r"\b(?:CN\d+[A-Z]?|J\d+[A-Z]?|C\d+[A-Z]?|N\d+(?:/\d+)?|X\d+(?:/\d+)?|Y\d+(?:/\d+)?|Z\d+(?:/\d+)?|R\d+(?:/\d+)?)\b",
    re.IGNORECASE,
)
PIN_PATTERN = re.compile(
    r"\b(?:pin|terminal)\s*(?:number|no\.?|#)?\s*[:\-]?\s*([A-Z]?\d{1,4})\b",
    re.IGNORECASE,
)
WIRE_LABEL_PATTERN = re.compile(
    r"(?<![A-Z0-9])(?:\d{1,3}[A-Z]|[A-Z]\d{1,3})(?![A-Z0-9])",
)

COMPONENT_TERMS = {
    "sensor": ("sensor", "sensor"),
    "relay": ("relay", "relay"),
    "switch": ("switch", "switch"),
    "motor": ("motor", "motor"),
    "solenoid": ("solenoid", "solenoid"),
    "valve": ("valve", "valve"),
    "pump": ("pump", "pump"),
    "injector": ("injector", "injector"),
    "actuator": ("actuator", "actuator"),
    "heater": ("heater", "heater"),
    "alternator": ("alternator", "alternator"),
    "converter": ("converter", "converter"),
    "controller": ("controller", "controller"),
    "fuse": ("fuse", "fuse"),
    "breaker": ("breaker", "breaker"),
    "resistor": ("resistor", "resistor"),
    "capacitor": ("capacitor", "capacitor"),
    "battery": ("battery", "battery"),
    "lamp": ("lamp", "lamp"),
    "light": ("lamp/light", "lamp"),
}


class IdentificationStorageError(Exception):
    pass


def _mean_confidence(regions: list[dict[str, Any]]) -> float:
    values = [
        float(region["confidence"])
        for region in regions
        if region.get("confidence") is not None
        and 0 < float(region["confidence"]) <= 100
    ]
    return sum(values) / len(values) if values else 0.0


def _status(confidence: float) -> str:
    if confidence >= 80:
        return "confirmed"
    return "uncertain"


def _bounding_union(regions: list[dict[str, Any]]) -> dict[str, float]:
    boxes = [region["bbox"] for region in regions]
    return {
        "x0": round(min(box["x0"] for box in boxes), 2),
        "y0": round(min(box["y0"] for box in boxes), 2),
        "x1": round(max(box["x1"] for box in boxes), 2),
        "y1": round(max(box["y1"] for box in boxes), 2),
    }


def _make_line_regions(regions: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    ordered = sorted(
        regions,
        key=lambda region: (
            (region["bbox"]["y0"] + region["bbox"]["y1"]) / 2,
            region["bbox"]["x0"],
        ),
    )
    lines: list[list[dict[str, Any]]] = []
    for region in ordered:
        center_y = (region["bbox"]["y0"] + region["bbox"]["y1"]) / 2
        height = region["bbox"]["y1"] - region["bbox"]["y0"]
        for line in reversed(lines):
            if line:
                line_center = sum(
                    (item["bbox"]["y0"] + item["bbox"]["y1"]) / 2
                    for item in line
                ) / len(line)
                last = line[-1]
                horizontal_gap = region["bbox"]["x0"] - last["bbox"]["x1"]
                if (
                    abs(center_y - line_center) <= max(height * 0.75, 8)
                    and horizontal_gap <= max(height * 3, 20)
                ):
                    line.append(region)
                    break
        else:
            lines.append([region])

    for line in lines:
        line.sort(key=lambda region: region["bbox"]["x0"])
    return lines


def _source_line(line: list[dict[str, Any]]) -> str:
    words = [region["text"].strip() for region in line]
    return " ".join(word for word in words if word)


def _deduplicate_source_words(regions: list[dict[str, Any]]) -> str:
    words: list[str] = []
    for region in regions:
        word = region["text"].strip()
        if word and word.lower() not in {existing.lower() for existing in words}:
            words.append(word)
    return " ".join(words)


def _connector_evidence(
    connector_id: str,
    source_text: str,
    all_connector_text: list[str],
) -> tuple[bool, str]:
    connector_id_upper = connector_id.upper()
    context = source_text.lower()
    occurrences = sum(
        bool(CONNECTOR_PATTERN.search(text))
        and connector_id_upper in text.upper()
        for text in all_connector_text
    )
    context_keywords = (
        "connector",
        "sleeve",
        "plug",
        "terminal",
        "socket",
        "control unit",
    )
    has_context = any(keyword in context for keyword in context_keywords)
    if has_context and occurrences >= 1:
        return True, f"Connector ID '{connector_id}' is linked to connector context: {source_text}"
    if occurrences >= 2:
        return True, f"Connector ID '{connector_id}' occurs in {occurrences} OCR line regions"
    return False, f"OCR match '{connector_id}' lacks sufficient connector or visual context"


def _store_identification(summary: dict[str, Any]) -> None:
    processed_directory = document_storage.STORAGE_DIR.parent / "processed"
    result_path = processed_directory / f"{summary['document_id']}_identifications.json"
    temporary_path = processed_directory / (
        f"{summary['document_id']}.{uuid4().hex}.tmp"
    )
    saved = False
    try:
        processed_directory.mkdir(parents=True, exist_ok=True)
        with temporary_path.open("x", encoding="utf-8") as result_file:
            json.dump(summary, result_file)
        temporary_path.replace(result_path)
        saved = True
    except OSError as error:
        raise IdentificationStorageError(
            "Unable to store identified components and connectors."
        ) from error
    finally:
        if not saved:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                logger.exception(
                    "Could not remove incomplete identification result: %s",
                    temporary_path,
                )




def identify_from_ocr(document_id: str, ocr_result: dict[str, Any]) -> dict[str, Any]:
    identified_items: list[dict[str, Any]] = []
    unclassified_regions: list[dict[str, Any]] = []
    raw_ocr_regions: list[dict[str, Any]] = []
    pages = ocr_result.get("pages")
    coordinate_units = ocr_result["coordinate_units"]

    if pages is None:
        pages = [{
            "page_number": 1,
            "source": "ocr",
            "regions": ocr_result.get("regions", []),
        }]

    all_connector_text = [
        _source_line(_make_line_regions([region])[0])
        for page in pages
        for region in page.get("regions", [])
        if CONNECTOR_PATTERN.search(region["text"])
    ]

    for page in pages:
        page_number = int(page["page_number"])
        regions = page.get("regions", [])
        lines = _make_line_regions(regions)

        for region in regions:
            text = region["text"].strip()
            confidence = float(region.get("confidence") or 0)
            raw_ocr_regions.append({
                "text": text,
                "page_number": page_number,
                "bbox": region["bbox"],
                "confidence": round(confidence, 2),
                "classification": "unclassified",
            })

        for line in lines:
            source_text = _source_line(line)
            line_confidence = _mean_confidence(line)
            line_center = sum(
                (region["bbox"]["y0"] + region["bbox"]["y1"]) / 2
                for region in line
            ) / len(line)
            spatial_context = source_text
            for neighbor in lines:
                if neighbor is line:
                    continue
                neighbor_center = sum(
                    (region["bbox"]["y0"] + region["bbox"]["y1"]) / 2
                    for region in neighbor
                ) / len(neighbor)
                if abs(neighbor_center - line_center) <= 35:
                    spatial_context = f"{spatial_context} | {_source_line(neighbor)}"

            for match in CONNECTOR_PATTERN.finditer(source_text):
                connector_id = re.sub(r"\s+", "", match.group(0)).upper()
                matching_regions = [
                    region for region in line
                    if CONNECTOR_PATTERN.search(region["text"])
                    and region["text"].upper().find(connector_id) >= 0
                ]
                item_regions = matching_regions or line
                connector_confidence = _mean_confidence(item_regions)
                has_evidence, evidence = _connector_evidence(
                    connector_id,
                    spatial_context,
                    all_connector_text,
                )
                if has_evidence:
                    identified_items.append({
                        "item_type": "connector",
                        "connector_id": connector_id,
                        "source_text": match.group(0),
                        "evidence": evidence,
                        "page_number": page_number,
                        "bbox": _bounding_union(item_regions),
                        "confidence": round(connector_confidence, 2),
                        "status": "confirmed" if connector_confidence >= 80 else "uncertain",
                    })
                else:
                    unclassified_regions.append({
                        "source_text": match.group(0),
                        "page_number": page_number,
                        "bbox": _bounding_union(item_regions),
                        "confidence": round(connector_confidence, 2),
                    })

            for match in PIN_PATTERN.finditer(source_text):
                pin_label = match.group(1).upper()
                identified_items.append({
                    "item_type": "pin",
                    "pin_label": pin_label,
                    "pin_number": re.sub(r"\D", "", pin_label) or None,
                    "source_text": match.group(0),
                    "evidence": f"Explicit pin or terminal phrase found in OCR line: {source_text}",
                    "page_number": page_number,
                    "bbox": _bounding_union(line),
                    "confidence": round(line_confidence, 2),
                    "status": "confirmed" if line_confidence >= 80 else "uncertain",
                })

            for term, (label, component_type) in COMPONENT_TERMS.items():
                if not re.search(rf"\b{re.escape(term)}\b", source_text, re.IGNORECASE):
                    continue
                matching_regions = [
                    region for region in line
                    if re.search(rf"\b{re.escape(term)}\b", region["text"], re.IGNORECASE)
                    and len(region["text"].strip()) >= 3
                ]
                if not matching_regions:
                    continue
                component_confidence = _mean_confidence(matching_regions)
                identified_items.append({
                    "item_type": "component",
                    "label": label,
                    "component_type": component_type,
                    "source_text": _deduplicate_source_words(matching_regions),
                    "evidence": f"Noun phrase '{label}' found in OCR line: {source_text}",
                    "page_number": page_number,
                    "bbox": _bounding_union(matching_regions),
                    "confidence": round(component_confidence, 2),
                    "status": "confirmed" if component_confidence >= 80 else "uncertain",
                })

            for region in line:
                text = region["text"].strip()
                confidence = float(region.get("confidence") or 0)
                wire_match = WIRE_LABEL_PATTERN.fullmatch(text)
                if (
                    wire_match
                    and len(text) >= 2
                    and confidence >= 60
                    and any(
                        re.search(rf"\b{re.escape(term)}\b", source_text, re.IGNORECASE)
                        for term in ("wire", "code", "color", "position", "designation")
                    )
                ):
                    identified_items.append({
                        "item_type": "wire_label",
                        "wire_label": wire_match.group(0).upper(),
                        "source_text": wire_match.group(0),
                        "evidence": f"Wire/color label pattern found in contextual OCR line: {source_text}",
                        "page_number": page_number,
                        "bbox": region["bbox"],
                        "confidence": round(confidence, 2),
                        "status": "confirmed" if confidence >= 80 else "uncertain",
                    })

    identified_keys: set[tuple[int, float, float, float, float, str]] = set()
    for item in identified_items:
        box = item["bbox"]
        identified_keys.add((
            item["page_number"],
            float(box["x0"]),
            float(box["y0"]),
            float(box["x1"]),
            float(box["y1"]),
            item["source_text"],
        ))

    for region in raw_ocr_regions:
        box = region["bbox"]
        matched_raw = any(
            region["page_number"] == item["page_number"]
            and not (
                box["x1"] <= item["bbox"]["x0"]
                or box["x0"] >= item["bbox"]["x1"]
                or box["y1"] <= item["bbox"]["y0"]
                or box["y0"] >= item["bbox"]["y1"]
            )
            for item in identified_items
        )
        if not matched_raw:
            unclassified_regions.append({
                "source_text": region["text"],
                "page_number": region["page_number"],
                "bbox": region["bbox"],
                "confidence": region["confidence"],
            })

    deduplicated_unknown: list[dict[str, Any]] = []
    unknown_seen: set[tuple[Any, ...]] = set()
    for region in unclassified_regions:
        key = (
            region["page_number"],
            round(region["bbox"]["x0"], 2),
            round(region["bbox"]["y0"], 2),
            round(region["bbox"]["x1"], 2),
            round(region["bbox"]["y1"], 2),
            region["source_text"].upper(),
        )
        if key not in unknown_seen:
            unknown_seen.add(key)
            deduplicated_unknown.append(region)
    unclassified_regions = deduplicated_unknown

    unique_items: list[dict[str, Any]] = []
    seen: set[tuple[Any, ...]] = set()
    for item in identified_items:
        key = (
            item["item_type"],
            item.get("component_type"),
            item.get("connector_id"),
            item.get("pin_label"),
            item.get("wire_label"),
            item["page_number"],
            item["source_text"].upper(),
        )
        if key not in seen:
            seen.add(key)
            unique_items.append(item)

    try:
        visual_geometry = detect_visual_elements(document_id, ocr_result)
    except (OSError, RuntimeError, ValueError):
        visual_geometry = {"lines": [], "intersections": [], "contours": []}

    counts = {
        "ocr_regions": len(raw_ocr_regions),
        "identified": len(unique_items),
        "components": sum(item["item_type"] == "component" for item in unique_items),
        "connectors": sum(item["item_type"] == "connector" for item in unique_items),
        "pins": sum(item["item_type"] == "pin" for item in unique_items),
        "wire_labels": sum(item["item_type"] == "wire_label" for item in unique_items),
        "junctions": 0,
        "electrical_symbols": 0,
        "visual_lines": len(visual_geometry["lines"]),
        "visual_intersections": len(visual_geometry["intersections"]),
        "visual_contours": len(visual_geometry["contours"]),
        "unknown": len(unclassified_regions),
        "unclassified": len(unclassified_regions),
        "confirmed": sum(item["status"] == "confirmed" for item in unique_items),
        "uncertain": sum(item["status"] == "uncertain" for item in unique_items),
    }
    summary = {
        "document_id": document_id,
        "filename": ocr_result["filename"],
        "coordinate_units": coordinate_units,
        "item_count": len(unique_items),
        "visible_region_count": len(raw_ocr_regions),
        "ocr_regions": raw_ocr_regions,
        "unclassified_regions": unclassified_regions,
        "visual_geometry": visual_geometry,
        "counts": counts,
        "items": unique_items,
    }
    _store_identification(summary)
    return summary


def process_document_identifications(document_id: str) -> dict[str, Any]:
    try:
        ocr_result = process_document_ocr(document_id)
    except OCRDocumentNotFoundError:
        raise
    return identify_from_ocr(document_id, ocr_result)
