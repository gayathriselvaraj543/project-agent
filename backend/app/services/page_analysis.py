import hashlib
import json
import math
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import pymupdf

from app.services import document_storage
from app.services.document_processing.ocr_extraction import (
    OCREngineError,
    OCRProcessingError,
    TesseractUnavailableError,
    process_document_ocr,
)

PAGE_RENDER_DPI = 300
SCAN_IMAGE_COVERAGE_THRESHOLD = 0.6


class PageAnalysisDocumentNotFoundError(Exception):
    pass


class PageAnalysisProcessingError(Exception):
    pass


def _analysis_root() -> Path:
    return document_storage.STORAGE_DIR.parent / "page_analysis"


def _analysis_path(document_id: str) -> Path:
    return _analysis_root() / document_id


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary_path = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary_path.open("x", encoding="utf-8") as output:
            json.dump(value, output, indent=2)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _source_document(document_id: str) -> tuple[Path, dict[str, str]]:
    if document_storage.DOCUMENT_ID_PATTERN.fullmatch(document_id) is None:
        raise PageAnalysisDocumentNotFoundError("Document not found.")
    for extension in document_storage.FILE_TYPES:
        path = document_storage.STORAGE_DIR / f"{document_id}{extension}"
        if path.is_file():
            try:
                metadata = document_storage.get_document_metadata(document_id, path)
            except document_storage.DocumentMetadataError as error:
                raise PageAnalysisProcessingError(str(error)) from error
            return path, metadata
    raise PageAnalysisDocumentNotFoundError("Document not found.")


def _image_coverage_ratio(page: pymupdf.Page) -> float:
    page_width = float(page.rect.width)
    page_height = float(page.rect.height)
    if page_width <= 0 or page_height <= 0:
        return 0.0

    rectangles = []
    for info in page.get_image_info(xrefs=True):
        x0, y0, x1, y1 = (float(value) for value in info["bbox"])
        x0 = max(0.0, min(page_width, x0))
        x1 = max(0.0, min(page_width, x1))
        y0 = max(0.0, min(page_height, y0))
        y1 = max(0.0, min(page_height, y1))
        if x1 > x0 and y1 > y0:
            rectangles.append((x0, y0, x1, y1))
    if not rectangles:
        return 0.0

    x_edges = sorted({edge for rect in rectangles for edge in (rect[0], rect[2])})
    covered_area = 0.0
    for left, right in zip(x_edges, x_edges[1:]):
        if right <= left:
            continue
        intervals = sorted(
            (rect[1], rect[3])
            for rect in rectangles
            if rect[0] < right and rect[2] > left
        )
        covered_height = 0.0
        interval_start = interval_end = None
        for top, bottom in intervals:
            if interval_start is None:
                interval_start, interval_end = top, bottom
            elif top <= interval_end:
                interval_end = max(interval_end, bottom)
            else:
                covered_height += interval_end - interval_start
                interval_start, interval_end = top, bottom
        if interval_start is not None:
            covered_height += interval_end - interval_start
        covered_area += (right - left) * covered_height
    return min(1.0, covered_area / (page_width * page_height))


def _native_text_regions(page: pymupdf.Page) -> list[dict[str, Any]]:
    regions = []
    for word in page.get_text("words"):
        text = str(word[4]).strip()
        if not text:
            continue
        regions.append({
            "text": text,
            "bbox": {
                "x0": round(float(word[0]), 2),
                "y0": round(float(word[1]), 2),
                "x1": round(float(word[2]), 2),
                "y1": round(float(word[3]), 2),
            },
            "block_number": int(word[5]),
            "line_number": int(word[6]),
            "word_number": int(word[7]),
            "confidence": None,
            "source": "native_pdf_text",
        })
    return regions


def _content_classification(
    has_native_text: bool,
    has_scanned_content: bool,
    has_visual_content: bool,
) -> tuple[str, list[str]]:
    sources = []
    if has_native_text:
        sources.append("native_text")
    if has_scanned_content:
        sources.append("scanned_content")
    if not sources and has_visual_content:
        sources.append("vector_visual")
    if not sources:
        return "empty", []
    if has_native_text and has_scanned_content:
        return "mixed", sources
    if has_native_text:
        return "native_text", sources
    if has_scanned_content:
        return "scanned_content", sources
    return "visual_only", sources


def _ocr_error_message(error: Exception) -> str:
    if isinstance(error, TesseractUnavailableError):
        return str(error)
    if isinstance(error, OCRProcessingError | OCREngineError):
        return str(error)
    return "OCR could not be completed for this document."


def analyze_document_pages(document_id: str) -> dict[str, Any]:
    source_path, metadata = _source_document(document_id)
    try:
        document_bytes = source_path.read_bytes()
    except OSError as error:
        raise PageAnalysisProcessingError(
            "The uploaded document could not be read."
        ) from error
    original_sha256 = hashlib.sha256(document_bytes).hexdigest()
    output_directory = _analysis_path(document_id)
    pages_directory = output_directory / "pages"
    pages_directory.mkdir(parents=True, exist_ok=True)
    pages: list[dict[str, Any]] = []
    has_textless_pdf_page = False

    if metadata["file_type"] == "application/pdf":
        try:
            with pymupdf.open(source_path) as document:
                if document.needs_pass:
                    raise PageAnalysisProcessingError(
                        "Password-protected PDFs cannot be analyzed."
                    )
                for page_number, page in enumerate(document, start=1):
                    errors = []
                    native_text = ""
                    native_regions = []
                    image_coverage = 0.0
                    has_scanned_content = False
                    drawing_count = 0
                    image_count = 0
                    content_type = "unreadable"
                    content_sources = []
                    try:
                        native_text = page.get_text("text")
                        native_regions = _native_text_regions(page)
                        image_coverage = _image_coverage_ratio(page)
                        has_scanned_content = (
                            image_coverage >= SCAN_IMAGE_COVERAGE_THRESHOLD
                        )
                        drawing_count = len(page.get_drawings())
                        image_count = len(page.get_image_info(xrefs=True))
                        content_type, content_sources = _content_classification(
                            bool(native_regions),
                            has_scanned_content,
                            drawing_count > 0 or image_count > 0,
                        )
                    except (RuntimeError, ValueError) as error:
                        errors.append(f"Page content extraction failed: {error}")
                    has_textless_pdf_page = has_textless_pdf_page or (
                        content_type != "empty" and not native_regions
                    )
                    image_name = f"page_{page_number:04d}.png"
                    image_path = pages_directory / image_name
                    render_info = None
                    try:
                        pixmap = page.get_pixmap(
                            dpi=PAGE_RENDER_DPI,
                            colorspace=pymupdf.csRGB,
                            alpha=False,
                        )
                        pixmap.save(str(image_path))
                        render_info = {
                            "file_name": f"pages/{image_name}",
                            "url": f"/api/documents/{document_id}/analysis/pages/{page_number}/image",
                            "format": "png",
                            "dpi": PAGE_RENDER_DPI,
                            "width": pixmap.width,
                            "height": pixmap.height,
                            "sha256": hashlib.sha256(image_path.read_bytes()).hexdigest(),
                        }
                    except (OSError, RuntimeError) as error:
                        errors.append(f"Page render failed: {error}")
                    dimensions = {
                        "width": round(float(page.rect.width), 2),
                        "height": round(float(page.rect.height), 2),
                        "coordinate_units": "pdf_points",
                        "rotation_degrees": int(page.rotation),
                        "rotation_matrix": [
                            round(float(value), 6)
                            for value in (
                                page.rotation_matrix.a,
                                page.rotation_matrix.b,
                                page.rotation_matrix.c,
                                page.rotation_matrix.d,
                                page.rotation_matrix.e,
                                page.rotation_matrix.f,
                            )
                        ],
                        "render_scale": PAGE_RENDER_DPI / 72,
                    }
                    pages.append({
                        "page_number": page_number,
                        "source_document_id": document_id,
                        "dimensions": dimensions,
                        "coordinate_units": "pdf_points",
                        "content_type": content_type,
                        "content_sources": content_sources,
                        "native_text": native_text,
                        "native_text_regions": native_regions,
                        "ocr_text": "",
                        "ocr_text_regions": [],
                        "raster_image_coverage": round(image_coverage, 5),
                        "embedded_image_count": image_count,
                        "vector_drawing_count": drawing_count,
                        "page_image": render_info,
                        "processing_status": "partial" if errors else "pending_ocr",
                        "errors": errors,
                    })
        except PageAnalysisProcessingError:
            raise
        except (pymupdf.FileDataError, RuntimeError, OSError) as error:
            raise PageAnalysisProcessingError(
                "The uploaded PDF could not be analyzed."
            ) from error
    else:
        image_name = f"page_0001{source_path.suffix.lower()}"
        image_path = pages_directory / image_name
        try:
            image = cv2.imdecode(
                np.frombuffer(document_bytes, dtype=np.uint8),
                cv2.IMREAD_UNCHANGED,
            )
            if image is None:
                raise PageAnalysisProcessingError(
                    "The uploaded image could not be decoded."
                )
            height, width = image.shape[:2]
            shutil.copyfile(source_path, image_path)
        except (cv2.error, OSError) as error:
            raise PageAnalysisProcessingError(
                "The uploaded image could not be analyzed."
            ) from error
        pages.append({
            "page_number": 1,
            "source_document_id": document_id,
            "dimensions": {
                "width": width,
                "height": height,
                "coordinate_units": "pixels",
                "rotation_degrees": 0,
                "render_scale": 1,
            },
            "coordinate_units": "pixels",
            "content_type": "raster_image",
            "content_sources": ["raster_image"],
            "native_text": "",
            "native_text_regions": [],
            "ocr_text": "",
            "ocr_text_regions": [],
            "raster_image_coverage": 1.0,
            "embedded_image_count": 1,
            "vector_drawing_count": 0,
            "page_image": {
                "file_name": f"pages/{image_name}",
                "url": f"/api/documents/{document_id}/analysis/pages/1/image",
                "format": source_path.suffix.lower().lstrip("."),
                "dpi": None,
                "width": width,
                "height": height,
                "sha256": hashlib.sha256(document_bytes).hexdigest(),
            },
            "processing_status": "pending_ocr",
            "errors": [],
        })

    ocr_error = None
    if source_path.suffix.lower() != ".pdf" or has_textless_pdf_page:
        try:
            ocr_result = process_document_ocr(document_id)
            ocr_pages = ocr_result.get("pages")
            if ocr_pages is not None:
                ocr_by_number = {item["page_number"]: item for item in ocr_pages}
                for page in pages:
                    ocr_page = ocr_by_number.get(page["page_number"], {})
                    if ocr_page.get("source") == "ocr":
                        page["ocr_text_regions"] = ocr_page.get("regions", [])
                        page["ocr_text"] = " ".join(
                            region["text"] for region in page["ocr_text_regions"]
                        )
            elif source_path.suffix.lower() != ".pdf":
                pages[0]["ocr_text_regions"] = ocr_result.get("regions", [])
                pages[0]["ocr_text"] = " ".join(
                    region["text"] for region in pages[0]["ocr_text_regions"]
                )
        except (TesseractUnavailableError, OCRProcessingError, OCREngineError) as error:
            ocr_error = _ocr_error_message(error)
            for page in pages:
                if not page["native_text_regions"]:
                    page["errors"].append(ocr_error)

    for page in pages:
        if page["page_image"] is None:
            page["processing_status"] = "unreadable"
        elif page["errors"]:
            page["processing_status"] = "partial"
        elif page["content_type"] == "empty":
            page["processing_status"] = "empty"
        elif not page["native_text_regions"] and not page["ocr_text_regions"]:
            page["processing_status"] = "no_text_detected"
        else:
            page["processing_status"] = "complete"

    statuses = {page["processing_status"] for page in pages}
    if not pages or statuses == {"empty"}:
        overall_status = "empty"
    elif statuses & {"partial", "unreadable"}:
        overall_status = "partial"
    else:
        overall_status = "complete"

    analysis = {
        "analysis_version": 1,
        "document_id": document_id,
        "filename": metadata["filename"],
        "file_type": metadata["file_type"],
        "source_sha256": original_sha256,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "page_count": len(pages),
        "status": overall_status,
        "page_image_root": f"page_analysis/{document_id}/pages",
        "pages": pages,
    }
    _write_json(output_directory / "analysis.json", analysis)
    return analysis


def get_document_page_analysis(document_id: str) -> dict[str, Any]:
    if document_storage.DOCUMENT_ID_PATTERN.fullmatch(document_id) is None:
        raise PageAnalysisDocumentNotFoundError("Document not found.")
    analysis_path = _analysis_path(document_id) / "analysis.json"
    try:
        return json.loads(analysis_path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise PageAnalysisDocumentNotFoundError(
            "No page analysis exists for this document."
        ) from error
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise PageAnalysisProcessingError(
            "Stored page analysis could not be read."
        ) from error


def get_page_analysis_image(document_id: str, page_number: int) -> Path:
    analysis = get_document_page_analysis(document_id)
    page = next(
        (item for item in analysis["pages"] if item["page_number"] == page_number),
        None,
    )
    if page is None or page["page_image"] is None:
        raise PageAnalysisDocumentNotFoundError("Analyzed page image not found.")
    image_path = (
        _analysis_path(document_id)
        / "pages"
        / Path(page["page_image"]["file_name"]).name
    )
    if not image_path.is_file():
        raise PageAnalysisDocumentNotFoundError("Analyzed page image not found.")
    return image_path