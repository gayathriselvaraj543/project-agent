import math
import os
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pymupdf
import pytesseract
from pytesseract import Output

from app.services import document_storage
from app.services.document_processing.layout_understanding import (
    detect_table_candidates,
    reconstruct_layout_blocks,
    reconstruct_text_lines,
)

OCR_DPI = 300
OCR_UPSCALE_FACTOR = 1.5
OCR_CONFIG = "--oem 3 --psm 12"
OCR_TIMEOUT_SECONDS = 90
TESSERACT_CMD = os.environ.get("TESSERACT_CMD")
if TESSERACT_CMD:
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD
elif os.name == "nt":
    default_tesseract_path = Path(
        r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    )
    if default_tesseract_path.is_file():
        pytesseract.pytesseract.tesseract_cmd = str(default_tesseract_path)


class OCRDocumentNotFoundError(Exception):
    pass


class OCRProcessingError(Exception):
    pass


class TesseractUnavailableError(Exception):
    pass


class OCREngineError(Exception):
    pass


def _get_document_path_and_metadata(document_id: str) -> tuple[Path, dict[str, str]]:
    if document_storage.DOCUMENT_ID_PATTERN.fullmatch(document_id) is None:
        raise OCRDocumentNotFoundError("Document not found.")

    for extension in document_storage.FILE_TYPES:
        path = document_storage.STORAGE_DIR / f"{document_id}{extension}"
        if path.is_file():
            try:
                metadata = document_storage.get_document_metadata(document_id, path)
            except document_storage.DocumentMetadataError as error:
                raise OCRProcessingError(str(error)) from error
            return path, metadata

    raise OCRDocumentNotFoundError("Document not found.")


def _preprocess_image(image: np.ndarray) -> np.ndarray:
    if image.size == 0:
        raise OCRProcessingError("The uploaded image is empty.")

    try:
        if image.ndim == 2:
            grayscale = image
        elif image.ndim == 3 and image.shape[2] == 3:
            grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.ndim == 3 and image.shape[2] == 4:
            grayscale = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            raise OCRProcessingError("The image has an unsupported color format.")

        enlarged = cv2.resize(
            grayscale,
            None,
            fx=OCR_UPSCALE_FACTOR,
            fy=OCR_UPSCALE_FACTOR,
            interpolation=cv2.INTER_CUBIC,
        )
        denoised = cv2.medianBlur(enlarged, 3)
        return cv2.threshold(
            denoised,
            0,
            255,
            cv2.THRESH_BINARY | cv2.THRESH_OTSU,
        )[1]
    except OCRProcessingError:
        raise
    except cv2.error as error:
        raise OCRProcessingError("The image could not be preprocessed for OCR.") from error


def _original_image_bbox(
    left: int,
    top: int,
    width: int,
    height: int,
    scale: float,
) -> dict[str, float]:
    return {
        "x0": round(left * scale, 2),
        "y0": round(top * scale, 2),
        "x1": round((left + width) * scale, 2),
        "y1": round((top + height) * scale, 2),
    }


def _regions_from_data(
    data: dict[str, Any],
    image_height: int,
    image_width: int,
    coordinate_scale: float,
) -> list[dict[str, Any]]:
    regions = []
    try:
        entries = zip(
            data["text"],
            data["conf"],
            data["left"],
            data["top"],
            data["width"],
            data["height"],
        )
    except KeyError as error:
        raise OCREngineError("Tesseract returned incomplete OCR data.") from error

    for recognized_text, raw_confidence, raw_left, raw_top, raw_width, raw_height in entries:
        if not isinstance(recognized_text, str):
            continue
        text = recognized_text.strip()
        try:
            confidence = float(raw_confidence)
            left = int(raw_left)
            top = int(raw_top)
            width = int(raw_width)
            height = int(raw_height)
        except (TypeError, ValueError, OverflowError):
            continue
        if (
            not text
            or not math.isfinite(confidence)
            or confidence <= 0
            or confidence > 100
            or left < 0
            or top < 0
            or width <= 0
            or height <= 0
            or left + width > image_width
            or top + height > image_height
        ):
            continue
        regions.append({
            "text": text,
            "bbox": _original_image_bbox(
                left,
                top,
                width,
                height,
                coordinate_scale / OCR_UPSCALE_FACTOR,
            ),
            "confidence": confidence,
        })
    return regions


def _overlapping_region(first: dict[str, Any], second: dict[str, Any]) -> bool:
    first_box = first["bbox"]
    second_box = second["bbox"]
    overlap_x = min(float(first_box["x1"]), float(second_box["x1"])) - max(
        float(first_box["x0"]),
        float(second_box["x0"]),
    )
    overlap_y = min(float(first_box["y1"]), float(second_box["y1"])) - max(
        float(first_box["y0"]),
        float(second_box["y0"]),
    )
    if overlap_x <= 0 or overlap_y <= 0:
        return False
    first_width = float(first_box["x1"]) - float(first_box["x0"])
    first_height = float(first_box["y1"]) - float(first_box["y0"])
    second_width = float(second_box["x1"]) - float(second_box["x0"])
    second_height = float(second_box["y1"]) - float(second_box["y0"])
    center_distance_x = abs(
        (float(first_box["x0"]) + float(first_box["x1"])) / 2
        - (float(second_box["x0"]) + float(second_box["x1"])) / 2
    )
    center_distance_y = abs(
        (float(first_box["y0"]) + float(first_box["y1"])) / 2
        - (float(second_box["y0"]) + float(second_box["y1"])) / 2
    )
    return (
        center_distance_x <= max(first_width, second_width) * 0.75
        and center_distance_y <= max(first_height, second_height) * 0.75
    )


def _merge_ocr_regions(
    primary: list[dict[str, Any]],
    secondary: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    merged = list(primary)
    for candidate in secondary:
        matches = [
            (index, existing)
            for index, existing in enumerate(merged)
            if _overlapping_region(existing, candidate)
        ]
        if not matches:
            merged.append(candidate)
            continue
        index, existing = matches[0]
        existing_score = float(existing["confidence"])
        candidate_score = float(candidate["confidence"])
        existing_length = len(existing["text"])
        candidate_length = len(candidate["text"])
        if (
            candidate_score > existing_score
            or candidate_length > existing_length and candidate_score + 10 >= existing_score
        ):
            merged[index] = candidate
    merged.sort(key=lambda region: (
        (region["bbox"]["y0"] + region["bbox"]["y1"]) / 2,
        region["bbox"]["x0"],
    ))
    return merged


def _recognize_regions(
    image: np.ndarray, coordinate_scale: float = 1.0
) -> list[dict[str, Any]]:
    processed_image = _preprocess_image(image)
    image_height, image_width = processed_image.shape[:2]
    try:
        primary_data = _image_to_data(processed_image)
    except pytesseract.TesseractNotFoundError as error:
        raise TesseractUnavailableError(
            "Tesseract OCR was not found. See README.md for installation instructions."
        ) from error
    except pytesseract.TesseractError as error:
        raise OCREngineError("Tesseract could not complete OCR for this image.") from error
    primary_regions = _regions_from_data(
        primary_data,
        image_height,
        image_width,
        coordinate_scale,
    )

    positive = [
        region["confidence"] for region in primary_regions
        if float(region["confidence"]) > 0
    ]
    primary_mean = sum(positive) / len(positive) if positive else 0
    if primary_mean < 60:
        try:
            benchmark_data = pytesseract.image_to_data(
                processed_image,
                lang="eng",
                config="--oem 3 --psm 11",
                output_type=Output.DICT,
                timeout=OCR_TIMEOUT_SECONDS,
            )
            benchmark_regions = _regions_from_data(
                benchmark_data,
                image_height,
                image_width,
                coordinate_scale,
            )
            return _merge_ocr_regions(primary_regions, benchmark_regions)
        except pytesseract.TesseractNotFoundError as error:
            raise TesseractUnavailableError(
                "Tesseract OCR was not found. See README.md for installation instructions."
            ) from error
        except pytesseract.TesseractError:
            return primary_regions
    return primary_regions


def _image_to_data(image: np.ndarray, config: str = OCR_CONFIG) -> dict[str, Any]:
    return pytesseract.image_to_data(
        image,
        lang="eng",
        config=config,
        output_type=Output.DICT,
        timeout=OCR_TIMEOUT_SECONDS,
    )


def _pdf_text_regions(page: pymupdf.Page) -> list[dict[str, Any]]:
    regions = []
    for word in page.get_text("words"):
        text = word[4].strip()
        if not text:
            continue
        regions.append(
            {
                "text": text,
                "bbox": {
                    "x0": round(word[0], 2),
                    "y0": round(word[1], 2),
                    "x1": round(word[2], 2),
                    "y1": round(word[3], 2),
                },
                "confidence": None,
            }
        )
    return regions


def _process_pdf_ocr(
    document_id: str, filename: str, pdf_path: Path
) -> dict[str, Any]:
    try:
        with pymupdf.open(pdf_path) as document:
            if document.needs_pass:
                raise OCRProcessingError("Password-protected PDFs cannot be processed.")

            pages = []
            for page_number, page in enumerate(document, start=1):
                if page.get_text("text").strip():
                    regions = _pdf_text_regions(page)
                    source = "embedded_text"
                else:
                    pixmap = page.get_pixmap(
                        dpi=OCR_DPI,
                        colorspace=pymupdf.csGRAY,
                        alpha=False,
                    )
                    image = np.frombuffer(pixmap.samples, dtype=np.uint8).reshape(
                        pixmap.height, pixmap.width
                    )
                    regions = _recognize_regions(
                        image,
                        coordinate_scale=72 / OCR_DPI,
                    )
                    source = "ocr"
                text_lines = reconstruct_text_lines(regions)
                layout_blocks = reconstruct_layout_blocks(text_lines)
                tables = detect_table_candidates(text_lines, regions)

                pages.append(
                    {
                        "page_number": page_number,
                        "source": source,
                        "regions": regions,
                        "text_lines": text_lines,
                        "layout_blocks": layout_blocks,
                        "tables": tables,
                    }
                )
    except pymupdf.FileDataError as error:
        raise OCRProcessingError("The uploaded file is not a readable PDF.") from error
    except RuntimeError as error:
        raise OCRProcessingError("The PDF could not be processed for OCR.") from error

    return {
        "document_id": document_id,
        "filename": filename,
        "file_type": "application/pdf",
        "coordinate_units": "pdf_points",
        "page_count": len(pages),
        "pages": pages,
    }


def process_document_ocr(document_id: str) -> dict[str, Any]:
    path, metadata = _get_document_path_and_metadata(document_id)
    if metadata["file_type"] == "application/pdf":
        return _process_pdf_ocr(document_id, metadata["filename"], path)

    try:
        image_bytes = path.read_bytes()
    except OSError as error:
        raise OCRProcessingError("The uploaded image could not be read.") from error

    try:
        image = cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
    except cv2.error as error:
        raise OCRProcessingError("The uploaded image could not be decoded.") from error

    if image is None:
        raise OCRProcessingError("The uploaded image could not be decoded.")

    regions = _recognize_regions(image)
    text_lines = reconstruct_text_lines(regions)
    layout_blocks = reconstruct_layout_blocks(text_lines)
    tables = detect_table_candidates(text_lines, regions)

    return {
        "document_id": document_id,
        "filename": metadata["filename"],
        "file_type": metadata["file_type"],
        "coordinate_units": "pixels",
        "regions": regions,
        "text_lines": text_lines,
        "layout_blocks": layout_blocks,
        "tables": tables,
    }
