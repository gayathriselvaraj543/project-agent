import json
import logging
from pathlib import Path
from typing import Any
from uuid import uuid4

import pymupdf

from app.services import document_storage

IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")
logger = logging.getLogger(__name__)


class DocumentNotFoundError(Exception):
    pass


class UnsupportedDocumentError(Exception):
    pass


class PDFProcessingError(Exception):
    pass


class PDFResultStorageError(Exception):
    pass


def _store_processing_summary(summary: dict[str, Any]) -> None:
    processed_directory = document_storage.STORAGE_DIR.parent / "processed"
    result_path = processed_directory / f"{summary['document_id']}.json"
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
        raise PDFResultStorageError(
            "Unable to store the extracted PDF text."
        ) from error
    finally:
        if not saved:
            try:
                temporary_path.unlink(missing_ok=True)
            except OSError:
                logger.exception(
                    "Could not remove incomplete PDF processing result: %s",
                    temporary_path,
                )


def _get_original_filename(document_id: str, pdf_path: Path) -> str:
    try:
        metadata = document_storage.get_document_metadata(document_id, pdf_path)
    except document_storage.DocumentMetadataError as error:
        raise PDFProcessingError(str(error)) from error
    return metadata["filename"]


def process_uploaded_pdf(document_id: str) -> dict[str, Any]:
    if document_storage.DOCUMENT_ID_PATTERN.fullmatch(document_id) is None:
        raise DocumentNotFoundError("Document not found.")

    pdf_path = document_storage.STORAGE_DIR / f"{document_id}.pdf"
    if not pdf_path.is_file():
        if any(
            (document_storage.STORAGE_DIR / f"{document_id}{extension}").is_file()
            for extension in IMAGE_EXTENSIONS
        ):
            raise UnsupportedDocumentError("Only uploaded PDF documents can be processed.")
        raise DocumentNotFoundError("Document not found.")

    filename = _get_original_filename(document_id, pdf_path)
    try:
        with pymupdf.open(pdf_path) as document:
            if document.needs_pass:
                raise PDFProcessingError("Password-protected PDFs cannot be processed.")

            pages = [
                {"page_number": page_number, "text": page.get_text("text")}
                for page_number, page in enumerate(document, start=1)
            ]
    except pymupdf.FileDataError as error:
        raise PDFProcessingError("The uploaded file is not a readable PDF.") from error
    except RuntimeError as error:
        raise PDFProcessingError("The PDF could not be processed.") from error

    summary = {
        "document_id": document_id,
        "filename": filename,
        "page_count": len(pages),
        "pages": pages,
    }
    _store_processing_summary(summary)
    return summary
