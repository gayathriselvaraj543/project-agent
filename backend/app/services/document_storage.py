import json
import logging
import re
from pathlib import Path
from uuid import uuid4

from fastapi import UploadFile

logger = logging.getLogger(__name__)

STORAGE_DIR = Path(__file__).resolve().parents[2] / "storage" / "uploads"
DOCUMENT_ID_PATTERN = re.compile(r"[0-9a-f]{32}")
CHUNK_SIZE = 1024 * 1024
MAX_FILE_SIZE = 25 * 1024 * 1024

FILE_TYPES = {
    ".pdf": "application/pdf",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
}


class DocumentTooLargeError(ValueError):
    pass


class DocumentMetadataError(Exception):
    pass


def get_document_metadata(document_id: str, stored_path: Path) -> dict[str, str]:
    metadata_path = STORAGE_DIR / f"{document_id}.json"
    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        file_type = FILE_TYPES.get(stored_path.suffix.lower())
        if file_type is None:
            raise DocumentMetadataError("Stored document type is invalid.")
        return {"filename": stored_path.name, "file_type": file_type}
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DocumentMetadataError("Stored document metadata could not be read.") from error

    if not isinstance(metadata, dict):
        raise DocumentMetadataError("Stored document metadata is invalid.")

    filename = metadata.get("filename")
    file_type = metadata.get("file_type")
    expected_file_type = FILE_TYPES.get(stored_path.suffix.lower())
    if (
        not isinstance(filename, str)
        or not filename
        or file_type != expected_file_type
    ):
        raise DocumentMetadataError("Stored document metadata is invalid.")

    return {"filename": filename, "file_type": file_type}


def _remove_partial_file(path: Path) -> None:
    try:
        path.unlink(missing_ok=True)
    except OSError:
        logger.exception("Could not remove incomplete document upload: %s", path)


def _has_valid_signature(file_type: str, header: bytes) -> bool:
    if file_type == "application/pdf":
        return header.startswith(b"%PDF-")
    if file_type == "image/png":
        return header.startswith(b"\x89PNG\r\n\x1a\n")
    return file_type == "image/jpeg" and header.startswith(b"\xff\xd8\xff")


async def store_document(file: UploadFile) -> dict[str, str]:
    filename = file.filename or ""
    extension = Path(filename).suffix.lower()
    file_type = FILE_TYPES.get(extension)
    if file_type is None:
        raise ValueError("Unsupported file format. Upload a PDF, PNG, JPG, or JPEG.")

    if file.content_type not in (None, "", "application/octet-stream", file_type):
        raise ValueError("The uploaded file type does not match its filename.")

    document_id = uuid4().hex
    header = await file.read(8)
    if not _has_valid_signature(file_type, header):
        raise ValueError("The uploaded file content is not a valid supported file.")

    temporary_path = STORAGE_DIR / f"{document_id}.tmp"
    destination = STORAGE_DIR / f"{document_id}{extension}"
    metadata_temporary_path = STORAGE_DIR / f"{document_id}.json.tmp"
    metadata_path = STORAGE_DIR / f"{document_id}.json"
    saved = False

    try:
        STORAGE_DIR.mkdir(parents=True, exist_ok=True)
        size = len(header)
        if size > MAX_FILE_SIZE:
            raise DocumentTooLargeError("File exceeds the 25 MB upload limit.")

        with temporary_path.open("xb") as stored_file:
            stored_file.write(header)
            while chunk := await file.read(CHUNK_SIZE):
                size += len(chunk)
                if size > MAX_FILE_SIZE:
                    raise DocumentTooLargeError("File exceeds the 25 MB upload limit.")
                stored_file.write(chunk)

        temporary_path.replace(destination)
        with metadata_temporary_path.open("x", encoding="utf-8") as metadata_file:
            json.dump(
                {"filename": filename, "file_type": file_type},
                metadata_file,
            )
        metadata_temporary_path.replace(metadata_path)
        saved = True
    finally:
        if not saved:
            for path in (
                temporary_path,
                destination,
                metadata_temporary_path,
                metadata_path,
            ):
                _remove_partial_file(path)

    return {
        "document_id": document_id,
        "filename": filename,
        "file_type": file_type,
        "status": "uploaded",
    }
