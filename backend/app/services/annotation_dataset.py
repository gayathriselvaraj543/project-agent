import hashlib
import io
import json
import math
import re
import shutil
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import cv2
import numpy as np
import pymupdf

from app.services import document_storage

CLASS_NAMES = (
    "component",
    "connector",
    "electrical_symbol",
    "junction",
    "connector_pin_region",
)
DATASET_ID_PATTERN = re.compile(r"[0-9a-f]{32}")


class DatasetNotFoundError(Exception):
    pass


class SourceDocumentNotFoundError(Exception):
    pass


class DatasetSourceError(Exception):
    pass


class AnnotationNotFoundError(Exception):
    pass


class AnnotationValidationError(ValueError):
    pass


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _dataset_root() -> Path:
    return document_storage.STORAGE_DIR.parent / "datasets"


def _dataset_path(dataset_id: str) -> Path:
    if DATASET_ID_PATTERN.fullmatch(dataset_id) is None:
        raise DatasetNotFoundError("Dataset not found.")
    path = _dataset_root() / dataset_id
    if not path.is_dir():
        raise DatasetNotFoundError("Dataset not found.")
    return path


def _write_json(path: Path, value: Any) -> None:
    temporary_path = path.with_name(f"{path.name}.{uuid4().hex}.tmp")
    try:
        with temporary_path.open("x", encoding="utf-8") as output:
            json.dump(value, output, indent=2)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise DatasetSourceError("Dataset metadata could not be read.") from error


def _source_document(document_id: str) -> tuple[Path, dict[str, str]]:
    if document_storage.DOCUMENT_ID_PATTERN.fullmatch(document_id) is None:
        raise SourceDocumentNotFoundError("Source document not found.")
    source_path = next(
        (
            document_storage.STORAGE_DIR / f"{document_id}{extension}"
            for extension in document_storage.FILE_TYPES
            if (document_storage.STORAGE_DIR / f"{document_id}{extension}").is_file()
        ),
        None,
    )
    if source_path is None:
        raise SourceDocumentNotFoundError("Source document not found.")
    try:
        metadata = document_storage.get_document_metadata(document_id, source_path)
    except document_storage.DocumentMetadataError as error:
        raise DatasetSourceError(str(error)) from error
    return source_path, metadata


def _image_dimensions(image_bytes: bytes) -> tuple[int, int]:
    image = cv2.imdecode(
        np.frombuffer(image_bytes, dtype=np.uint8),
        cv2.IMREAD_UNCHANGED,
    )
    if image is None:
        raise DatasetSourceError("The uploaded image could not be decoded.")
    height, width = image.shape[:2]
    return width, height


def create_dataset(document_id: str) -> dict[str, Any]:
    source_path, source_metadata = _source_document(document_id)
    dataset_id = uuid4().hex
    root = _dataset_root()
    root.mkdir(parents=True, exist_ok=True)
    staging_path = root / f".{dataset_id}.tmp"
    destination_path = root / dataset_id
    pages = []

    try:
        (staging_path / "images").mkdir(parents=True)
        (staging_path / "annotations").mkdir()
        if source_path.suffix.lower() == ".pdf":
            try:
                with pymupdf.open(source_path) as document:
                    if document.needs_pass:
                        raise DatasetSourceError(
                            "Password-protected PDFs cannot be used for annotation."
                        )
                    for page_number, page in enumerate(document, start=1):
                        image_name = f"page_{page_number:04d}.png"
                        image_path = staging_path / "images" / image_name
                        pixmap = page.get_pixmap(dpi=300, alpha=False)
                        pixmap.save(str(image_path))
                        image_bytes = image_path.read_bytes()
                        pages.append({
                            "id": page_number,
                            "page_number": page_number,
                            "file_name": f"images/{image_name}",
                            "width": pixmap.width,
                            "height": pixmap.height,
                            "sha256": hashlib.sha256(image_bytes).hexdigest(),
                            "source_document_id": document_id,
                        })
            except (pymupdf.FileDataError, RuntimeError) as error:
                raise DatasetSourceError("The source PDF could not be rendered.") from error
        else:
            image_bytes = source_path.read_bytes()
            width, height = _image_dimensions(image_bytes)
            image_name = f"page_0001{source_path.suffix.lower()}"
            image_path = staging_path / "images" / image_name
            shutil.copyfile(source_path, image_path)
            pages.append({
                "id": 1,
                "page_number": 1,
                "file_name": f"images/{image_name}",
                "width": width,
                "height": height,
                "sha256": hashlib.sha256(image_bytes).hexdigest(),
                "source_document_id": document_id,
            })

        if not pages:
            raise DatasetSourceError("The source document has no pages to annotate.")

        manifest = {
            "dataset_id": dataset_id,
            "source_document_id": document_id,
            "source_filename": source_metadata["filename"],
            "source_file_type": source_metadata["file_type"],
            "source_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
            "coordinate_units": "pixels",
            "created_at": _now(),
            "categories": [
                {"id": index, "name": name, "supercategory": name}
                for index, name in enumerate(CLASS_NAMES, start=1)
            ],
            "pages": pages,
        }
        _write_json(staging_path / "dataset.json", manifest)
        _write_json(staging_path / "annotations" / "ground_truth.json", {
            "annotations": [],
        })
        _write_json(staging_path / "annotations" / "candidates.json", {
            "candidates": [],
        })
        staging_path.replace(destination_path)
    except Exception:
        shutil.rmtree(staging_path, ignore_errors=True)
        raise

    return get_dataset(dataset_id)


def _load_dataset_files(dataset_id: str) -> tuple[Path, dict[str, Any], dict[str, Any], dict[str, Any]]:
    path = _dataset_path(dataset_id)
    manifest = _read_json(path / "dataset.json")
    ground_truth = _read_json(path / "annotations" / "ground_truth.json")
    candidates = _read_json(path / "annotations" / "candidates.json")
    return path, manifest, ground_truth, candidates


def get_dataset(dataset_id: str) -> dict[str, Any]:
    _, manifest, ground_truth, candidates = _load_dataset_files(dataset_id)
    return {
        **manifest,
        "annotations": ground_truth["annotations"],
        "candidates": candidates["candidates"],
    }


def list_datasets() -> list[dict[str, Any]]:
    root = _dataset_root()
    if not root.is_dir():
        return []
    datasets = []
    for path in sorted(root.iterdir()):
        if not path.is_dir() or DATASET_ID_PATTERN.fullmatch(path.name) is None:
            continue
        datasets.append(get_dataset(path.name))
    return datasets


def get_page_image_path(dataset_id: str, page_number: int) -> Path:
    dataset_path, manifest, _, _ = _load_dataset_files(dataset_id)
    page = next(
        (item for item in manifest["pages"] if item["page_number"] == page_number),
        None,
    )
    if page is None:
        raise DatasetNotFoundError("Dataset page not found.")
    image_name = Path(page["file_name"]).name
    image_path = dataset_path / "images" / image_name
    if not image_path.is_file():
        raise DatasetSourceError("Dataset page image is missing.")
    return image_path


def _get_page(manifest: dict[str, Any], page_number: int) -> dict[str, Any]:
    page = next(
        (item for item in manifest["pages"] if item["page_number"] == page_number),
        None,
    )
    if page is None:
        raise AnnotationValidationError("Page number is not part of this dataset.")
    return page


def _validated_annotation(
    manifest: dict[str, Any],
    page_number: int,
    class_name: str,
    bbox: dict[str, float],
) -> dict[str, Any]:
    if class_name not in CLASS_NAMES:
        raise AnnotationValidationError("Unknown annotation class.")
    page = _get_page(manifest, page_number)
    values = {}
    for key in ("x", "y", "width", "height"):
        value = bbox.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise AnnotationValidationError("Bounding-box values must be numbers.")
        if not math.isfinite(value):
            raise AnnotationValidationError("Bounding-box values must be finite.")
        values[key] = round(float(value), 2)
    if (
        values["x"] < 0
        or values["y"] < 0
        or values["width"] <= 0
        or values["height"] <= 0
        or values["x"] + values["width"] > page["width"]
        or values["y"] + values["height"] > page["height"]
    ):
        raise AnnotationValidationError("Bounding box must fit inside the source page.")
    return values


def add_annotation(
    dataset_id: str,
    page_number: int,
    class_name: str,
    bbox: dict[str, float],
    reviewed: bool = False,
) -> dict[str, Any]:
    path, manifest, ground_truth, _ = _load_dataset_files(dataset_id)
    validated_bbox = _validated_annotation(manifest, page_number, class_name, bbox)
    timestamp = _now()
    annotation = {
        "id": uuid4().hex,
        "page_number": page_number,
        "source_document_id": manifest["source_document_id"],
        "class_name": class_name,
        "bbox": validated_bbox,
        "source": "manual",
        "review_status": "reviewed" if reviewed else "needs_review",
        "created_at": timestamp,
        "updated_at": timestamp,
    }
    ground_truth["annotations"].append(annotation)
    _write_json(path / "annotations" / "ground_truth.json", ground_truth)
    return annotation


def add_candidate(
    dataset_id: str,
    page_number: int,
    class_name: str,
    bbox: dict[str, float],
    confidence: float | None = None,
) -> dict[str, Any]:
    path, manifest, _, candidates = _load_dataset_files(dataset_id)
    validated_bbox = _validated_annotation(manifest, page_number, class_name, bbox)
    if confidence is not None and (
        not math.isfinite(confidence) or confidence < 0 or confidence > 1
    ):
        raise AnnotationValidationError("Candidate confidence must be between 0 and 1.")
    candidate = {
        "id": uuid4().hex,
        "page_number": page_number,
        "source_document_id": manifest["source_document_id"],
        "class_name": class_name,
        "bbox": validated_bbox,
        "source": "automatic",
        "review_status": "pending_review",
        "confidence": confidence,
        "created_at": _now(),
    }
    candidates["candidates"].append(candidate)
    _write_json(path / "annotations" / "candidates.json", candidates)
    return candidate


def update_annotation(
    dataset_id: str,
    annotation_id: str,
    page_number: int,
    class_name: str,
    bbox: dict[str, float],
    reviewed: bool,
) -> dict[str, Any]:
    path, manifest, ground_truth, _ = _load_dataset_files(dataset_id)
    annotation = next(
        (item for item in ground_truth["annotations"] if item["id"] == annotation_id),
        None,
    )
    if annotation is None:
        raise AnnotationNotFoundError("Annotation not found.")
    annotation.update({
        "page_number": page_number,
        "source_document_id": manifest["source_document_id"],
        "class_name": class_name,
        "bbox": _validated_annotation(manifest, page_number, class_name, bbox),
        "review_status": "reviewed" if reviewed else "needs_review",
        "updated_at": _now(),
    })
    _write_json(path / "annotations" / "ground_truth.json", ground_truth)
    return annotation


def delete_annotation(dataset_id: str, annotation_id: str) -> None:
    path, _, ground_truth, _ = _load_dataset_files(dataset_id)
    original_count = len(ground_truth["annotations"])
    ground_truth["annotations"] = [
        item for item in ground_truth["annotations"] if item["id"] != annotation_id
    ]
    if len(ground_truth["annotations"]) == original_count:
        raise AnnotationNotFoundError("Annotation not found.")
    _write_json(path / "annotations" / "ground_truth.json", ground_truth)


def export_coco(dataset_id: str) -> dict[str, Any]:
    _, manifest, ground_truth, _ = _load_dataset_files(dataset_id)
    pages_by_number = {page["page_number"]: page for page in manifest["pages"]}
    reviewed = [
        annotation
        for annotation in ground_truth["annotations"]
        if annotation["review_status"] == "reviewed"
        and annotation["source"] == "manual"
    ]
    return {
        "info": {
            "description": "Manually annotated electrical diagram dataset",
            "version": "1.0",
            "date_created": manifest["created_at"],
            "source_document_id": manifest["source_document_id"],
            "source_filename": manifest["source_filename"],
        },
        "images": [
            {
                "id": page["id"],
                "file_name": page["file_name"],
                "width": page["width"],
                "height": page["height"],
                "source_document_id": page["source_document_id"],
                "page_number": page["page_number"],
            }
            for page in manifest["pages"]
        ],
        "annotations": [
            {
                "id": index,
                "image_id": pages_by_number[item["page_number"]]["id"],
                "category_id": CLASS_NAMES.index(item["class_name"]) + 1,
                "bbox": [
                    item["bbox"]["x"],
                    item["bbox"]["y"],
                    item["bbox"]["width"],
                    item["bbox"]["height"],
                ],
                "area": item["bbox"]["width"] * item["bbox"]["height"],
                "iscrowd": 0,
                "source_annotation_id": item["id"],
                "source_document_id": item["source_document_id"],
                "page_number": item["page_number"],
                "review_status": item["review_status"],
            }
            for index, item in enumerate(reviewed, start=1)
        ],
        "categories": [
            {"id": index, "name": name, "supercategory": name}
            for index, name in enumerate(CLASS_NAMES, start=1)
        ],
    }


def export_coco_archive(dataset_id: str) -> bytes:
    dataset_path, manifest, _, _ = _load_dataset_files(dataset_id)
    coco = export_coco(dataset_id)
    archive_buffer = io.BytesIO()
    with zipfile.ZipFile(archive_buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr(
            f"annotations/instances_{dataset_id}.json",
            json.dumps(coco, indent=2),
        )
        for page in manifest["pages"]:
            image_path = dataset_path / "images" / Path(page["file_name"]).name
            archive.write(image_path, arcname=page["file_name"])
    return archive_buffer.getvalue()