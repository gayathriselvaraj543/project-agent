import json
from typing import Literal

from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.services.annotation_dataset import (
    AnnotationNotFoundError,
    AnnotationValidationError,
    DatasetNotFoundError,
    DatasetSourceError,
    SourceDocumentNotFoundError,
    add_annotation,
    add_candidate,
    create_dataset,
    delete_annotation,
    export_coco,
    export_coco_archive,
    get_dataset,
    get_page_image_path,
    list_datasets,
    update_annotation,
)

router = APIRouter()

AnnotationClass = Literal[
    "component",
    "connector",
    "electrical_symbol",
    "junction",
    "connector_pin_region",
]


class DatasetCreateRequest(BaseModel):
    document_id: str


class BoundingBox(BaseModel):
    x: float = Field(ge=0)
    y: float = Field(ge=0)
    width: float = Field(gt=0)
    height: float = Field(gt=0)


class AnnotationRequest(BaseModel):
    page_number: int = Field(ge=1)
    class_name: AnnotationClass
    bbox: BoundingBox
    reviewed: bool = False


class CandidateRequest(BaseModel):
    page_number: int = Field(ge=1)
    class_name: AnnotationClass
    bbox: BoundingBox
    confidence: float | None = Field(default=None, ge=0, le=1)


@router.post("/datasets", status_code=201)
def create_annotation_dataset(request: DatasetCreateRequest) -> dict:
    try:
        return create_dataset(request.document_id)
    except SourceDocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except (DatasetSourceError, OSError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/datasets")
def get_annotation_datasets() -> list[dict]:
    try:
        return list_datasets()
    except DatasetSourceError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@router.get("/datasets/{dataset_id}")
def get_annotation_dataset(dataset_id: str) -> dict:
    try:
        return get_dataset(dataset_id)
    except DatasetNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except DatasetSourceError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@router.get("/datasets/{dataset_id}/pages/{page_number}/image")
def get_annotation_page_image(dataset_id: str, page_number: int) -> FileResponse:
    try:
        path = get_page_image_path(dataset_id, page_number)
    except DatasetNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except DatasetSourceError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return FileResponse(path)


@router.post("/datasets/{dataset_id}/annotations", status_code=201)
def create_annotation(dataset_id: str, request: AnnotationRequest) -> dict:
    try:
        return add_annotation(
            dataset_id,
            request.page_number,
            request.class_name,
            request.bbox.model_dump(),
            request.reviewed,
        )
    except DatasetNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except AnnotationValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except DatasetSourceError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@router.post("/datasets/{dataset_id}/candidates", status_code=201)
def create_candidate(dataset_id: str, request: CandidateRequest) -> dict:
    try:
        return add_candidate(
            dataset_id,
            request.page_number,
            request.class_name,
            request.bbox.model_dump(),
            request.confidence,
        )
    except DatasetNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except AnnotationValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except DatasetSourceError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@router.put("/datasets/{dataset_id}/annotations/{annotation_id}")
def edit_annotation(
    dataset_id: str,
    annotation_id: str,
    request: AnnotationRequest,
) -> dict:
    try:
        return update_annotation(
            dataset_id,
            annotation_id,
            request.page_number,
            request.class_name,
            request.bbox.model_dump(),
            request.reviewed,
        )
    except DatasetNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except AnnotationNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except AnnotationValidationError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except DatasetSourceError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@router.delete("/datasets/{dataset_id}/annotations/{annotation_id}", status_code=204)
def remove_annotation(dataset_id: str, annotation_id: str) -> Response:
    try:
        delete_annotation(dataset_id, annotation_id)
    except DatasetNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except AnnotationNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except DatasetSourceError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return Response(status_code=204)


@router.get("/datasets/{dataset_id}/export/coco")
def export_annotation_dataset(dataset_id: str) -> Response:
    try:
        content = export_coco(dataset_id)
    except DatasetNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except DatasetSourceError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return Response(
        content=json.dumps(content, indent=2),
        media_type="application/json",
        headers={"Content-Disposition": f'attachment; filename="{dataset_id}_coco.json"'},
    )


@router.get("/datasets/{dataset_id}/export/coco.zip")
def export_annotation_archive(dataset_id: str) -> Response:
    try:
        content = export_coco_archive(dataset_id)
    except DatasetNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except DatasetSourceError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return Response(
        content=content,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{dataset_id}_coco.zip"'},
    )