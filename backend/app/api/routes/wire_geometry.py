from fastapi import APIRouter, HTTPException

from app.services.wire_geometry import (
    WireDetectionNotFoundError,
    WireDetectionProcessingError,
    detect_document_wires,
    get_document_wire_geometry,
)

router = APIRouter()


@router.post("/documents/{document_id}/detect-wires")
def detect_wires(document_id: str) -> dict:
    try:
        return detect_document_wires(document_id)
    except WireDetectionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except WireDetectionProcessingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/documents/{document_id}/wire-detection")
def get_wire_detection(document_id: str) -> dict:
    try:
        return get_document_wire_geometry(document_id)
    except WireDetectionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except WireDetectionProcessingError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error