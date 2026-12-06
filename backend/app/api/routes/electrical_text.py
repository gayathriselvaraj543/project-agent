from fastapi import APIRouter, HTTPException

from app.services.electrical_text import (
    ElectricalTextNotFoundError,
    ElectricalTextProcessingError,
    extract_electrical_text,
    get_electrical_text,
)

router = APIRouter()


@router.post("/documents/{document_id}/extract-electrical-text")
def extract_document_electrical_text(document_id: str) -> dict:
    try:
        return extract_electrical_text(document_id)
    except ElectricalTextNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ElectricalTextProcessingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/documents/{document_id}/electrical-text")
def get_document_electrical_text(document_id: str) -> dict:
    try:
        return get_electrical_text(document_id)
    except ElectricalTextNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except ElectricalTextProcessingError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error