from fastapi import APIRouter, HTTPException

from app.services.symbol_detection import (
    SymbolDetectionNotFoundError,
    SymbolDetectionProcessingError,
    detect_document_symbols,
    get_document_symbol_detections,
)

router = APIRouter()


@router.post("/documents/{document_id}/detect-symbols")
def detect_symbols(document_id: str) -> dict:
    try:
        return detect_document_symbols(document_id)
    except SymbolDetectionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except SymbolDetectionProcessingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/documents/{document_id}/symbol-detections")
def get_symbol_detections(document_id: str) -> dict:
    try:
        return get_document_symbol_detections(document_id)
    except SymbolDetectionNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except SymbolDetectionProcessingError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error