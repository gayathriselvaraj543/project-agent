from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from app.services.page_analysis import (
    PageAnalysisDocumentNotFoundError,
    PageAnalysisProcessingError,
    analyze_document_pages,
    get_document_page_analysis,
    get_page_analysis_image,
)

router = APIRouter()


@router.post("/documents/{document_id}/analyze")
def analyze_document(document_id: str) -> dict:
    try:
        return analyze_document_pages(document_id)
    except PageAnalysisDocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except PageAnalysisProcessingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/documents/{document_id}/analysis")
def get_document_analysis(document_id: str) -> dict:
    try:
        return get_document_page_analysis(document_id)
    except PageAnalysisDocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except PageAnalysisProcessingError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@router.get("/documents/{document_id}/analysis/pages/{page_number}/image")
def get_analyzed_page_image(document_id: str, page_number: int) -> FileResponse:
    try:
        image_path = get_page_analysis_image(document_id, page_number)
    except PageAnalysisDocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except PageAnalysisProcessingError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return FileResponse(image_path)