from typing import Literal

from fastapi import APIRouter, File, HTTPException, UploadFile, Response
import io
import cv2
import numpy as np
import pymupdf
from pydantic import BaseModel

from app.services.document_processing.pdf_extraction import (
    DocumentNotFoundError,
    PDFProcessingError,
    PDFResultStorageError,
    UnsupportedDocumentError,
    process_uploaded_pdf,
)
from app.services.document_processing.ocr_extraction import (
    OCRDocumentNotFoundError,
    OCREngineError,
    OCRProcessingError,
    TesseractUnavailableError,
    process_document_ocr,
)
from app.services.document_processing.component_identification import (
    IdentificationStorageError,
    process_document_identifications,
)
from app.services.document_storage import DocumentTooLargeError, store_document
from app.services import document_storage

router = APIRouter()


class DocumentUploadResponse(BaseModel):
    document_id: str
    filename: str
    file_type: Literal["application/pdf", "image/png", "image/jpeg"]
    status: Literal["uploaded"]


class PDFPageText(BaseModel):
    page_number: int
    text: str


class PDFProcessingResponse(BaseModel):
    document_id: str
    filename: str
    page_count: int
    pages: list[PDFPageText]


class OCRBoundingBox(BaseModel):
    x0: float
    y0: float
    x1: float
    y1: float


class OCRTextRegion(BaseModel):
    text: str
    bbox: OCRBoundingBox
    confidence: float | None


class OCRTextLine(BaseModel):
    text: str
    bbox: OCRBoundingBox
    confidence: float | None
    orientation: str
    source_region_count: int


class OCRLayoutBlock(BaseModel):
    text: str
    bbox: OCRBoundingBox
    line_count: int
    orientations: list[str]


class OCRTableRow(BaseModel):
    text: str
    bbox: OCRBoundingBox
    columns: list[str]


class OCRTableCandidate(BaseModel):
    kind: str
    bbox: OCRBoundingBox
    column_count: int
    row_count: int
    rows: list[OCRTableRow]
    confidence: float | None


class OCRPageResult(BaseModel):
    page_number: int
    source: Literal["embedded_text", "ocr"]
    regions: list[OCRTextRegion]
    text_lines: list[OCRTextLine] = []
    layout_blocks: list[OCRLayoutBlock] = []
    tables: list[OCRTableCandidate] = []


class OCRProcessingResponse(BaseModel):
    document_id: str
    filename: str
    file_type: Literal["application/pdf", "image/png", "image/jpeg"]
    coordinate_units: Literal["pdf_points", "pixels"]
    page_count: int | None = None
    pages: list[OCRPageResult] | None = None
    regions: list[OCRTextRegion] | None = None
    text_lines: list[OCRTextLine] | None = None
    layout_blocks: list[OCRLayoutBlock] | None = None
    tables: list[OCRTableCandidate] | None = None


class IdentifiedItem(BaseModel):
    item_type: Literal[
        "component",
        "connector",
        "pin",
        "wire_label",
    ]
    label: str | None = None
    component_type: str | None = None
    connector_id: str | None = None
    pin_label: str | None = None
    pin_number: str | None = None
    wire_label: str | None = None
    source_text: str
    evidence: str
    page_number: int
    bbox: OCRBoundingBox
    confidence: float | None
    status: Literal["confirmed", "uncertain"]


class IdentificationCounts(BaseModel):
    ocr_regions: int
    identified: int
    components: int
    connectors: int
    pins: int
    wire_labels: int
    junctions: int
    electrical_symbols: int
    visual_lines: int
    visual_intersections: int
    visual_contours: int
    unknown: int
    unclassified: int
    confirmed: int
    uncertain: int


class OCRRegionRecord(BaseModel):
    text: str
    page_number: int
    bbox: OCRBoundingBox
    confidence: float
    classification: Literal["unclassified"]


class UnclassifiedRegion(BaseModel):
    source_text: str
    page_number: int
    bbox: OCRBoundingBox
    confidence: float


class VisualGeometryCandidate(BaseModel):
    page_number: int
    bbox: OCRBoundingBox
    source_text: str
    evidence: str
    confidence: float | None = None


class VisualGeometry(BaseModel):
    lines: list[VisualGeometryCandidate]
    intersections: list[VisualGeometryCandidate]
    contours: list[VisualGeometryCandidate]


class IdentificationResponse(BaseModel):
    document_id: str
    filename: str
    coordinate_units: Literal["pdf_points", "pixels"]
    item_count: int
    visible_region_count: int
    ocr_regions: list[OCRRegionRecord]
    unclassified_regions: list[UnclassifiedRegion]
    visual_geometry: VisualGeometry
    counts: IdentificationCounts
    items: list[IdentifiedItem]


@router.post("/documents", response_model=DocumentUploadResponse, status_code=201)
async def upload_document(file: UploadFile = File(...)) -> DocumentUploadResponse:
    try:
        return DocumentUploadResponse.model_validate(await store_document(file))
    except DocumentTooLargeError as error:
        raise HTTPException(status_code=413, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(
            status_code=500, detail="Unable to save the uploaded document."
        ) from error


@router.post(
    "/documents/{document_id}/process",
    response_model=PDFProcessingResponse,
)
def process_pdf_document(document_id: str) -> PDFProcessingResponse:
    try:
        return PDFProcessingResponse.model_validate(
            process_uploaded_pdf(document_id)
        )
    except DocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except UnsupportedDocumentError as error:
        raise HTTPException(status_code=415, detail=str(error)) from error
    except PDFProcessingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except PDFResultStorageError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@router.post(
    "/documents/{document_id}/ocr",
    response_model=OCRProcessingResponse,
)
def ocr_document(document_id: str) -> OCRProcessingResponse:
    try:
        return OCRProcessingResponse.model_validate(
            process_document_ocr(document_id)
        )
    except OCRDocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except OCRProcessingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except TesseractUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except OCREngineError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@router.post(
    "/documents/{document_id}/identify",
    response_model=IdentificationResponse,
)
def identify_document(document_id: str) -> IdentificationResponse:
    try:
        return IdentificationResponse.model_validate(
            process_document_identifications(document_id)
        )
    except OCRDocumentNotFoundError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    except OCRProcessingError as error:
        raise HTTPException(status_code=422, detail=str(error)) from error
    except TesseractUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except OCREngineError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    except IdentificationStorageError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error


@router.get("/documents/{document_id}/region")
def get_document_region(
    document_id: str,
    page: int = 1,
    x0: float = 0,
    y0: float = 0,
    x1: float = 0,
    y1: float = 0,
) -> Response:
    if document_storage.DOCUMENT_ID_PATTERN.fullmatch(document_id) is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    stored_path = None
    for extension in document_storage.FILE_TYPES:
        candidate = document_storage.STORAGE_DIR / f"{document_id}{extension}"
        if candidate.is_file():
            stored_path = candidate
            break
    if stored_path is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    try:
        if stored_path.suffix.lower() == ".pdf":
            with pymupdf.open(stored_path) as pdf:
                if page < 1 or page > pdf.page_count:
                    raise HTTPException(status_code=422, detail="Page number is outside the document.")
                pdf_page = pdf[page - 1]
                left = max(0, min(float(x0), pdf_page.rect.width))
                top = max(0, min(float(y0), pdf_page.rect.height))
                right = max(left + 1, min(float(x1), pdf_page.rect.width))
                bottom = max(top + 1, min(float(y1), pdf_page.rect.height))
                pixmap = pdf_page.get_pixmap(
                    dpi=300,
                    clip=pymupdf.Rect(left, top, right, bottom),
                    alpha=False,
                )
                return Response(content=pixmap.tobytes("png"), media_type="image/png")

        image_bytes = stored_path.read_bytes()
        image = cv2.imdecode(
            np.frombuffer(image_bytes, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )
        if image is None:
            raise HTTPException(status_code=422, detail="The uploaded image could not be decoded.")
        height, width = image.shape[:2]
        left = max(0, min(int(x0), width - 1))
        top = max(0, min(int(y0), height - 1))
        right = max(left + 1, min(int(x1), width))
        bottom = max(top + 1, min(int(y1), height))
        encoded, output = cv2.imencode(".png", image[top:bottom, left:right])
        if not encoded:
            raise HTTPException(status_code=500, detail="Unable to create the region image.")
        return Response(content=output.tobytes(), media_type="image/png")
    except (OSError, pymupdf.FileDataError, RuntimeError) as error:
        raise HTTPException(status_code=422, detail="Unable to extract the original region.") from error
