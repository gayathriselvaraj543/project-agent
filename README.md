# Electrical Wiring Diagram Extraction System

A minimal FastAPI backend and React + Vite frontend for uploading wiring
diagram documents, extracting embedded PDF text, and recognizing text in
scanned PDFs and uploaded images. AI extraction, component detection,
connectivity reconstruction, and validation are not implemented.

## Project structure

```text
backend/
  app/
    api/routes/health.py       Health-check endpoint
    api/routes/documents.py    Document upload endpoint
    services/
      document_storage.py      Upload validation, metadata, and local storage
      document_processing/
        pdf_extraction.py      PDF page count and text extraction
        ocr_extraction.py      OpenCV preprocessing and Tesseract OCR
      extraction/              Future AI-assisted extraction
      connectivity/             Future connection reconstruction
      validation/               Future result validation
    main.py                    FastAPI app and CORS setup
  requirements.txt             Backend dependencies
frontend/
  src/
    App.jsx                    Upload, text extraction, OCR, and results page
    main.jsx                   React entry point
    styles.css                 Page styling
  index.html
  package.json
  vite.config.js               Proxies /api requests to FastAPI
```

## Install dependencies

From the project root, install the backend dependencies:

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

OCR also requires the Tesseract executable; installing `pytesseract` alone
does not install the OCR engine. Install Tesseract and verify it is available
before starting the backend:

- **Windows:** Install a Tesseract build from
  [UB Mannheim](https://github.com/UB-Mannheim/tesseract/wiki) and add
  `C:\Program Files\Tesseract-OCR` to `PATH`. If it is installed elsewhere,
  set `TESSERACT_CMD` to the full path of `tesseract.exe`.
- **Ubuntu/Debian:** `sudo apt install tesseract-ocr`
- **macOS with Homebrew:** `brew install tesseract`

Verify the executable with `tesseract --version`. To set a non-default Windows
path for the current PowerShell session:

```powershell
$env:TESSERACT_CMD = "C:\Program Files\Tesseract-OCR\tesseract.exe"
```

In a second terminal, install the frontend dependencies:

```powershell
cd frontend
npm install
```

## Run the application

Start the backend from the `backend` directory:

```powershell
.\.venv\Scripts\Activate.ps1
uvicorn app.main:app --reload
```

Start the frontend from the `frontend` directory in another terminal:

```powershell
npm run dev
```

Open the Vite URL printed in the terminal (normally
`http://localhost:5173`). The page should show **API connected** and an upload
form.

## Verify the health check

With the backend running, visit `http://127.0.0.1:8000/api/health` or run:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/health
```

Expected response:

```json
{"status":"ok"}
```

The Vite development server proxies `/api` requests to `http://127.0.0.1:8000`,
so the frontend can call the API without hard-coding the backend URL in its
request.

## Upload a document

Select a PDF, PNG, JPG, or JPEG file on the page and choose **Upload document**.
Valid uploads are stored under `backend/storage/uploads/` with a generated
document ID as the stored filename. The API accepts files up to 25 MB and
returns the document ID, original filename, MIME file type, and upload status.
Unsupported extensions, mismatched MIME types, invalid file signatures, and
files over the size limit are rejected.

The upload endpoint is `POST /api/documents` and expects a multipart form field
named `file`. For example:

```powershell
curl.exe -F "file=@C:\path\to\diagram.pdf" http://127.0.0.1:8000/api/documents
```

The response contains `document_id`, `filename`, `file_type`, and `status`.

## Extract embedded PDF text

After uploading a PDF, choose **Extract PDF text**. The API reads the stored
PDF with PyMuPDF and returns its page count and each page's extracted text.
Pages with no extractable text are returned with an empty `text` value. The UI
notes that these pages may contain outlined/vector text or scanned content;
this text-only endpoint does not perform OCR.
The complete processing summary is also saved to
`backend/storage/processed/{document_id}.json`.

The endpoint is `POST /api/documents/{document_id}/process`. For example:

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/documents/YOUR_DOCUMENT_ID/process
```

The response contains `document_id`, `filename`, `page_count`, and `pages`,
where each page includes a one-based `page_number` and its extracted `text`.
New uploads save the original filename in sidecar metadata so it is available
when processing the document.

## Recognize PDF and image text

After uploading a PDF, PNG, JPG, or JPEG, choose **Extract detected text
regions**. OCR results include text, a bounding box, and Tesseract confidence.
PDF results are page-wise; coordinates are in PDF points. Image coordinates
are in pixels. Pages with selectable PDF text reuse that text and its word
bounds instead of running OCR a second time; confidence is `null` for these
embedded-text regions. Textless pages are rendered by PyMuPDF and processed
with OpenCV preprocessing and Tesseract. If no readable text is found, the
endpoint returns an empty region list for that page or image.

Scanned PDF pages are rendered at 300 DPI. OCR preprocessing converts pages
to grayscale, enlarges them 1.5x, applies median noise reduction and Otsu
thresholding, then uses Tesseract's sparse-text-with-orientation mode (PSM 12).
Regions with invalid bounds or zero/invalid confidence are omitted.

The endpoint is `POST /api/documents/{document_id}/ocr`. A missing Tesseract
executable produces HTTP 503 with an installation hint.

OCR responses also contain `text_lines`, `layout_blocks`, and `tables`. These
fields are reconstructed from OCR word boxes only. Raw OCR regions remain
available unchanged. A table entry is a layout candidate and does not imply
component or pin identification.

## Identify components and connectors

After OCR, choose **Identify components and connectors**. The endpoint is
`POST /api/documents/{document_id}/identify`. It runs OCR for the uploaded
document, combines OCR text with spatial and image-contour evidence, and
stores the result in `backend/storage/processed/`.

Identification results include item type, component or connector label,
optional pin label and pin number, page number, PDF-point or pixel bounds,
source text, evidence, confidence, and status (`confirmed` or `uncertain`).
Raw OCR regions and unknown regions are returned separately. Missing IDs and
pin numbers are never invented.

Run the backend tests from the `backend` directory:

```powershell
python -m unittest discover -s tests -v
```
