# Electrical Wiring Diagram Extraction System

A minimal FastAPI backend and React + Vite frontend for uploading wiring
diagram documents, analyzing pages, extracting native PDF and OCR text,
rendering source pages, classifying electrical text, and preparing manually
reviewed annotation datasets.
Model training and electrical connectivity reconstruction are not implemented.

## Project structure

```text
backend/
  app/
    api/routes/health.py       Health-check endpoint
    api/routes/documents.py    Document upload endpoint
    api/routes/analysis.py     Page analysis and page-image endpoints
    api/routes/symbol_detection.py  Symbol region detection endpoints
    api/routes/electrical_text.py  Electrical text extraction endpoints
    api/routes/wire_geometry.py  Wire geometry endpoints
    api/routes/datasets.py     Annotation and COCO export endpoints
    services/
      document_storage.py      Upload validation, metadata, and local storage
      page_analysis.py         Page rendering, classification, text, and status
      symbol_detection.py      Replaceable geometry-based region proposals
      electrical_text.py       Text-only rule classification and normalization
      wire_geometry.py         Wire segments and visual intersection candidates
      annotation_dataset.py    Page images, manual labels, and COCO export
      document_processing/
        pdf_extraction.py      PDF page count and text extraction
        ocr_extraction.py      OpenCV preprocessing and Tesseract OCR
      extraction/              Future AI-assisted extraction
      connectivity/             Future connection reconstruction
      validation/               Future result validation
    main.py                    FastAPI app and CORS setup
  tests/test_page_analysis.py  Page analysis, rendering, and error tests
  tests/test_symbol_detection.py Detection schema and page edge cases
  tests/test_electrical_text.py Electrical text categories and persistence
  tests/test_wire_geometry.py  Wire geometry and intersection evidence tests
  requirements.txt             Backend dependencies
frontend/
  src/
    App.jsx                    Upload, text extraction, OCR, and results page
    PageAnalysisResults.jsx    Per-page analysis output and previews
    AnnotationWorkspace.jsx    Manual box annotation and review UI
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

## Analyze document pages

After uploading a supported PDF, PNG, JPG, or JPEG, choose **Analyze document
pages**. Every PDF page is processed independently and rendered to PNG at 300
DPI. An uploaded image is treated as one page and copied unchanged. The stage
extracts native PDF words and their bounding boxes, then uses the existing OCR
stage for pages without native text. Native PDF coordinates are in PDF points;
OCR coordinates are in PDF points for PDFs and pixels for uploaded images.

Each page records original dimensions, page rotation, content sources, native
and OCR text regions, a rendered-page reference, and its own processing status.
Classification distinguishes `native_text`, `scanned_content`, `mixed`,
`raster_image`, `visual_only`, and `empty`. A PDF page is considered scanned
when embedded raster images cover at least 60% of the page; vector drawings and
small raster logos remain `visual_only` when native text is absent. Uploaded
PNG/JPG/JPEG files are labeled `raster_image` because their origin cannot be
reliably inferred from file format alone. This is a content-source
classification, not an electrical-component classifier. OCR failures are
recorded per page and do not discard successfully rendered pages.

Results are stored at
`backend/storage/page_analysis/{document_id}/analysis.json`; page images are
stored alongside it in `pages/`. The source upload is retained unchanged and
the analysis contains its document ID and SHA-256 checksum. Use
`POST /api/documents/{document_id}/analyze` to run or refresh analysis,
`GET /api/documents/{document_id}/analysis` to retrieve the stored JSON, and
`GET /api/documents/{document_id}/analysis/pages/{page_number}/image` to fetch a
rendered page image. The results view overlays OCR regions in teal and native
PDF text regions in green. Select a box or its text-list entry to highlight it
and inspect text, confidence, source, page, and original coordinates. PDF
coordinates are scaled by the render DPI for display; native text boxes also
use the recorded page rotation matrix. The stored OCR/native region arrays are
not altered for display.

Run the page-analysis regression tests from `backend/` with:

```powershell
python -m unittest discover -s tests -p test_page_analysis.py -v
```

## Detect symbol regions

After **Analyze document pages** completes, choose **Detect symbol regions**.
The local, replaceable detector reads the saved rendered page images and page
analysis text boxes. It masks text boxes, suppresses long horizontal/vertical
strokes, and groups remaining nearby visual regions using OpenCV. This is a
geometry-only proposal method, not a trained symbol classifier. Candidate
labels remain `AMBIGUOUS`, component categories remain `null`, and the numeric
score describes geometric proposal salience, not the probability that a box is
an electrical symbol. A missing or unreadable page image produces an
`UNREADABLE` full-page record. Empty pages return no candidates. Crossings are
not interpreted as junctions or electrical connections.

Nearby OCR/native text is attached only when its bounding box falls within a
page-relative distance threshold; association does not change the candidate
label or category. Text/OCR records and Task 7 overlays are not modified.
Results are stored at
`backend/storage/symbol_detection/{document_id}/detections.json`.

`POST /api/documents/{document_id}/detect-symbols` runs detection against an
existing Task 6 analysis. `GET /api/documents/{document_id}/symbol-detections`
retrieves the stored result. Each page contains a status and a `detections`
array. Each detection includes `page_number`, `source_document_id`, `bbox`,
`coordinate_units`, `coordinate_frame`, `label`, `component_category`,
`confidence_score`, `score_type`, `status`, `evidence`, and `associated_text`.
For PDFs, candidate boxes are stored in the rendered page's PDF-point frame;
image uploads use pixels. The viewer shows these proposals in amber, separately
from OCR/native boxes, and highlights a selected proposal without replacing OCR
selection.

No symbol-recognition accuracy is claimed: this project has not been validated
against independently labeled representative diagrams. Run the detector tests
from `backend/` with:

```powershell
python -m unittest discover -s tests -p test_symbol_detection.py -v
```

## Extract electrical text

After **Analyze document pages** completes, choose **Extract electrical text**.
The extractor reads the saved native PDF and OCR regions and writes a separate
artifact at
`backend/storage/electrical_text/{document_id}/electrical_text.json`. It does
not edit OCR text, boxes, confidence, or the page-analysis JSON.

Explicit numeric units can support `electrical_rating`; explicit AWG or mm2
units can support `wire_gauge`; a recognized color token is classified as
`wire_colour` only when nearby text supplies wire/color context. Generic
connector/reference formats and pin text use nearby same-line words when
available. Multiword descriptions that might be component labels remain
`AMBIGUOUS`; no component names or electrical meaning are inferred from a
phrase alone. Short identifiers such as `A1` remain ambiguous between pin and
reference interpretations without pin context. Unmatched text is retained as
`unknown`/`UNCLASSIFIED`; non-alphanumeric or very low-confidence short text is
retained as `UNREADABLE`.

Every result preserves `raw_text`, original `bbox`, page, source, and source
OCR confidence. `normalized_value` is a separate field and is only populated
when a rule supports a normalization. The additional `confidence` is a
0–1 rule-evidence score, not a calibrated probability; `source_confidence`
retains the OCR confidence separately. Nearby Task 8 proposals are included
only when their boxes fall within a page-relative spatial threshold and are
marked `spatially_nearby_not_attributed`; they do not assign a category.

`POST /api/documents/{document_id}/extract-electrical-text` computes and stores
the result; `GET /api/documents/{document_id}/electrical-text` retrieves it.
The response contains a `pages` array, each with a `results` array holding
`raw_text`, `normalized_value`, `category`, `candidate_categories`,
`classification_status`, evidence, source/confidence, original coordinates,
and visual associations. The viewer's structured electrical-text list can
select the corresponding original OCR/native region without replacing the
existing overlays.

Run the electrical-text tests from `backend/` with:

```powershell
python -m unittest discover -s tests -p test_electrical_text.py -v
```

## Detect wire geometry

After page analysis, choose **Detect wire geometry**. This stage reads the saved
rendered page images and Task 6 text boxes, masks text regions, and uses OpenCV
Canny edges plus probabilistic Hough lines to propose horizontal, vertical, and
angled wire-segment candidates. Geometric endpoints, bends, branches, and
intersections are recorded separately. A dense center-pixel ink test can mark
a `CONFIRMED_VISUAL_JUNCTION`; an undotted through-crossing is a
`SIMPLE_CROSSING`; T/branch structures are `POSSIBLE_JUNCTION`; uncertain cases
are `UNCERTAIN_INTERSECTION`. These describe visual evidence only. Every record
keeps `electrical_connection` as `NOT_INFERRED`.

Segments retain page number, original page coordinates, coordinate units,
orientation, candidate status, and a geometry score. Wire colour and gauge
default to `NOT_SPECIFIED`; they are filled only when a nearby Task 9 text item
is spatially associated and its category is `CLASSIFIED` with a normalized
value. Conflicting or ambiguous text does not assign a value. Nearby labels
include their distance and an association type; they do not establish
source/destination or connectivity.

Results are stored at
`backend/storage/wire_detection/{document_id}/wire_geometry.json`.
`POST /api/documents/{document_id}/detect-wires` computes the geometry and
`GET /api/documents/{document_id}/wire-detection` retrieves it. The response
contains page-level `segments`, `nodes`, and `intersections`; each segment has
`start`, `end`, `bbox`, `orientation`, `wire_colour`, `wire_gauge`, and any
spatially associated Task 9 text. Intersection/node records include a visual
status and explicitly state that electrical connection is not inferred.

Hough proposals can fragment a path, include non-wire drawing strokes, or miss
short/faint lines. The dot heuristic is not proof of electrical connectivity.
This task does not trace paths, assign source/destination components, or infer
electrical connectivity. Run its tests from `backend/` with:

```powershell
python -m unittest discover -s tests -p test_wire_geometry.py -v
```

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

## Annotate and export a training dataset

After uploading a diagram, use **Create annotation dataset** in the
**Diagram annotations** section. PDF pages are rendered to PNG at 300 DPI for
annotation; uploaded image pages are copied byte-for-byte. The source upload is
never modified, and its document ID, filename, page number, and source checksum
are retained in dataset metadata.

Choose a page and class, then drag over the source image to create a bounding
box. Boxes use pixel coordinates and are checked against the page dimensions.
New boxes are manual labels marked `needs_review`. Select a label to correct its
class or coordinates, mark it reviewed, or delete it. OCR text and visual
detection results are not imported as ground truth. Automatic candidates are
stored separately from manual labels. The candidate API accepts proposals from
an external detector, but this project does not currently generate candidates.

Datasets are stored under `backend/storage/datasets/{dataset_id}/`:

```text
dataset.json
images/page_0001.png
annotations/ground_truth.json
annotations/candidates.json
```

`ground_truth.json` contains manually created boxes and their review status;
`candidates.json` is a separate, initially empty collection reserved for future
automatic proposals. The **Download COCO package (.zip)** link contains the
COCO JSON and page images; the adjacent **COCO JSON** link downloads the JSON
alone. Only manual annotations marked `reviewed` are included. COCO image
records also retain `source_document_id` and `page_number`; image files are
referenced by paths relative to the dataset directory.

The dataset API is rooted at `/api/datasets`: `POST /api/datasets` creates a
dataset from `{ "document_id": "..." }`; `GET /api/datasets/{dataset_id}`
loads it; annotations can be created, updated, and deleted at
`/api/datasets/{dataset_id}/annotations`; and
`POST /api/datasets/{dataset_id}/candidates` stores automatic proposals without
promoting them to ground truth. `GET /api/datasets/{dataset_id}/export/coco`
exports JSON, while `GET /api/datasets/{dataset_id}/export/coco.zip` packages
the JSON with the page images.

Verify the service logic and frontend build with:

```powershell
cd backend
.\.venv\Scripts\python.exe -m unittest discover -s tests -p test_annotation_dataset.py -v
cd ..\frontend
npm run build
```

For an end-to-end check, start both servers, upload a diagram, create a dataset,
draw at least one box, mark it reviewed, and download the COCO export. Confirm
the exported annotation has the expected `category_id`, pixel `bbox`,
`source_document_id`, and `page_number`. An unreviewed box should appear in
`ground_truth.json` but not in the COCO `annotations` array.

Run the backend tests from the `backend` directory:

```powershell
python -m unittest discover -s tests -v
```
