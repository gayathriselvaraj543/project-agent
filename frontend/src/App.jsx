import { useEffect, useState } from "react";
import AnnotationWorkspace from "./AnnotationWorkspace.jsx";
import PageAnalysisResults from "./PageAnalysisResults.jsx";

const initialHealth = { status: "checking", message: "Checking backend…" };

function LayoutResults({ textLines, layoutBlocks, tables, coordinateUnits, documentId, pageNumber }) {
  const pageSuffix =
    pageNumber === undefined ? "" : `&page=${encodeURIComponent(pageNumber)}`;

  return (
    <div className="layout-results">
      {textLines.length > 0 && (
        <details open>
          <summary>Reconstructed text lines ({textLines.length})</summary>
          <ul className="layout-lines">
            {textLines.map((line, index) => (
              <li key={`${line.text}-${line.bbox.x0}-${line.bbox.y0}-${index}`}>
                <strong>{line.text || "Unreadable line"}</strong>
                <div>
                  Orientation: {line.orientation} · {line.source_region_count} OCR regions
                  {line.confidence !== null && ` · ${line.confidence.toFixed(1)}%`}
                </div>
                <a
                  href={`/api/documents/${encodeURIComponent(documentId)}/region?x0=${line.bbox.x0}&y0=${line.bbox.y0}&x1=${line.bbox.x1}&y1=${line.bbox.y1}${pageSuffix}`}
                  target="_blank"
                  rel="noreferrer"
                >
                  Inspect original region
                </a>
              </li>
            ))}
          </ul>
        </details>
      )}

      {layoutBlocks.length > 0 && (
        <details>
          <summary>Text blocks ({layoutBlocks.length})</summary>
          <ul className="layout-lines">
            {layoutBlocks.map((block, index) => (
              <li key={`${block.text}-${block.bbox.x0}-${block.bbox.y0}-${index}`}>
                <strong>{block.text || "Unreadable block"}</strong>
                <div>
                  {block.line_count} lines · {block.orientations.join(", ")}
                </div>
                <a
                  href={`/api/documents/${encodeURIComponent(documentId)}/region?x0=${block.bbox.x0}&y0=${block.bbox.y0}&x1=${block.bbox.x1}&y1=${block.bbox.y1}${pageSuffix}`}
                  target="_blank"
                  rel="noreferrer"
                >
                  Inspect original region
                </a>
              </li>
            ))}
          </ul>
        </details>
      )}

      {tables.length > 0 && (
        <details>
          <summary>Table candidates ({tables.length})</summary>
          {tables.map((table, tableIndex) => (
            <div
              className="layout-table"
              key={`${table.column_count}-${table.row_count}-${tableIndex}`}
            >
              <strong>
                {table.row_count} rows · {table.column_count} detected columns
              </strong>
              <a
                href={`/api/documents/${encodeURIComponent(documentId)}/region?x0=${table.bbox.x0}&y0=${table.bbox.y0}&x1=${table.bbox.x1}&y1=${table.bbox.y1}${pageSuffix}`}
                target="_blank"
                rel="noreferrer"
              >
                Inspect original table region
              </a>
            </div>
          ))}
        </details>
      )}
    </div>
  );
}

function OCRRegions({ regions, coordinateUnits }) {
  if (regions.length === 0) {
    return (
      <p className="page-no-text">
        No readable text was detected in this page or image.
      </p>
    );
  }

  return (
    <ul className="ocr-regions">
      {regions.map((region, index) => (
        <li
          className="ocr-region"
          key={`${index}-${region.bbox.x0}-${region.bbox.y0}`}
        >
          <strong>{region.text}</strong>
          <dl>
            <dt>Bounds ({coordinateUnits})</dt>
            <dd>
              {region.bbox.x0}, {region.bbox.y0}, {region.bbox.x1},{" "}
              {region.bbox.y1}
            </dd>
            <dt>Confidence</dt>
            <dd>
              {region.confidence === null || region.confidence === undefined
                ? "Not applicable (embedded PDF text)"
                : `${region.confidence.toFixed(1)}%`}
            </dd>
          </dl>
        </li>
      ))}
    </ul>
  );
}

function VisualGeometryResults({ result }) {
  const geometry = result.visual_geometry;
  if (!geometry) {
    return null;
  }

  const categories = [
    ["Visual line candidates", geometry.lines ?? []],
    ["Visual intersection candidates", geometry.intersections ?? []],
    ["Visual contour candidates", geometry.contours ?? []],
  ];

  return (
    <details className="visual-geometry">
      <summary>Inspect raw visual geometry</summary>
      {categories.map(([title, candidates]) => (
        <section key={title}>
          <h3>{title}</h3>
          {candidates.length === 0 ? (
            <p className="page-no-text">No candidates detected.</p>
          ) : (
            <ul>
              {candidates.slice(0, 100).map((candidate, index) => (
                <li
                  key={`${candidate.page_number}-${candidate.bbox.x0}-${candidate.bbox.y0}-${index}`}
                >
                  <strong>{candidate.source_text}</strong>
                  {" "}— Page {candidate.page_number}
                  {" "}
                  <a
                    href={`/api/documents/${encodeURIComponent(
                      result.document_id,
                    )}/region?page=${candidate.page_number}&x0=${candidate.bbox.x0}&y0=${candidate.bbox.y0}&x1=${candidate.bbox.x1}&y1=${candidate.bbox.y1}`}
                    target="_blank"
                    rel="noreferrer"
                  >
                    Original region
                  </a>
                  <small>{candidate.evidence}</small>
                </li>
              ))}
            </ul>
          )}
        </section>
      ))}
    </details>
  );
}

function IdentificationResults({ result }) {
  if (!result.items.length) {
    return (
      <p className="page-no-text">
        No clearly supported components or connectors were identified.
      </p>
    );
  }

  return (
    <ul className="identification-items">
      {result.items.map((item, index) => (
        <li
          className="identification-item"
          key={`${item.item_type}-${item.page_number}-${item.source_text}-${index}`}
        >
          <div className="identification-heading">
            <strong>
              {item.item_type === "connector"
                ? item.connector_id
                : item.item_type === "pin"
                  ? `Pin ${item.pin_label}`
                  : item.item_type === "wire_label"
                    ? `Wire ${item.wire_label}`
                    : item.label}
            </strong>
            <span className={`identification-status status--${item.status}`}>
              {item.status}
            </span>
          </div>
          <dl>
            <dt>Type</dt>
            <dd>{item.component_type || item.item_type}</dd>
            <dt>Page</dt>
            <dd>{item.page_number}</dd>
            <dt>Source</dt>
            <dd>{item.source_text}</dd>
            <dt>Bounds ({result.coordinate_units})</dt>
            <dd>
              {item.bbox.x0}, {item.bbox.y0}, {item.bbox.x1}, {item.bbox.y1}
            </dd>
            <dt>Confidence</dt>
            <dd>
              {item.confidence === null
                ? "Not measured"
                : `${item.confidence.toFixed(1)}%`}
            </dd>
            <dt>Evidence</dt>
            <dd>{item.evidence}</dd>
            <dt>Original region</dt>
            <dd>
              <a
                href={`/api/documents/${encodeURIComponent(
                  result.document_id,
                )}/region?page=${item.page_number}&x0=${item.bbox.x0}&y0=${item.bbox.y0}&x1=${item.bbox.x1}&y1=${item.bbox.y1}`}
                target="_blank"
                rel="noreferrer"
              >
                Inspect original image region
              </a>
            </dd>
          </dl>
        </li>
      ))}
    </ul>
  );
}

function App() {
  const [health, setHealth] = useState(initialHealth);
  const [selectedFile, setSelectedFile] = useState(null);
  const [uploadedDocument, setUploadedDocument] = useState(null);
  const [pageAnalysisResult, setPageAnalysisResult] = useState(null);
  const [pageAnalysisError, setPageAnalysisError] = useState("");
  const [isAnalyzingPages, setIsAnalyzingPages] = useState(false);
  const [symbolDetectionResult, setSymbolDetectionResult] = useState(null);
  const [symbolDetectionError, setSymbolDetectionError] = useState("");
  const [isDetectingSymbols, setIsDetectingSymbols] = useState(false);
  const [electricalTextResult, setElectricalTextResult] = useState(null);
  const [electricalTextError, setElectricalTextError] = useState("");
  const [isExtractingElectricalText, setIsExtractingElectricalText] = useState(false);
  const [wireGeometryResult, setWireGeometryResult] = useState(null);
  const [wireGeometryError, setWireGeometryError] = useState("");
  const [isDetectingWires, setIsDetectingWires] = useState(false);
  const [uploadError, setUploadError] = useState("");
  const [isUploading, setIsUploading] = useState(false);
  const [processingResult, setProcessingResult] = useState(null);
  const [processingError, setProcessingError] = useState("");
  const [isProcessing, setIsProcessing] = useState(false);
  const [ocrResult, setOcrResult] = useState(null);
  const [ocrError, setOcrError] = useState("");
  const [isOcrRunning, setIsOcrRunning] = useState(false);
  const [identificationResult, setIdentificationResult] = useState(null);
  const [identificationError, setIdentificationError] = useState("");
  const [isIdentifying, setIsIdentifying] = useState(false);

  async function handleUpload(event) {
    event.preventDefault();
    if (!selectedFile) {
      setUploadError("Choose a PDF, PNG, JPG, or JPEG file to upload.");
      return;
    }

    setIsUploading(true);
    setUploadError("");
    setUploadedDocument(null);
    setPageAnalysisResult(null);
    setPageAnalysisError("");
    setSymbolDetectionResult(null);
    setSymbolDetectionError("");
    setElectricalTextResult(null);
    setElectricalTextError("");
    setWireGeometryResult(null);
    setWireGeometryError("");
    setProcessingResult(null);
    setProcessingError("");
    setOcrResult(null);
    setOcrError("");
    setIdentificationResult(null);
    setIdentificationError("");

    const formData = new FormData();
    formData.append("file", selectedFile);

    try {
      const response = await fetch("/api/documents", {
        method: "POST",
        body: formData,
      });
      const result = await response.json().catch(() => null);

      if (!response.ok) {
        throw new Error(
          result?.detail || `Upload failed (HTTP ${response.status}).`,
        );
      }
      if (!result) {
        throw new Error("The server returned an invalid upload response.");
      }

      setUploadedDocument(result);
    } catch (error) {
      setUploadError(
        error instanceof Error
          ? error.message
          : "Upload failed. Check the backend connection and try again.",
      );
    } finally {
      setIsUploading(false);
    }
  }

  async function handleProcessPdf() {
    if (!uploadedDocument) {
      return;
    }

    setIsProcessing(true);
    setProcessingError("");
    setProcessingResult(null);

    try {
      const response = await fetch(
        `/api/documents/${encodeURIComponent(uploadedDocument.document_id)}/process`,
        { method: "POST" },
      );
      const result = await response.json().catch(() => null);

      if (!response.ok) {
        throw new Error(
          result?.detail || `PDF processing failed (HTTP ${response.status}).`,
        );
      }
      if (!result) {
        throw new Error("The server returned an invalid processing response.");
      }

      setProcessingResult(result);
    } catch (error) {
      setProcessingError(
        error instanceof Error
          ? error.message
          : "PDF processing failed. Check the backend connection and try again.",
      );
    } finally {
      setIsProcessing(false);
    }
  }

  async function handleOcr() {
    if (!uploadedDocument) {
      return;
    }

    setIsOcrRunning(true);
    setOcrError("");
    setOcrResult(null);

    try {
      const response = await fetch(
        `/api/documents/${encodeURIComponent(uploadedDocument.document_id)}/ocr`,
        { method: "POST" },
      );
      const result = await response.json().catch(() => null);

      if (!response.ok) {
        throw new Error(
          result?.detail || `OCR failed (HTTP ${response.status}).`,
        );
      }
      if (!result) {
        throw new Error("The server returned an invalid OCR response.");
      }

      setOcrResult(result);
    } catch (error) {
      setOcrError(
        error instanceof Error
          ? error.message
          : "OCR failed. Check the backend connection and try again.",
      );
    } finally {
      setIsOcrRunning(false);
    }
  }

  async function handlePageAnalysis() {
    if (!uploadedDocument) return;
    setIsAnalyzingPages(true);
    setPageAnalysisError("");
    setPageAnalysisResult(null);
    setSymbolDetectionResult(null);
    setSymbolDetectionError("");
    setElectricalTextResult(null);
    setElectricalTextError("");
    setWireGeometryResult(null);
    setWireGeometryError("");
    try {
      const response = await fetch(
        `/api/documents/${encodeURIComponent(uploadedDocument.document_id)}/analyze`,
        { method: "POST" },
      );
      const result = await response.json().catch(() => null);
      if (!response.ok) {
        throw new Error(result?.detail || `Page analysis failed (HTTP ${response.status}).`);
      }
      if (!result) throw new Error("The server returned an invalid analysis response.");
      setPageAnalysisResult(result);
    } catch (error) {
      setPageAnalysisError(
        error instanceof Error ? error.message : "Page analysis failed.",
      );
    } finally {
      setIsAnalyzingPages(false);
    }
  }

  async function handleSymbolDetection() {
    if (!uploadedDocument || !pageAnalysisResult) return;
    setIsDetectingSymbols(true);
    setSymbolDetectionError("");
    setSymbolDetectionResult(null);
    try {
      const response = await fetch(
        `/api/documents/${encodeURIComponent(uploadedDocument.document_id)}/detect-symbols`,
        { method: "POST" },
      );
      const result = await response.json().catch(() => null);
      if (!response.ok) {
        throw new Error(result?.detail || `Region detection failed (HTTP ${response.status}).`);
      }
      if (!result) throw new Error("The server returned an invalid detection response.");
      setSymbolDetectionResult(result);
    } catch (error) {
      setSymbolDetectionError(
        error instanceof Error ? error.message : "Region detection failed.",
      );
    } finally {
      setIsDetectingSymbols(false);
    }
  }

  async function handleElectricalTextExtraction() {
    if (!uploadedDocument || !pageAnalysisResult) return;
    setIsExtractingElectricalText(true);
    setElectricalTextError("");
    setElectricalTextResult(null);
    try {
      const response = await fetch(
        `/api/documents/${encodeURIComponent(uploadedDocument.document_id)}/extract-electrical-text`,
        { method: "POST" },
      );
      const result = await response.json().catch(() => null);
      if (!response.ok) {
        throw new Error(result?.detail || `Electrical text extraction failed (HTTP ${response.status}).`);
      }
      if (!result) throw new Error("The server returned an invalid electrical-text response.");
      setElectricalTextResult(result);
    } catch (error) {
      setElectricalTextError(
        error instanceof Error ? error.message : "Electrical text extraction failed.",
      );
    } finally {
      setIsExtractingElectricalText(false);
    }
  }

  async function handleWireDetection() {
    if (!uploadedDocument || !pageAnalysisResult) return;
    setIsDetectingWires(true);
    setWireGeometryError("");
    setWireGeometryResult(null);
    try {
      const response = await fetch(
        `/api/documents/${encodeURIComponent(uploadedDocument.document_id)}/detect-wires`,
        { method: "POST" },
      );
      const result = await response.json().catch(() => null);
      if (!response.ok) {
        throw new Error(result?.detail || `Wire detection failed (HTTP ${response.status}).`);
      }
      if (!result) throw new Error("The server returned an invalid wire geometry response.");
      setWireGeometryResult(result);
    } catch (error) {
      setWireGeometryError(
        error instanceof Error ? error.message : "Wire detection failed.",
      );
    } finally {
      setIsDetectingWires(false);
    }
  }

  async function handleIdentification() {
    if (!uploadedDocument) {
      return;
    }
    setIdentificationError("");
    setIdentificationResult(null);

    try {
      const response = await fetch(
        `/api/documents/${encodeURIComponent(uploadedDocument.document_id)}/identify`,
        { method: "POST" },
      );
      const result = await response.json().catch(() => null);

      if (!response.ok) {
        throw new Error(
          result?.detail || `Identification failed (HTTP ${response.status}).`,
        );
      }
      if (!result) {
        throw new Error("The server returned an invalid identification response.");
      }

      setIdentificationResult(result);
    } catch (error) {
      setIdentificationError(
        error instanceof Error
          ? error.message
          : "Identification failed. Check the backend connection and try again.",
      );
    } finally {
      setIsIdentifying(false);
    }
  }

  useEffect(() => {
    const controller = new AbortController();

    async function checkBackend() {
      try {
        const response = await fetch("/api/health", {
          signal: controller.signal,
        });

        if (!response.ok) {
          throw new Error(`Backend returned HTTP ${response.status}`);
        }

        const result = await response.json();
        setHealth({
          status: result.status === "ok" ? "connected" : "error",
          message:
            result.status === "ok"
              ? "Backend is reachable"
              : "Backend returned an unexpected response",
        });
      } catch (error) {
        if (error.name !== "AbortError") {
          setHealth({
            status: "error",
            message: "Backend is unavailable. Make sure the API is running.",
          });
        }
      }
    }

    checkBackend();
    return () => controller.abort();
  }, []);

  return (
    <main className="page">
      <section className="panel" aria-labelledby="page-title">
        <div className="eyebrow">Electrical systems · workspace</div>
        <h1 id="page-title">Wiring Diagram Extractor</h1>
        <p className="intro">
          A starting point for turning electrical diagrams into structured,
          verifiable data.
        </p>

        <div className={`connection connection--${health.status}`} role="status">
          <span className="status-dot" aria-hidden="true" />
          <div>
            <strong>
              {health.status === "connected"
                ? "API connected"
                : health.status === "checking"
                  ? "Connecting to API"
                  : "API disconnected"}
            </strong>
            <p>{health.message}</p>
          </div>
        </div>

        <form className="upload-form" onSubmit={handleUpload}>
          <label className="section-label" htmlFor="document-file">
            Upload a diagram
          </label>
          <p className="upload-hint">PDF, PNG, JPG, or JPEG · up to 25 MB</p>
          <input
            id="document-file"
            type="file"
            accept=".pdf,.png,.jpg,.jpeg,application/pdf,image/png,image/jpeg"
            disabled={isUploading || isProcessing || isOcrRunning || isAnalyzingPages}
            onChange={(event) => {
              setSelectedFile(event.target.files?.[0] ?? null);
              setUploadedDocument(null);
              setPageAnalysisResult(null);
              setPageAnalysisError("");
              setSymbolDetectionResult(null);
              setSymbolDetectionError("");
              setElectricalTextResult(null);
              setElectricalTextError("");
              setUploadError("");
              setProcessingResult(null);
              setProcessingError("");
              setOcrResult(null);
              setOcrError("");
              setIdentificationResult(null);
              setIdentificationError("");
            }}
          />
          <button
            type="submit"
            disabled={
              !selectedFile || isUploading || isProcessing || isOcrRunning || isAnalyzingPages
            }
          >
            {isUploading ? "Uploading…" : "Upload document"}
          </button>
        </form>

        {uploadError && (
          <p className="upload-message upload-message--error" role="alert">
            {uploadError}
          </p>
        )}

        {uploadedDocument && (
          <section className="document-result" aria-live="polite">
            <span className="section-label">Document uploaded</span>
            <dl>
              <div>
                <dt>Filename</dt>
                <dd>{uploadedDocument.filename}</dd>
              </div>
              <div>
                <dt>File type</dt>
                <dd>{uploadedDocument.file_type}</dd>
              </div>
              <div>
                <dt>Document ID</dt>
                <dd>{uploadedDocument.document_id}</dd>
              </div>
              <div>
                <dt>Status</dt>
                <dd>{uploadedDocument.status}</dd>
              </div>
            </dl>
            {uploadedDocument.file_type === "application/pdf" && (
              <button
                className="process-button"
                type="button"
                onClick={handleProcessPdf}
                disabled={isProcessing || isOcrRunning}
              >
                {isProcessing ? "Extracting PDF text…" : "Extract PDF text"}
              </button>
            )}
            <button
              className="process-button"
              type="button"
              onClick={handlePageAnalysis}
              disabled={isProcessing || isOcrRunning || isIdentifying || isAnalyzingPages}
            >
              {isAnalyzingPages ? "Analyzing document pages…" : "Analyze document pages"}
            </button>
            <button
              className="process-button"
              type="button"
              onClick={handleSymbolDetection}
              disabled={!pageAnalysisResult || isProcessing || isOcrRunning || isIdentifying || isAnalyzingPages || isDetectingSymbols}
              title={pageAnalysisResult ? "Propose visual regions on analyzed pages" : "Run page analysis first"}
            >
              {isDetectingSymbols ? "Finding symbol regions…" : "Detect symbol regions"}
            </button>
            <button
              className="process-button"
              type="button"
              onClick={handleElectricalTextExtraction}
              disabled={!pageAnalysisResult || isProcessing || isOcrRunning || isIdentifying || isAnalyzingPages || isExtractingElectricalText}
              title={pageAnalysisResult ? "Classify stored OCR and native text regions" : "Run page analysis first"}
            >
              {isExtractingElectricalText ? "Classifying electrical text…" : "Extract electrical text"}
            </button>
            <button
              className="process-button"
              type="button"
              onClick={handleWireDetection}
              disabled={!pageAnalysisResult || isProcessing || isOcrRunning || isIdentifying || isAnalyzingPages || isDetectingWires}
              title={pageAnalysisResult ? "Detect wire geometry without inferring connectivity" : "Run page analysis first"}
            >
              {isDetectingWires ? "Detecting wire geometry…" : "Detect wire geometry"}
            </button>
            <button
              className="process-button"
              type="button"
              onClick={handleOcr}
              disabled={isProcessing || isOcrRunning || isIdentifying || isAnalyzingPages}
            >
              {isOcrRunning ? "Running OCR…" : "Extract detected text regions"}
            </button>
            <button
              className="process-button"
              type="button"
              onClick={handleIdentification}
              disabled={isProcessing || isOcrRunning || isIdentifying || isAnalyzingPages}
            >
              {isIdentifying
                ? "Identifying components…"
                : "Identify components and connectors"}
            </button>
          </section>
        )}

        {processingError && (
          <p className="upload-message upload-message--error" role="alert">
            {processingError}
          </p>
        )}

        {pageAnalysisError && (
          <p className="upload-message upload-message--error" role="alert">
            {pageAnalysisError}
          </p>
        )}

        {symbolDetectionError && (
          <p className="upload-message upload-message--error" role="alert">
            {symbolDetectionError}
          </p>
        )}

        {electricalTextError && (
          <p className="upload-message upload-message--error" role="alert">
            {electricalTextError}
          </p>
        )}

        {wireGeometryError && (
          <p className="upload-message upload-message--error" role="alert">
            {wireGeometryError}
          </p>
        )}

        {pageAnalysisResult && (
          <PageAnalysisResults
            analysis={pageAnalysisResult}
            symbolDetectionResult={symbolDetectionResult}
            electricalTextResult={electricalTextResult}
            wireGeometryResult={wireGeometryResult}
          />
        )}

        {processingResult && (
          <section className="processing-result" aria-live="polite">
            <span className="section-label">Extracted PDF text</span>
            <p className="upload-hint">
              {processingResult.page_count}{" "}
              {processingResult.page_count === 1 ? "page" : "pages"} in{" "}
              {processingResult.filename}
            </p>
            {processingResult.pages.map((page) => (
              <article className="pdf-page" key={page.page_number}>
                <h2>Page {page.page_number}</h2>
                {page.text.trim() ? (
                  <pre className="page-text">{page.text}</pre>
                ) : (
                  <p className="page-no-text">
                    No embedded text was found. Labels may be outlined/vector
                    graphics or scanned content; OCR is not performed.
                  </p>
                )}
              </article>
            ))}
          </section>
        )}

        {ocrError && (
          <p className="upload-message upload-message--error" role="alert">
            {ocrError}
          </p>
        )}

        {ocrResult && (
          <section className="processing-result" aria-live="polite">
            <span className="section-label">OCR text regions</span>
            <p className="upload-hint">
              Coordinates are in{" "}
              {ocrResult.coordinate_units === "pdf_points"
                ? "PDF points"
                : "image pixels"}
              . Embedded PDF text is reused without OCR.
            </p>
            {ocrResult.pages
              ? ocrResult.pages.map((page) => (
                  <article className="pdf-page" key={page.page_number}>
                    <h2>Page {page.page_number}</h2>
                    <p className="ocr-source">
                      {page.source === "embedded_text"
                        ? "Embedded PDF text · OCR skipped"
                        : "Recognized by OCR"}
                    </p>
                    <OCRRegions
                      regions={page.regions}
                      coordinateUnits={ocrResult.coordinate_units}
                    />
                    <LayoutResults
                      textLines={page.text_lines ?? []}
                      layoutBlocks={page.layout_blocks ?? []}
                      tables={page.tables ?? []}
                      coordinateUnits={ocrResult.coordinate_units}
                      documentId={ocrResult.document_id}
                      pageNumber={page.page_number}
                    />
                  </article>
                ))
              : (
                  <>
                    <OCRRegions
                      regions={ocrResult.regions ?? []}
                      coordinateUnits={ocrResult.coordinate_units}
                    />
                    <LayoutResults
                      textLines={ocrResult.text_lines ?? []}
                      layoutBlocks={ocrResult.layout_blocks ?? []}
                      tables={ocrResult.tables ?? []}
                      coordinateUnits={ocrResult.coordinate_units}
                      documentId={ocrResult.document_id}
                    />
                  </>
                )}
          </section>
        )}

        {identificationError && (
          <p className="upload-message upload-message--error" role="alert">
            {identificationError}
          </p>
        )}

        {identificationResult && (
          <section className="processing-result" aria-live="polite">
            <span className="section-label">Identified components and connectors</span>
            <p className="upload-hint">
              {identificationResult.item_count}{" "}
              {identificationResult.item_count === 1 ? "item" : "items"} found in{" "}
              {identificationResult.filename}
            </p>
            <div className="identification-counts">
              <span>{identificationResult.counts.ocr_regions} OCR regions</span>
              <span>{identificationResult.counts.components} components</span>
              <span>{identificationResult.counts.connectors} connectors</span>
              <span>{identificationResult.counts.pins} pins</span>
              <span>{identificationResult.counts.wire_labels} wire labels</span>
              <span>{identificationResult.counts.visual_lines} visual lines</span>
              <span>{identificationResult.counts.visual_intersections} visual intersections</span>
              <span>{identificationResult.counts.visual_contours} visual contours</span>
              <span>{identificationResult.counts.unknown} unknown</span>
            </div>
            {identificationResult.unclassified_regions.length > 0 && (
              <details className="unclassified-regions">
                <summary>
                  Inspect {identificationResult.unclassified_regions.length} unclassified OCR regions
                </summary>
                <ul>
                  {identificationResult.unclassified_regions.map((region, index) => (
                    <li key={`${region.page_number}-${region.source_text}-${index}`}>
                      <strong>{region.source_text || "Unreadable region"}</strong>
                      <span>
                        {" "}— Page {region.page_number}, {region.confidence.toFixed(1)}%
                      </span>
                      {" "}
                      <a
                        href={`/api/documents/${encodeURIComponent(
                          identificationResult.document_id,
                        )}/region?page=${region.page_number}&x0=${region.bbox.x0}&y0=${region.bbox.y0}&x1=${region.bbox.x1}&y1=${region.bbox.y1}`}
                        target="_blank"
                        rel="noreferrer"
                      >
                        Original region
                      </a>
                    </li>
                  ))}
                </ul>
              </details>
            )}
            <VisualGeometryResults result={identificationResult} />
            <IdentificationResults result={identificationResult} />
          </section>
        )}
      </section>
      <AnnotationWorkspace documentId={uploadedDocument?.document_id} />
      <footer>
        Text extraction and OCR for uploaded PDFs and images
      </footer>
    </main>
  );
}

export default App;
