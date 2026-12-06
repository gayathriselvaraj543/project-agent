import { useEffect, useRef, useState } from "react";

const classes = [
  ["component", "Component"],
  ["connector", "Connector"],
  ["electrical_symbol", "Electrical symbol"],
  ["junction", "Junction"],
  ["connector_pin_region", "Connector pin region"],
];

async function readResponse(response) {
  const result = await response.json().catch(() => null);
  if (!response.ok) {
    throw new Error(result?.detail || `Request failed (HTTP ${response.status}).`);
  }
  return result;
}

function emptyBox() {
  return { x: "0", y: "0", width: "1", height: "1" };
}

export default function AnnotationWorkspace({ documentId }) {
  const [availableDatasets, setAvailableDatasets] = useState([]);
  const [dataset, setDataset] = useState(null);
  const [pageNumber, setPageNumber] = useState(1);
  const [activeClass, setActiveClass] = useState(classes[0][0]);
  const [selectedId, setSelectedId] = useState(null);
  const [editBox, setEditBox] = useState(emptyBox);
  const [editClass, setEditClass] = useState(classes[0][0]);
  const [markReviewed, setMarkReviewed] = useState(false);
  const [drawing, setDrawing] = useState(null);
  const [error, setError] = useState("");
  const [isBusy, setIsBusy] = useState(false);
  const drawStart = useRef(null);

  useEffect(() => {
    let active = true;
    fetch("/api/datasets")
      .then(readResponse)
      .then((items) => {
        if (active) {
          setAvailableDatasets(
            items.filter(
              (item) => !documentId || item.source_document_id === documentId,
            ),
          );
        }
      })
      .catch((requestError) => {
        if (active) setError(requestError.message);
      });
    return () => {
      active = false;
    };
  }, [documentId]);

  const page = dataset?.pages.find((item) => item.page_number === pageNumber);
  const pageAnnotations = (dataset?.annotations ?? []).filter(
    (item) => item.page_number === pageNumber,
  );
  const selectedAnnotation = pageAnnotations.find((item) => item.id === selectedId);
  const reviewedCount = (dataset?.annotations ?? []).filter(
    (item) => item.review_status === "reviewed",
  ).length;

  async function loadDataset(datasetId) {
    setError("");
    setIsBusy(true);
    try {
      const result = await readResponse(
        await fetch(`/api/datasets/${encodeURIComponent(datasetId)}`),
      );
      setDataset(result);
      setPageNumber(result.pages[0]?.page_number ?? 1);
      setSelectedId(null);
      setAvailableDatasets((items) => [
        result,
        ...items.filter((item) => item.dataset_id !== result.dataset_id),
      ]);
    } catch (requestError) {
      setError(requestError.message);
    } finally {
      setIsBusy(false);
    }
  }

  async function createDataset() {
    setError("");
    setIsBusy(true);
    try {
      const result = await readResponse(
        await fetch("/api/datasets", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ document_id: documentId }),
        }),
      );
      await loadDataset(result.dataset_id);
    } catch (requestError) {
      setError(requestError.message);
      setIsBusy(false);
    }
  }

  function pointFromEvent(event) {
    const bounds = event.currentTarget.getBoundingClientRect();
    return {
      x: Math.max(0, Math.min(page.width, (event.clientX - bounds.left) * page.width / bounds.width)),
      y: Math.max(0, Math.min(page.height, (event.clientY - bounds.top) * page.height / bounds.height)),
    };
  }

  function startDrawing(event) {
    if (!page || event.button !== 0) return;
    event.preventDefault();
    event.currentTarget.setPointerCapture(event.pointerId);
    drawStart.current = pointFromEvent(event);
    setDrawing({ x: drawStart.current.x, y: drawStart.current.y, width: 0, height: 0 });
  }

  function updateDrawing(event) {
    if (!drawStart.current) return;
    const point = pointFromEvent(event);
    const start = drawStart.current;
    setDrawing({
      x: Math.min(start.x, point.x),
      y: Math.min(start.y, point.y),
      width: Math.abs(point.x - start.x),
      height: Math.abs(point.y - start.y),
    });
  }

  async function finishDrawing(event) {
    if (!drawStart.current) return;
    const start = drawStart.current;
    const point = pointFromEvent(event);
    drawStart.current = null;
    setDrawing(null);
    const bbox = {
      x: Math.min(start.x, point.x),
      y: Math.min(start.y, point.y),
      width: Math.abs(point.x - start.x),
      height: Math.abs(point.y - start.y),
    };
    if (bbox.width < 2 || bbox.height < 2) return;

    setError("");
    try {
      await readResponse(
        await fetch(`/api/datasets/${encodeURIComponent(dataset.dataset_id)}/annotations`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ page_number: pageNumber, class_name: activeClass, bbox }),
        }),
      );
      await loadDataset(dataset.dataset_id);
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  function selectAnnotation(annotation) {
    setSelectedId(annotation.id);
    setEditClass(annotation.class_name);
    setEditBox({
      x: String(annotation.bbox.x),
      y: String(annotation.bbox.y),
      width: String(annotation.bbox.width),
      height: String(annotation.bbox.height),
    });
    setMarkReviewed(annotation.review_status === "reviewed");
  }

  async function saveCorrection() {
    if (!selectedAnnotation) return;
    setError("");
    try {
      await readResponse(
        await fetch(
          `/api/datasets/${encodeURIComponent(dataset.dataset_id)}/annotations/${encodeURIComponent(selectedAnnotation.id)}`,
          {
            method: "PUT",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              page_number: pageNumber,
              class_name: editClass,
              bbox: Object.fromEntries(
                Object.entries(editBox).map(([key, value]) => [key, Number(value)]),
              ),
              reviewed: markReviewed,
            }),
          },
        ),
      );
      await loadDataset(dataset.dataset_id);
      setSelectedId(null);
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  async function removeSelected() {
    if (!selectedAnnotation) return;
    setError("");
    try {
      const response = await fetch(
        `/api/datasets/${encodeURIComponent(dataset.dataset_id)}/annotations/${encodeURIComponent(selectedAnnotation.id)}`,
        { method: "DELETE" },
      );
      if (!response.ok) await readResponse(response);
      setSelectedId(null);
      await loadDataset(dataset.dataset_id);
    } catch (requestError) {
      setError(requestError.message);
    }
  }

  return (
    <section className="annotation-workspace" aria-labelledby="annotation-title">
      <div className="annotation-heading">
        <div>
          <span className="section-label">Training data</span>
          <h2 id="annotation-title">Diagram annotations</h2>
        </div>
        {dataset && (
          <div className="annotation-export-actions">
            <a
              className="annotation-export"
              href={`/api/datasets/${encodeURIComponent(dataset.dataset_id)}/export/coco.zip`}
            >
              Download COCO package (.zip)
            </a>
            <a href={`/api/datasets/${encodeURIComponent(dataset.dataset_id)}/export/coco`}>
              COCO JSON
            </a>
          </div>
        )}
      </div>

      {!dataset ? (
        <div className="annotation-start">
          <p>
            {documentId
              ? "Annotations are entered manually. OCR and detection candidates are not treated as labels."
              : "Upload a source diagram to create a dataset, or reopen a saved dataset below."}
          </p>
          {documentId && (
            <button type="button" className="process-button" onClick={createDataset} disabled={isBusy}>
              {isBusy ? "Preparing pages…" : "Create annotation dataset"}
            </button>
          )}
          {availableDatasets.length > 0 && (
            <label className="annotation-existing">
              Reopen dataset
              <select
                defaultValue=""
                onChange={(event) => event.target.value && loadDataset(event.target.value)}
                disabled={isBusy}
              >
                <option value="">Choose a saved dataset</option>
                {availableDatasets.map((item) => (
                  <option key={item.dataset_id} value={item.dataset_id}>
                    {item.source_filename} · {item.annotations.length} labels · {item.dataset_id.slice(0, 8)}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>
      ) : (
        <>
          <div className="annotation-toolbar">
            <label>
              Page
              <select
                value={pageNumber}
                onChange={(event) => {
                  setPageNumber(Number(event.target.value));
                  setSelectedId(null);
                }}
              >
                {dataset.pages.map((item) => (
                  <option key={item.page_number} value={item.page_number}>
                    {item.page_number} · {item.width} × {item.height} px
                  </option>
                ))}
              </select>
            </label>
            <label>
              Class for new box
              <select value={activeClass} onChange={(event) => setActiveClass(event.target.value)}>
                {classes.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
              </select>
            </label>
            <div className="annotation-counts" aria-live="polite">
              <strong>{dataset.annotations.length}</strong> manual labels
              <span>{reviewedCount} reviewed · {dataset.candidates.length} candidates</span>
            </div>
          </div>

          {page && (
            <div className="annotation-editor">
              <div className="annotation-canvas-wrap" style={{ aspectRatio: `${page.width} / ${page.height}` }}>
                <img
                  className="annotation-page-image"
                  src={`/api/datasets/${encodeURIComponent(dataset.dataset_id)}/pages/${pageNumber}/image`}
                  alt={`${dataset.source_filename}, page ${pageNumber}`}
                  draggable="false"
                />
                <svg
                  className="annotation-overlay"
                  viewBox={`0 0 ${page.width} ${page.height}`}
                  preserveAspectRatio="none"
                  onPointerDown={startDrawing}
                  onPointerMove={updateDrawing}
                  onPointerUp={finishDrawing}
                  onPointerCancel={() => {
                    drawStart.current = null;
                    setDrawing(null);
                  }}
                >
                  {pageAnnotations.map((annotation) => (
                    <g key={annotation.id} className={annotation.id === selectedId ? "annotation-box annotation-box--selected" : "annotation-box"}>
                      <rect
                        x={annotation.bbox.x}
                        y={annotation.bbox.y}
                        width={annotation.bbox.width}
                        height={annotation.bbox.height}
                      />
                      <text x={annotation.bbox.x + 3} y={Math.max(14, annotation.bbox.y - 3)}>
                        {classes.find(([value]) => value === annotation.class_name)?.[1]}
                      </text>
                    </g>
                  ))}
                  {drawing && <rect className="annotation-box annotation-box--draft" {...drawing} />}
                </svg>
              </div>

              <aside className="annotation-sidebar">
                <div className="annotation-list-heading">
                  <h3>Page labels</h3>
                  <span>{pageAnnotations.length}</span>
                </div>
                {pageAnnotations.length === 0 ? (
                  <p className="annotation-empty">No manual boxes on this page.</p>
                ) : (
                  <ul className="annotation-list">
                    {pageAnnotations.map((annotation) => (
                      <li key={annotation.id}>
                        <button
                          type="button"
                          className={annotation.id === selectedId ? "annotation-row annotation-row--selected" : "annotation-row"}
                          onClick={() => selectAnnotation(annotation)}
                        >
                          <span>{classes.find(([value]) => value === annotation.class_name)?.[1]}</span>
                          <small>{annotation.review_status === "reviewed" ? "Reviewed" : "Needs review"}</small>
                        </button>
                      </li>
                    ))}
                  </ul>
                )}

                {selectedAnnotation && (
                  <div className="annotation-correction">
                    <h3>Correct selected box</h3>
                    <label>
                      Class
                      <select value={editClass} onChange={(event) => setEditClass(event.target.value)}>
                        {classes.map(([value, label]) => <option key={value} value={value}>{label}</option>)}
                      </select>
                    </label>
                    <div className="annotation-coordinates">
                      {Object.entries(editBox).map(([key, value]) => (
                        <label key={key}>
                          {key}
                          <input
                            type="number"
                            min={key === "width" || key === "height" ? "0.01" : "0"}
                            step="1"
                            value={value}
                            onChange={(event) => setEditBox((current) => ({ ...current, [key]: event.target.value }))}
                          />
                        </label>
                      ))}
                    </div>
                    <label className="annotation-review-toggle">
                      <input type="checkbox" checked={markReviewed} onChange={(event) => setMarkReviewed(event.target.checked)} />
                      Mark as reviewed ground truth
                    </label>
                    <div className="annotation-actions">
                      <button type="button" onClick={saveCorrection}>Save correction</button>
                      <button type="button" className="annotation-delete" onClick={removeSelected}>Delete</button>
                    </div>
                  </div>
                )}
              </aside>
            </div>
          )}
          <p className="annotation-note">
            Drag on the source page to add a box. New boxes need review; only reviewed manual boxes are exported.
          </p>
          <button type="button" className="annotation-back" onClick={() => setDataset(null)}>
            Close dataset
          </button>
        </>
      )}

      {error && <p className="upload-message upload-message--error" role="alert">{error}</p>}
    </section>
  );
}