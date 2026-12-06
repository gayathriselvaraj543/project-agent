import { useState } from "react";

function nativeRotationMatrix(page) {
  const matrix = page.dimensions.rotation_matrix;
  if (matrix?.length === 6) return matrix;

  const { rotation_degrees: rotation, width, height } = page.dimensions;
  if (rotation === 90) return [0, 1, -1, 0, width, 0];
  if (rotation === 180) return [-1, 0, 0, -1, width, height];
  if (rotation === 270) return [0, -1, 1, 0, 0, height];
  return [1, 0, 0, 1, 0, 0];
}

function displayBox(region, source, page) {
  const { x0, y0, x1, y1 } = region.bbox;
  let box = { x0, y0, x1, y1 };

  if (source === "native" && page.coordinate_units === "pdf_points") {
    const [a, b, c, d, e, f] = nativeRotationMatrix(page);
    const points = [
      [x0, y0],
      [x1, y0],
      [x0, y1],
      [x1, y1],
    ].map(([x, y]) => [a * x + c * y + e, b * x + d * y + f]);
    box = {
      x0: Math.min(...points.map(([x]) => x)),
      y0: Math.min(...points.map(([, y]) => y)),
      x1: Math.max(...points.map(([x]) => x)),
      y1: Math.max(...points.map(([, y]) => y)),
    };
  }

  const scale = page.coordinate_units === "pdf_points"
    ? (page.page_image.dpi ?? 300) / 72
    : 1;
  return {
    x: box.x0 * scale,
    y: box.y0 * scale,
    width: (box.x1 - box.x0) * scale,
    height: (box.y1 - box.y0) * scale,
  };
}

function displayDetectionBox(detection, page) {
  const { x0, y0, x1, y1 } = detection.bbox;
  const scaleX = detection.coordinate_units === "pdf_points"
    ? page.page_image.width / page.dimensions.width
    : 1;
  const scaleY = detection.coordinate_units === "pdf_points"
    ? page.page_image.height / page.dimensions.height
    : 1;
  return {
    x: x0 * scaleX,
    y: y0 * scaleY,
    width: (x1 - x0) * scaleX,
    height: (y1 - y0) * scaleY,
  };
}

function displayWirePoint(point, coordinateUnits, page) {
  const scaleX = coordinateUnits === "pdf_points"
    ? page.page_image.width / page.dimensions.width
    : 1;
  const scaleY = coordinateUnits === "pdf_points"
    ? page.page_image.height / page.dimensions.height
    : 1;
  return { x: point.x * scaleX, y: point.y * scaleY };
}

function RegionList({ page, source, regions, selectedRegion, onSelect }) {
  if (regions.length === 0) return null;
  const isNative = source === "native";
  const sourceLabel = isNative ? "Native PDF text" : "OCR";

  return (
    <details>
      <summary>{sourceLabel} regions and coordinates ({regions.length})</summary>
      <ul>
        {regions.map((region, index) => {
          const selected = selectedRegion?.pageNumber === page.page_number
            && selectedRegion.source === source
            && selectedRegion.index === index;
          return (
            <li key={`${source}-${region.text}-${region.bbox.x0}-${region.bbox.y0}-${index}`}>
              <button
                type="button"
                className={selected ? "analysis-region-row analysis-region-row--selected" : "analysis-region-row"}
                onClick={() => onSelect({ pageNumber: page.page_number, source, index, region })}
              >
                <strong>{region.text || "Unreadable region"}</strong>
                <span>{region.bbox.x0}, {region.bbox.y0}, {region.bbox.x1}, {region.bbox.y1}</span>
              </button>
            </li>
          );
        })}
      </ul>
    </details>
  );
}

function ElectricalTextList({ page, results, onSelect }) {
  if (results.length === 0) return null;

  return (
    <details>
      <summary>Structured electrical text ({results.length})</summary>
      <ul className="electrical-text-list">
        {results.map((item) => {
          const overlaySource = item.source === "native_pdf_text" ? "native" : "ocr";
          const sourceRegions = overlaySource === "native"
            ? page.native_text_regions
            : page.ocr_text_regions;
          const sourceRegion = sourceRegions[item.source_region_index];
          const interpretation = item.category
            ?? item.candidate_categories.join(" / ")
            ?? "unknown";
          return (
            <li key={item.id}>
              <button
                type="button"
                className="electrical-text-row"
                disabled={!sourceRegion}
                onClick={() => sourceRegion && onSelect({
                  pageNumber: page.page_number,
                  source: overlaySource,
                  index: item.source_region_index,
                  region: sourceRegion,
                })}
              >
                <span className="electrical-text-row-heading">
                  <strong>{item.raw_text || "Unreadable region"}</strong>
                  <span className={`electrical-text-status electrical-text-status--${item.classification_status.toLowerCase()}`}>
                    {item.classification_status}
                  </span>
                </span>
                <span>Interpretation: {interpretation}</span>
                <span>
                  Normalized: {item.normalized_value == null
                    ? "Not assigned"
                    : JSON.stringify(item.normalized_value)}
                </span>
                <span>
                  {item.source} · rule score {item.confidence} · OCR confidence {item.source_confidence == null ? "not measured" : `${item.source_confidence}%`}
                </span>
                <span>
                  {item.bbox.x0}, {item.bbox.y0}, {item.bbox.x1}, {item.bbox.y1} {item.coordinate_units}
                </span>
                {item.visual_associations.length > 0 && (
                  <span className="electrical-text-association">
                    {item.visual_associations.length} nearby visual proposal(s); not attributed
                  </span>
                )}
              </button>
            </li>
          );
        })}
      </ul>
    </details>
  );
}

function WireGeometryList({ page, segments, nodes, intersections }) {
  return (
    <details>
      <summary>
        Wire geometry: {segments.length} segments · {intersections.length} intersections · {nodes.length} endpoint/node candidates
      </summary>
      {segments.length === 0 && intersections.length === 0 ? (
        <p className="wire-geometry-note">No wire geometry candidates on this page.</p>
      ) : (
        <ul className="wire-geometry-list">
          {segments.map((segment) => (
            <li key={segment.id}>
              <strong>{segment.orientation} segment · {segment.status}</strong>
              <span>
                ({segment.start.x}, {segment.start.y}) → ({segment.end.x}, {segment.end.y}) {segment.coordinate_units}
              </span>
              <span>Colour: {typeof segment.wire_colour === "string" ? segment.wire_colour : JSON.stringify(segment.wire_colour)} · gauge: {typeof segment.wire_gauge === "string" ? segment.wire_gauge : JSON.stringify(segment.wire_gauge)}</span>
            </li>
          ))}
          {intersections.map((intersection) => (
            <li key={intersection.id}>
              <strong>{intersection.status.replaceAll("_", " ")}</strong>
              <span>{intersection.kind.replaceAll("_", " ")} · ({intersection.point.x}, {intersection.point.y}) {intersection.coordinate_units}</span>
              <span>Electrical connection: not inferred</span>
            </li>
          ))}
          {nodes.map((node) => (
            <li key={node.id}>
              <strong>{node.kind.replaceAll("_", " ")} · {node.status.replaceAll("_", " ")}</strong>
              <span>({node.point.x}, {node.point.y}) {node.coordinate_units} · electrical connection not inferred</span>
            </li>
          ))}
        </ul>
      )}
    </details>
  );
}

export default function PageAnalysisResults({ analysis, symbolDetectionResult, electricalTextResult, wireGeometryResult }) {
  const [selectedRegion, setSelectedRegion] = useState(null);
  const [selectedDetection, setSelectedDetection] = useState(null);

  return (
    <section className="processing-result page-analysis-results" aria-live="polite">
      <div className="page-analysis-heading">
        <div>
          <span className="section-label">Document analysis</span>
          <p className="upload-hint">
            {analysis.page_count} pages · {analysis.status} · source {analysis.source_sha256.slice(0, 12)}…
          </p>
        </div>
        <a href={`/api/documents/${encodeURIComponent(analysis.document_id)}/analysis`} target="_blank" rel="noreferrer">
          View analysis JSON
        </a>
      </div>
      <div className="analysis-region-legend" aria-label="Region overlay legend">
        <span><i className="analysis-region-swatch analysis-region-swatch--ocr" />OCR regions</span>
        <span><i className="analysis-region-swatch analysis-region-swatch--native" />Native PDF text</span>
        <span><i className="analysis-region-swatch analysis-region-swatch--symbol" />Visual proposals</span>
        <span><i className="analysis-region-swatch analysis-region-swatch--wire" />Wire candidates</span>
        <span><i className="analysis-region-swatch analysis-region-swatch--junction" />Junction candidates</span>
        <span><i className="analysis-region-swatch analysis-region-swatch--selected" />Selected region</span>
      </div>
      {analysis.pages.map((page) => {
        const pageSelectedRegion = selectedRegion?.pageNumber === page.page_number
          ? selectedRegion
          : null;
        const coordinateUnits = page.coordinate_units;
        const allRegions = [
          ...page.native_text_regions.map((region, index) => ({ region, source: "native", index })),
          ...page.ocr_text_regions.map((region, index) => ({ region, source: "ocr", index })),
        ];
        const detectionPage = symbolDetectionResult?.pages.find(
          (item) => item.page_number === page.page_number,
        );
        const detections = detectionPage?.detections ?? [];
        const electricalTextPage = electricalTextResult?.pages.find(
          (item) => item.page_number === page.page_number,
        );
        const wirePage = wireGeometryResult?.pages.find(
          (item) => item.page_number === page.page_number,
        );
        const wireSegments = wirePage?.segments ?? [];
        const wireNodes = wirePage?.nodes ?? [];
        const wireIntersections = wirePage?.intersections ?? [];
        const pageSelectedDetection = selectedDetection?.page_number === page.page_number
          ? selectedDetection
          : null;
        const imageWidth = page.page_image?.width ?? page.dimensions.width;
        const imageHeight = page.page_image?.height ?? page.dimensions.height;

        return (
          <article className="analysis-page" key={page.page_number}>
            <div className="analysis-page-copy">
              <h2>Page {page.page_number}</h2>
              <p>
                {page.content_type.replaceAll("_", " ")} · {page.processing_status} · {page.dimensions.width} × {page.dimensions.height} {coordinateUnits}
              </p>
              <p>
                {page.native_text_regions.length} native text regions · {page.ocr_text_regions.length} OCR regions
                {page.errors.length > 0 && ` · ${page.errors.join("; ")}`}
              </p>
              <RegionList
                page={page}
                source="native"
                regions={page.native_text_regions}
                selectedRegion={pageSelectedRegion}
                onSelect={(region) => {
                  setSelectedRegion(region);
                  setSelectedDetection(null);
                }}
              />
              <RegionList
                page={page}
                source="ocr"
                regions={page.ocr_text_regions}
                selectedRegion={pageSelectedRegion}
                onSelect={(region) => {
                  setSelectedRegion(region);
                  setSelectedDetection(null);
                }}
              />
              {detections.length > 0 && (
                <details>
                  <summary>Ambiguous visual proposals ({detectionPage.candidate_count})</summary>
                  <ul>
                    {detections.map((detection) => (
                      <li key={detection.id}>
                        <button
                          type="button"
                          className={pageSelectedDetection?.id === detection.id ? "analysis-region-row analysis-region-row--selected" : "analysis-region-row"}
                          onClick={() => {
                            setSelectedRegion(null);
                            setSelectedDetection(detection);
                          }}
                        >
                          <strong>{detection.label}</strong>
                          <span>{detection.status} · score {detection.confidence_score}</span>
                        </button>
                      </li>
                    ))}
                  </ul>
                </details>
              )}
              {electricalTextPage && (
                <ElectricalTextList
                  page={page}
                  results={electricalTextPage.results}
                  onSelect={(region) => {
                    setSelectedDetection(null);
                    setSelectedRegion(region);
                  }}
                />
              )}
              {wirePage && (
                <WireGeometryList
                  page={page}
                  segments={wireSegments}
                  nodes={wireNodes}
                  intersections={wireIntersections}
                />
              )}
              {pageSelectedRegion && (
                <section className="selected-text-region" aria-live="polite">
                  <h3>Selected {pageSelectedRegion.source === "native" ? "native PDF text" : "OCR"} region</h3>
                  <p className="selected-region-text">
                    {pageSelectedRegion.region.text || "Unreadable region"}
                  </p>
                  <dl>
                    <dt>Confidence</dt>
                    <dd>
                      {pageSelectedRegion.region.confidence == null
                        ? "Not measured (native PDF text)"
                        : `${pageSelectedRegion.region.confidence}%`}
                    </dd>
                    <dt>Source</dt>
                    <dd>{pageSelectedRegion.source === "native" ? "Native PDF text" : "OCR"}</dd>
                    <dt>Page</dt>
                    <dd>{page.page_number}</dd>
                    <dt>Coordinates ({coordinateUnits})</dt>
                    <dd>{pageSelectedRegion.region.bbox.x0}, {pageSelectedRegion.region.bbox.y0}, {pageSelectedRegion.region.bbox.x1}, {pageSelectedRegion.region.bbox.y1}</dd>
                  </dl>
                </section>
              )}
              {pageSelectedDetection && (
                <section className="selected-symbol-region" aria-live="polite">
                  <h3>Selected visual proposal · {pageSelectedDetection.status}</h3>
                  <p className="selected-region-text">{pageSelectedDetection.label}</p>
                  <dl>
                    <dt>Component category</dt>
                    <dd>{pageSelectedDetection.component_category ?? "Not assigned"}</dd>
                    <dt>Proposal score</dt>
                    <dd>{pageSelectedDetection.confidence_score} · geometry only, not class probability</dd>
                    <dt>Page</dt>
                    <dd>{page.page_number}</dd>
                    <dt>Coordinates ({pageSelectedDetection.coordinate_units})</dt>
                    <dd>{pageSelectedDetection.bbox.x0}, {pageSelectedDetection.bbox.y0}, {pageSelectedDetection.bbox.x1}, {pageSelectedDetection.bbox.y1}</dd>
                    <dt>Associated text</dt>
                    <dd>{pageSelectedDetection.associated_text.map((item) => item.text).join(" · ") || "None within spatial threshold"}</dd>
                  </dl>
                </section>
              )}
            </div>
            {page.page_image && (
              <div
                className="analysis-page-canvas"
                style={{ aspectRatio: `${imageWidth} / ${imageHeight}` }}
              >
                <img
                  className="analysis-page-image"
                  src={page.page_image.url}
                  alt={`${analysis.filename}, page ${page.page_number}`}
                  loading="lazy"
                />
                <svg
                  className="analysis-region-overlay"
                  viewBox={`0 0 ${imageWidth} ${imageHeight}`}
                  preserveAspectRatio="none"
                  role="group"
                  aria-label={`Text region boxes for page ${page.page_number}`}
                >
                  {allRegions.map(({ region, source, index }) => {
                    const box = displayBox(region, source, page);
                    const selected = pageSelectedRegion?.source === source
                      && pageSelectedRegion.index === index;
                    return (
                      <g
                        key={`${source}-${region.text}-${region.bbox.x0}-${region.bbox.y0}-${index}`}
                        className={`analysis-region-box analysis-region-box--${source}${selected ? " analysis-region-box--selected" : ""}`}
                        role="button"
                        tabIndex={0}
                        aria-label={`Select ${source === "native" ? "native PDF text" : "OCR"} region: ${region.text || "Unreadable region"}`}
                        onClick={() => {
                          setSelectedDetection(null);
                          setSelectedRegion({ pageNumber: page.page_number, source, index, region });
                        }}
                        onKeyDown={(event) => {
                          if (event.key === "Enter" || event.key === " ") {
                            event.preventDefault();
                            setSelectedDetection(null);
                            setSelectedRegion({ pageNumber: page.page_number, source, index, region });
                          }
                        }}
                      >
                        <rect x={box.x} y={box.y} width={box.width} height={box.height} />
                        <title>{region.text || "Unreadable region"}</title>
                      </g>
                    );
                  })}
                  {detections.map((detection) => {
                    const box = displayDetectionBox(detection, page);
                    const selected = pageSelectedDetection?.id === detection.id;
                    return (
                      <g
                        key={`symbol-${detection.id}`}
                        className={`symbol-proposal-box${selected ? " symbol-proposal-box--selected" : ""}`}
                        role="button"
                        tabIndex={0}
                        aria-label={`Select ${detection.status} visual proposal on page ${page.page_number}`}
                        onClick={() => {
                          setSelectedRegion(null);
                          setSelectedDetection(detection);
                        }}
                        onKeyDown={(event) => {
                          if (event.key === "Enter" || event.key === " ") {
                            event.preventDefault();
                            setSelectedRegion(null);
                            setSelectedDetection(detection);
                          }
                        }}
                      >
                        <rect x={box.x} y={box.y} width={box.width} height={box.height} />
                        <title>{detection.label} · {detection.status}</title>
                      </g>
                    );
                  })}
                </svg>
                {wirePage && (
                  <svg
                    className="wire-geometry-overlay"
                    viewBox={`0 0 ${imageWidth} ${imageHeight}`}
                    preserveAspectRatio="none"
                    aria-label={`Wire geometry candidates for page ${page.page_number}`}
                  >
                    {wireSegments.map((segment) => {
                      const start = displayWirePoint(segment.start, segment.coordinate_units, page);
                      const end = displayWirePoint(segment.end, segment.coordinate_units, page);
                      return (
                        <line
                          key={`wire-${segment.id}`}
                          className="wire-segment-overlay"
                          x1={start.x}
                          y1={start.y}
                          x2={end.x}
                          y2={end.y}
                        >
                          <title>{`${segment.orientation} wire segment candidate; electrical connectivity not inferred`}</title>
                        </line>
                      );
                    })}
                    {wireIntersections.map((intersection) => {
                      const point = displayWirePoint(intersection.point, intersection.coordinate_units, page);
                      return (
                        <circle
                          key={`wire-intersection-${intersection.id}`}
                          className={`wire-intersection-overlay wire-intersection-overlay--${intersection.status.toLowerCase()}`}
                          cx={point.x}
                          cy={point.y}
                          r={intersection.status === "CONFIRMED_VISUAL_JUNCTION" ? 5 : 4}
                        >
                          <title>{`${intersection.status.replaceAll("_", " ")}; electrical connectivity not inferred`}</title>
                        </circle>
                      );
                    })}
                    {wireNodes.map((node) => {
                      const point = displayWirePoint(node.point, node.coordinate_units, page);
                      return (
                        <circle
                          key={`wire-node-${node.id}`}
                          className={`wire-node-overlay wire-node-overlay--${node.status.toLowerCase()}`}
                          cx={point.x}
                          cy={point.y}
                          r={node.kind === "wire_endpoint" ? 2 : 3.5}
                        >
                          <title>{`${node.kind.replaceAll("_", " ")} · ${node.status.replaceAll("_", " ")}`}</title>
                        </circle>
                      );
                    })}
                  </svg>
                )}
              </div>
            )}
          </article>
        );
      })}
    </section>
  );
}