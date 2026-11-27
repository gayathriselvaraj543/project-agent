from statistics import median
from typing import Any


def _center_y(region: dict[str, Any]) -> float:
    box = region["bbox"]
    return (float(box["y0"]) + float(box["y1"])) / 2


def _center_x(region: dict[str, Any]) -> float:
    box = region["bbox"]
    return (float(box["x0"]) + float(box["x1"])) / 2


def _height(region: dict[str, Any]) -> float:
    box = region["bbox"]
    return max(1.0, float(box["y1"]) - float(box["y0"]))


def _bounding_union(regions: list[dict[str, Any]]) -> dict[str, float]:
    return {
        "x0": round(min(float(region["bbox"]["x0"]) for region in regions), 2),
        "y0": round(min(float(region["bbox"]["y0"]) for region in regions), 2),
        "x1": round(max(float(region["bbox"]["x1"]) for region in regions), 2),
        "y1": round(max(float(region["bbox"]["y1"]) for region in regions), 2),
    }


def _line_orientation(regions: list[dict[str, Any]]) -> str:
    xs = [_center_x(region) for region in regions]
    ys = [_center_y(region) for region in regions]
    x_span = max(xs) - min(xs) if xs else 0
    y_span = max(ys) - min(ys) if ys else 0
    if x_span >= y_span * 1.5:
        return "horizontal"
    if y_span >= x_span * 1.5:
        return "vertical"
    return "mixed"


def reconstruct_text_lines(regions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    if not regions:
        return []

    heights = [_height(region) for region in regions]
    median_height = median(heights)
    y_tolerance = max(median_height * 0.55, 2.0)
    ordered = sorted(regions, key=lambda region: (_center_y(region), _center_x(region)))
    clusters: list[list[dict[str, Any]]] = []

    for region in ordered:
        placed = False
        for cluster in reversed(clusters):
            cluster_y = sum(_center_y(item) for item in cluster) / len(cluster)
            cluster_x = sum(_center_x(item) for item in cluster) / len(cluster)
            x_tolerance = max(median_height * 0.6, 4.0)
            y_span = (
                max(_center_y(item) for item in cluster)
                - min(_center_y(item) for item in cluster)
            )
            vertical_stack = (
                abs(_center_x(region) - cluster_x) <= x_tolerance
                and y_span <= median_height * 3
                and abs(_center_y(region) - cluster_y) <= median_height * 2
            )
            if (
                abs(_center_y(region) - cluster_y) <= y_tolerance
                or vertical_stack
            ):
                cluster.append(region)
                placed = True
                break
        if not placed:
            clusters.append([region])

    lines: list[dict[str, Any]] = []
    for cluster in clusters:
        cluster.sort(key=_center_x)
        confidences = [
            float(region["confidence"])
            for region in cluster
            if region.get("confidence") is not None
        ]
        text = " ".join(region["text"].strip() for region in cluster if region["text"].strip())
        lines.append({
            "text": text,
            "bbox": _bounding_union(cluster),
            "confidence": round(
                sum(confidences) / len(confidences),
                2,
            ) if confidences else None,
            "orientation": _line_orientation(cluster),
            "source_region_count": len(cluster),
        })

    lines.sort(key=lambda line: (
        line["bbox"]["y0"],
        line["bbox"]["x0"],
    ))
    return lines


def reconstruct_layout_blocks(
    lines: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if not lines:
        return []

    line_heights = [
        max(1.0, float(line["bbox"]["y1"]) - float(line["bbox"]["y0"]))
        for line in lines
    ]
    median_height = median(line_heights)
    gap_tolerance = max(median_height * 2.2, 8.0)
    ordered = sorted(lines, key=lambda line: (line["bbox"]["y0"], line["bbox"]["x0"]))
    blocks: list[list[dict[str, Any]]] = []

    for line in ordered:
        placed = False
        for block in reversed(blocks):
            block_bottom = max(float(item["bbox"]["y1"]) for item in block)
            vertical_gap = float(line["bbox"]["y0"]) - block_bottom
            block_width = max(float(item["bbox"]["x1"]) for item in block) - min(
                float(item["bbox"]["x0"]) for item in block
            )
            line_width = float(line["bbox"]["x1"]) - float(line["bbox"]["x0"])
            horizontal_overlap = (
                float(line["bbox"]["x0"]) < max(float(item["bbox"]["x1"]) for item in block)
                and float(line["bbox"]["x1"]) > min(float(item["bbox"]["x0"]) for item in block)
            )
            if vertical_gap <= gap_tolerance and (
                horizontal_overlap or line_width >= block_width * 0.75
            ):
                block.append(line)
                placed = True
                break
        if not placed:
            blocks.append([line])

    output = []
    for block in blocks:
        block.sort(key=lambda line: (line["bbox"]["y0"], line["bbox"]["x0"]))
        output.append({
            "text": " ".join(line["text"] for line in block if line["text"]),
            "bbox": _bounding_union(block),
            "line_count": len(block),
            "orientations": sorted(set(line["orientation"] for line in block)),
        })
    return output


def detect_table_candidates(
    lines: list[dict[str, Any]],
    regions: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    if len(lines) < 3:
        return []
    heights = [
        max(1.0, float(line["bbox"]["y1"]) - float(line["bbox"]["y0"]))
        for line in lines
    ]
    median_height = median(heights)

    row_centers = sorted(
        set(round(_center_y(line) / max(median_height, 1), 1) for line in lines),
    )
    if len(row_centers) < 3:
        return []

    x_centers = [_center_x(region) for region in regions]
    x_columns: list[float] = []
    column_tolerance = max(median_height * 2.2, 16)
    for x in sorted(x_centers):
        nearby = [column for column in x_columns if abs(x - column) <= column_tolerance]
        if not nearby:
            x_columns.append(x)

    if len(x_columns) < 2:
        return []

    rows = []
    for line in sorted(lines, key=lambda item: item["bbox"]["y0"]):
        column_values = []
        for column_x in x_columns:
            matching = [
                region
                for region in regions
                if abs(_center_x(region) - column_x) <= column_tolerance
                and float(line["bbox"]["y0"]) <= _center_y(region) <= float(line["bbox"]["y1"])
            ]
            if matching:
                column_values.append(" ".join(
                    region["text"]
                    for region in sorted(matching, key=_center_x)
                ))
        rows.append({
            "text": line["text"],
            "bbox": line["bbox"],
            "columns": column_values,
        })

    populated_rows = sum(bool(row["columns"]) for row in rows)
    if populated_rows < 3:
        return []

    return [{
        "kind": "table_candidate",
        "bbox": _bounding_union(lines),
        "column_count": len(x_columns),
        "row_count": len(rows),
        "rows": rows,
        "confidence": None,
    }]
