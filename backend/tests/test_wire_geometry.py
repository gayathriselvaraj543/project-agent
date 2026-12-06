import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from app.services import document_storage
from app.services.wire_geometry import (
    NOT_SPECIFIED,
    OpenCVWireSegmentDetector,
    _endpoint_nodes,
    _group_intersections,
    _dot_ink_score,
    _mask_text_regions,
    _nearby_electrical_text,
    _orientation,
    _specified_wire_value,
    classify_intersection,
    detect_document_wires,
    get_document_wire_geometry,
)


class WireGeometryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.storage_path = Path(self.temporary_directory.name) / "storage" / "uploads"
        self.storage_path.mkdir(parents=True)
        self.storage_patch = patch.object(
            document_storage, "STORAGE_DIR", self.storage_path
        )
        self.storage_patch.start()
        self.document_id = "9" * 32
        self.analysis_directory = (
            self.storage_path.parent / "page_analysis" / self.document_id
        )
        self.pages_directory = self.analysis_directory / "pages"
        self.pages_directory.mkdir(parents=True)

    def tearDown(self) -> None:
        self.storage_patch.stop()
        self.temporary_directory.cleanup()

    def write_page(self, page_number: int, image: np.ndarray, *, units: str = "pixels", page_size=None) -> dict:
        height, width = image.shape[:2]
        encoded, output = cv2.imencode(".png", image)
        if not encoded:
            raise RuntimeError("Could not encode wire geometry test page.")
        image_name = f"page_{page_number:04d}.png"
        (self.pages_directory / image_name).write_bytes(output.tobytes())
        page_width, page_height = page_size or (width, height)
        return {
            "page_number": page_number,
            "source_document_id": self.document_id,
            "coordinate_units": units,
            "dimensions": {
                "width": page_width,
                "height": page_height,
                "rotation_matrix": [1, 0, 0, 1, 0, 0],
            },
            "page_image": {
                "file_name": f"pages/{image_name}",
                "width": width,
                "height": height,
                "dpi": 300 if units == "pdf_points" else None,
            },
            "native_text_regions": [],
            "ocr_text_regions": [],
        }

    def write_analysis(self, pages: list[dict]) -> None:
        (self.analysis_directory / "analysis.json").write_text(
            json.dumps({
                "document_id": self.document_id,
                "filename": "unlabelled-wire-test.pdf",
                "created_at": "2026-12-06T00:00:00+00:00",
                "pages": pages,
            }),
            encoding="utf-8",
        )

    @staticmethod
    def page_record(width: int = 320, height: int = 240) -> dict:
        return {
            "coordinate_units": "pixels",
            "dimensions": {"width": width, "height": height},
            "native_text_regions": [],
            "ocr_text_regions": [],
        }

    def test_detects_horizontal_vertical_and_angled_line_candidates(self) -> None:
        image = np.full((240, 320), 255, dtype=np.uint8)
        cv2.line(image, (25, 30), (280, 30), 0, 2)
        cv2.line(image, (45, 70), (45, 210), 0, 2)
        cv2.line(image, (100, 210), (250, 100), 0, 2)

        segments = OpenCVWireSegmentDetector().detect_segments(
            image,
            self.page_record(),
        )

        orientations = {_orientation(segment) for segment in segments}
        self.assertIn("horizontal", orientations)
        self.assertIn("vertical", orientations)
        self.assertIn("angled", orientations)

    def test_endpoints_and_bends_are_geometric_candidates_only(self) -> None:
        image = np.full((100, 100), 255, dtype=np.uint8)
        segments = [
            {"start_px": (10.0, 50.0), "end_px": (50.0, 50.0)},
            {"start_px": (50.0, 50.0), "end_px": (50.0, 90.0)},
        ]

        nodes = _endpoint_nodes(segments, image, merge_tolerance=2)

        bend = next(node for node in nodes if len(node["segment_indices"]) == 2)
        self.assertEqual(bend["kind"], "bend_or_join_candidate")
        self.assertEqual(bend["status"], "UNCERTAIN_INTERSECTION")
        self.assertEqual(classify_intersection(1, 0, 0), ("uncertain_intersection", "UNCERTAIN_INTERSECTION"))

    def test_dot_crossing_and_ambiguous_intersection_statuses(self) -> None:
        cross = np.full((41, 41), 255, dtype=np.uint8)
        cv2.line(cross, (4, 20), (36, 20), 0, 1)
        cv2.line(cross, (20, 4), (20, 36), 0, 1)
        dot_cross = cross.copy()
        cv2.circle(dot_cross, (20, 20), 3, 0, thickness=-1)

        crossing_score = float(np.count_nonzero(cross[18:23, 18:23] < 128) / 25)
        dot_score = float(np.count_nonzero(dot_cross[18:23, 18:23] < 128) / 25)
        self.assertEqual(
            classify_intersection(2, 2, crossing_score),
            ("simple_line_crossing", "SIMPLE_CROSSING"),
        )
        self.assertEqual(
            classify_intersection(2, 2, dot_score),
            ("confirmed_visual_junction", "CONFIRMED_VISUAL_JUNCTION"),
        )
        self.assertEqual(
            classify_intersection(3, 1, 0.1),
            ("branch_candidate", "POSSIBLE_JUNCTION"),
        )
        self.assertEqual(
            classify_intersection(2, 0, 0.1),
            ("uncertain_intersection", "UNCERTAIN_INTERSECTION"),
        )

        detector = OpenCVWireSegmentDetector()
        detector_page = self.page_record(320, 320)
        plain_cross = np.full((320, 320), 255, dtype=np.uint8)
        cv2.line(plain_cross, (30, 160), (290, 160), 0, 1)
        cv2.line(plain_cross, (160, 30), (160, 290), 0, 1)
        plain_segments = detector.detect_segments(plain_cross, detector_page)
        plain_intersections = _group_intersections(plain_segments, plain_cross, 8)
        self.assertIn("SIMPLE_CROSSING", {item["status"] for item in plain_intersections})

        dotted_cross = plain_cross.copy()
        cv2.circle(dotted_cross, (160, 160), 4, 0, thickness=-1)
        dotted_segments = detector.detect_segments(dotted_cross, detector_page)
        dotted_intersections = _group_intersections(dotted_segments, dotted_cross, 8)
        self.assertEqual(
            sum(item["status"] == "CONFIRMED_VISUAL_JUNCTION" for item in dotted_intersections),
            1,
        )

        text_masked_page = {
            **detector_page,
            "ocr_text_regions": [{
                "text": "label",
                "bbox": {"x0": 155, "y0": 155, "x1": 165, "y1": 165},
            }],
        }
        masked_dot = _mask_text_regions(dotted_cross, text_masked_page)
        self.assertLess(_dot_ink_score(masked_dot, (160, 160)), 0.72)

    def test_multi_page_coordinates_defaults_and_json_persistence(self) -> None:
        rendered_width, rendered_height = 640, 480
        image = np.full((rendered_height, rendered_width), 255, dtype=np.uint8)
        cv2.line(image, (40, 100), (600, 100), 0, 2)
        cv2.line(image, (100, 50), (100, 420), 0, 2)
        cv2.line(image, (200, 400), (520, 160), 0, 2)
        pdf_scale = 300 / 72
        page_one = self.write_page(
            1,
            image,
            units="pdf_points",
            page_size=(rendered_width / pdf_scale, rendered_height / pdf_scale),
        )
        blank_page = self.write_page(
            2,
            np.full((120, 160), 255, dtype=np.uint8),
        )
        self.write_analysis([page_one, blank_page])

        result = detect_document_wires(self.document_id)

        self.assertEqual(result["page_count"], 2)
        first_page = result["pages"][0]
        self.assertGreater(first_page["segment_count"], 0)
        self.assertEqual(first_page["coordinate_units"], "pdf_points")
        self.assertTrue(
            {segment["orientation"] for segment in first_page["segments"]}
            >= {"horizontal", "vertical", "angled"}
        )
        self.assertTrue(all(segment["wire_colour"] == NOT_SPECIFIED for segment in first_page["segments"]))
        self.assertTrue(all(segment["wire_gauge"] == NOT_SPECIFIED for segment in first_page["segments"]))
        for segment in first_page["segments"]:
            self.assertEqual(segment["status"], "CANDIDATE")
            self.assertEqual(segment["electrical_connection"], "NOT_INFERRED")
            self.assertGreaterEqual(segment["start"]["x"], 0)
            self.assertGreaterEqual(segment["start"]["y"], 0)
            self.assertLessEqual(segment["end"]["x"], page_one["dimensions"]["width"])
            self.assertLessEqual(segment["end"]["y"], page_one["dimensions"]["height"])
        self.assertEqual(result["pages"][1]["status"], "no_segments")
        self.assertEqual(result["pages"][1]["segments"], [])
        self.assertEqual(get_document_wire_geometry(self.document_id), result)

    def test_wire_color_and_gauge_require_nearby_classified_text(self) -> None:
        page = self.page_record(320, 240)
        start = (20.0, 60.0)
        end = (220.0, 60.0)
        nearby_text = [{
            "id": "wire-color",
            "raw_text": "red",
            "category": "wire_colour",
            "classification_status": "CLASSIFIED",
            "normalized_value": "red",
            "bbox": {"x0": 110, "y0": 64, "x1": 125, "y1": 72},
            "source": "ocr",
        }]

        associations = _nearby_electrical_text(start, end, page, nearby_text)
        self.assertEqual(len(associations), 1)
        self.assertEqual(_specified_wire_value(associations, "wire_colour"), "red")
        self.assertEqual(_specified_wire_value([], "wire_gauge"), NOT_SPECIFIED)

        far_text = [{**nearby_text[0], "bbox": {"x0": 110, "y0": 180, "x1": 125, "y1": 188}}]
        self.assertEqual(_nearby_electrical_text(start, end, page, far_text), [])
        self.assertEqual(
            _specified_wire_value(nearby_text, "wire_colour"),
            "red",
        )


if __name__ == "__main__":
    unittest.main()