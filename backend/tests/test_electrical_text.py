import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.services import document_storage
from app.services.electrical_text import (
    ElectricalTextNotFoundError,
    classify_text_region,
    extract_electrical_text,
    get_electrical_text,
)


class ElectricalTextTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.storage_path = Path(self.temporary_directory.name) / "storage" / "uploads"
        self.storage_path.mkdir(parents=True)
        self.storage_patch = patch.object(
            document_storage, "STORAGE_DIR", self.storage_path
        )
        self.storage_patch.start()
        self.document_id = "f" * 32

    def tearDown(self) -> None:
        self.storage_patch.stop()
        self.temporary_directory.cleanup()

    def test_explicit_text_patterns_and_ambiguous_interpretations(self) -> None:
        rating = classify_text_region("12 V", 95)
        self.assertEqual(rating["category"], "electrical_rating")
        self.assertEqual(rating["normalized_value"], {"value": "12", "unit": "V"})

        compact_rating = classify_text_region("54F", 88)
        self.assertIsNone(compact_rating["category"])
        self.assertEqual(compact_rating["classification_status"], "AMBIGUOUS")
        self.assertIn("reference_identifier", compact_rating["candidate_categories"])
        self.assertIsNone(compact_rating["normalized_value"])

        gauge = classify_text_region("0.5 mm2", 92)
        self.assertEqual(gauge["category"], "wire_gauge")
        self.assertEqual(
            gauge["normalized_value"],
            {"system": "metric", "value": "0.5", "unit": "mm2"},
        )

        color = classify_text_region("red", 90, "wire colour")
        self.assertEqual(color["category"], "wire_colour")
        self.assertEqual(color["normalized_value"], "red")

        connector = classify_text_region("J101", 88, "connector J101")
        self.assertEqual(connector["category"], "connector_identifier")
        self.assertEqual(connector["normalized_value"], "J101")

        pin_number = classify_text_region("Pin 7", 90)
        self.assertEqual(pin_number["category"], "pin_number")
        self.assertEqual(pin_number["normalized_value"], "7")

        split_pin_number = classify_text_region("7", 88, "Pin")
        self.assertEqual(split_pin_number["category"], "pin_number")
        self.assertEqual(split_pin_number["normalized_value"], "7")

        pin_label = classify_text_region("A1", 84, "Pin A1")
        self.assertEqual(pin_label["category"], "pin_label")

        reference = classify_text_region("B17/8", 87)
        self.assertEqual(reference["category"], "reference_identifier")
        self.assertEqual(reference["normalized_value"], "B17/8")

        ambiguous_pin = classify_text_region("A1", 55)
        self.assertIsNone(ambiguous_pin["category"])
        self.assertIn("pin_label", ambiguous_pin["candidate_categories"])
        self.assertEqual(ambiguous_pin["classification_status"], "AMBIGUOUS")

        color_without_wire_context = classify_text_region("red", 90)
        self.assertIsNone(color_without_wire_context["category"])
        self.assertEqual(
            color_without_wire_context["classification_status"], "AMBIGUOUS"
        )

        phrase = classify_text_region("Engine oil temperature sensor", 85)
        self.assertIsNone(phrase["category"])
        self.assertEqual(phrase["candidate_categories"], ["component_label"])
        self.assertEqual(phrase["classification_status"], "AMBIGUOUS")

        phrase_word = classify_text_region("sensor", 85, "Engine oil temperature")
        self.assertIsNone(phrase_word["category"])
        self.assertEqual(phrase_word["candidate_categories"], ["component_label"])
        self.assertEqual(phrase_word["classification_status"], "AMBIGUOUS")

        unknown = classify_text_region("plainword", 90)
        self.assertEqual(unknown["category"], "unknown")
        self.assertEqual(unknown["classification_status"], "UNCLASSIFIED")

        unreadable = classify_text_region("???", 0)
        self.assertEqual(unreadable["classification_status"], "UNREADABLE")

    def test_multi_page_extraction_preserves_raw_text_coordinates_and_associations(self) -> None:
        analysis_directory = (
            self.storage_path.parent / "page_analysis" / self.document_id
        )
        analysis_directory.mkdir(parents=True)
        page_one = {
            "page_number": 1,
            "source_document_id": self.document_id,
            "coordinate_units": "pdf_points",
            "dimensions": {
                "width": 120,
                "height": 80,
                "rotation_matrix": [1, 0, 0, 1, 0, 0],
            },
            "native_text_regions": [{
                "text": "12 V",
                "bbox": {"x0": 2.25, "y0": 3.5, "x1": 12.75, "y1": 14.0},
                "confidence": None,
                "source": "native_pdf_text",
            }],
            "ocr_text_regions": [
                {
                    "text": "connector",
                    "bbox": {"x0": 10, "y0": 30, "x1": 40, "y1": 40},
                    "confidence": 91,
                },
                {
                    "text": "J101",
                    "bbox": {"x0": 45, "y0": 30, "x1": 65, "y1": 40},
                    "confidence": 88,
                },
                {
                    "text": "Pin",
                    "bbox": {"x0": 10, "y0": 50, "x1": 20, "y1": 60},
                    "confidence": 90,
                },
                {
                    "text": "A1",
                    "bbox": {"x0": 25, "y0": 50, "x1": 35, "y1": 60},
                    "confidence": 84,
                },
                {
                    "text": "B17/8",
                    "bbox": {"x0": 90, "y0": 5, "x1": 110, "y1": 15},
                    "confidence": 87,
                },
            ],
        }
        page_two = {
            "page_number": 2,
            "source_document_id": self.document_id,
            "coordinate_units": "pixels",
            "dimensions": {"width": 640, "height": 480},
            "native_text_regions": [],
            "ocr_text_regions": [{
                "text": "???",
                "bbox": {"x0": 1, "y0": 2, "x1": 8, "y1": 9},
                "confidence": 12,
            }],
        }
        analysis = {
            "document_id": self.document_id,
            "filename": "arbitrary.pdf",
            "created_at": "2026-12-06T00:00:00+00:00",
            "pages": [page_one, page_two],
        }
        analysis_path = analysis_directory / "analysis.json"
        analysis_path.write_text(json.dumps(analysis), encoding="utf-8")
        original_analysis = analysis_path.read_bytes()

        visual_directory = self.storage_path.parent / "symbol_detection" / self.document_id
        visual_directory.mkdir(parents=True)
        (visual_directory / "detections.json").write_text(
            json.dumps({"pages": [{
                "page_number": 1,
                "detections": [
                    {
                        "id": "near",
                        "status": "AMBIGUOUS",
                        "label": "AMBIGUOUS",
                        "bbox": {"x0": 63, "y0": 28, "x1": 75, "y1": 42},
                    },
                    {
                        "id": "far",
                        "status": "AMBIGUOUS",
                        "label": "AMBIGUOUS",
                        "bbox": {"x0": 0, "y0": 0, "x1": 4, "y1": 4},
                    },
                ],
            }]}),
            encoding="utf-8",
        )

        result = extract_electrical_text(self.document_id)

        self.assertEqual(result["page_count"], 2)
        self.assertEqual(result["source_region_count"], 7)
        self.assertEqual(analysis_path.read_bytes(), original_analysis)
        first_page = result["pages"][0]
        native_rating = first_page["results"][0]
        self.assertEqual(native_rating["raw_text"], "12 V")
        self.assertEqual(native_rating["bbox"], page_one["native_text_regions"][0]["bbox"])
        self.assertEqual(native_rating["source"], "native_pdf_text")
        self.assertEqual(native_rating["source_confidence"], None)
        self.assertEqual(native_rating["normalized_value"], {"value": "12", "unit": "V"})
        connector = next(item for item in first_page["results"] if item["raw_text"] == "J101")
        self.assertEqual(connector["category"], "connector_identifier")
        self.assertEqual(
            [item["detection_id"] for item in connector["visual_associations"]],
            ["near"],
        )
        self.assertEqual(
            connector["visual_associations"][0]["association_type"],
            "spatially_nearby_not_attributed",
        )
        second_page = result["pages"][1]["results"][0]
        self.assertEqual(second_page["classification_status"], "UNREADABLE")
        self.assertEqual(second_page["coordinate_units"], "pixels")
        self.assertEqual(get_electrical_text(self.document_id), result)

    def test_requires_existing_page_analysis(self) -> None:
        with self.assertRaises(ElectricalTextNotFoundError):
            extract_electrical_text("0" * 32)


if __name__ == "__main__":
    unittest.main()