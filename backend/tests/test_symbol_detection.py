import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from app.services import document_storage
from app.services.symbol_detection import (
    OpenCVRegionProposalDetector,
    SymbolDetectionNotFoundError,
    detect_document_symbols,
    get_document_symbol_detections,
)


class SymbolDetectionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.storage_path = Path(self.temporary_directory.name) / "storage" / "uploads"
        self.storage_path.mkdir(parents=True)
        self.storage_patch = patch.object(
            document_storage, "STORAGE_DIR", self.storage_path
        )
        self.storage_patch.start()
        self.document_id = "a" * 32
        self.dataset_directory = (
            self.storage_path.parent / "page_analysis" / self.document_id
        )
        self.pages_directory = self.dataset_directory / "pages"
        self.pages_directory.mkdir(parents=True)

    def tearDown(self) -> None:
        self.storage_patch.stop()
        self.temporary_directory.cleanup()

    def write_page(
        self,
        page_number: int,
        image: np.ndarray | None,
        *,
        coordinate_units: str = "pixels",
        page_width: float | None = None,
        page_height: float | None = None,
        ocr_regions: list[dict] | None = None,
    ) -> dict:
        height, width = image.shape[:2] if image is not None else (80, 120)
        image_name = f"page_{page_number:04d}.png"
        if image is not None:
            encoded, output = cv2.imencode(".png", image)
            if not encoded:
                raise RuntimeError("Could not encode symbol detection test page.")
            (self.pages_directory / image_name).write_bytes(output.tobytes())
        else:
            (self.pages_directory / image_name).write_bytes(b"not an image")
        return {
            "page_number": page_number,
            "source_document_id": self.document_id,
            "coordinate_units": coordinate_units,
            "dimensions": {
                "width": page_width if page_width is not None else width,
                "height": page_height if page_height is not None else height,
                "rotation_matrix": [1, 0, 0, 1, 0, 0],
            },
            "page_image": {"file_name": f"pages/{image_name}", "dpi": 300},
            "native_text_regions": [],
            "ocr_text_regions": ocr_regions or [],
        }

    def write_analysis(self, pages: list[dict]) -> None:
        (self.dataset_directory / "analysis.json").write_text(
            json.dumps({
                "document_id": self.document_id,
                "filename": "unlabelled-test-input.png",
                "created_at": "2026-01-01T00:00:00+00:00",
                "pages": pages,
            }),
            encoding="utf-8",
        )

    @staticmethod
    def geometric_test_image() -> np.ndarray:
        image = np.full((400, 600, 3), 255, dtype=np.uint8)
        cv2.circle(image, (180, 180), 16, (0, 0, 0), 2)
        cv2.circle(image, (360, 180), 16, (0, 0, 0), 2)
        return image

    def test_multiple_pages_have_valid_ambiguous_regions_in_original_units(self) -> None:
        pdf_scale = 300 / 72
        image = self.geometric_test_image()
        page_one = self.write_page(
            1,
            image,
            coordinate_units="pdf_points",
            page_width=image.shape[1] / pdf_scale,
            page_height=image.shape[0] / pdf_scale,
            ocr_regions=[{
                "text": "nearby",
                "bbox": {"x0": 91.2, "y0": 42.0, "x1": 92.64, "y1": 44.0},
                "confidence": 80,
            }],
        )
        blank_page = self.write_page(
            2,
            np.full((80, 120, 3), 255, dtype=np.uint8),
        )
        unreadable_page = self.write_page(3, None)
        self.write_analysis([page_one, blank_page, unreadable_page])

        result = detect_document_symbols(self.document_id)

        self.assertEqual(result["page_count"], 3)
        first_page = result["pages"][0]
        self.assertGreater(first_page["candidate_count"], 0)
        self.assertEqual(result["pages"][1]["status"], "no_candidates")
        self.assertEqual(result["pages"][1]["detections"], [])
        self.assertEqual(result["pages"][2]["status"], "unreadable")
        self.assertEqual(result["pages"][2]["detections"][0]["status"], "UNREADABLE")
        self.assertEqual(
            result["pages"][2]["detections"][0]["bbox"],
            {"x0": 0.0, "y0": 0.0, "x1": 120.0, "y1": 80.0},
        )

        for detection in first_page["detections"]:
            self.assertEqual(detection["page_number"], 1)
            self.assertEqual(detection["source_document_id"], self.document_id)
            self.assertEqual(detection["coordinate_units"], "pdf_points")
            self.assertEqual(detection["status"], "AMBIGUOUS")
            self.assertEqual(detection["label"], "AMBIGUOUS")
            self.assertIsNone(detection["component_category"])
            self.assertGreaterEqual(detection["confidence_score"], 0)
            self.assertLessEqual(detection["confidence_score"], 1)
            bbox = detection["bbox"]
            self.assertGreaterEqual(bbox["x0"], 0)
            self.assertGreaterEqual(bbox["y0"], 0)
            self.assertGreater(bbox["x1"], bbox["x0"])
            self.assertGreater(bbox["y1"], bbox["y0"])
            self.assertLessEqual(bbox["x1"], page_one["dimensions"]["width"])
            self.assertLessEqual(bbox["y1"], page_one["dimensions"]["height"])
            self.assertEqual(
                detection["score_type"],
                "geometric_proposal_score_not_class_probability",
            )

        self.assertTrue(any(
            item["text"] == "nearby"
            for detection in first_page["detections"]
            for item in detection["associated_text"]
        ))
        self.assertEqual(get_document_symbol_detections(self.document_id), result)

    def test_local_detector_returns_no_regions_for_empty_image(self) -> None:
        detector = OpenCVRegionProposalDetector()
        proposals = detector.detect_regions(
            np.full((80, 120), 255, dtype=np.uint8),
            {"dimensions": {"width": 120, "height": 80}, "coordinate_units": "pixels"},
        )
        self.assertEqual(proposals, [])

    def test_requires_existing_page_analysis(self) -> None:
        with self.assertRaises(SymbolDetectionNotFoundError):
            detect_document_symbols("b" * 32)


if __name__ == "__main__":
    unittest.main()