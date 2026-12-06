import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf

from app.services import document_storage
from app.services.page_analysis import (
    PageAnalysisProcessingError,
    analyze_document_pages,
    get_document_page_analysis,
    get_page_analysis_image,
)


class PageAnalysisTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.storage_path = Path(self.temporary_directory.name) / "storage" / "uploads"
        self.storage_path.mkdir(parents=True)
        self.storage_patch = patch.object(
            document_storage, "STORAGE_DIR", self.storage_path
        )
        self.storage_patch.start()

    def tearDown(self) -> None:
        self.storage_patch.stop()
        self.temporary_directory.cleanup()

    def write_metadata(self, document_id: str, filename: str, file_type: str) -> None:
        (self.storage_path / f"{document_id}.json").write_text(
            json.dumps({"filename": filename, "file_type": file_type}),
            encoding="utf-8",
        )

    def test_pdf_pages_include_native_words_render_and_empty_status(self) -> None:
        document_id = "c" * 32
        document = pymupdf.open()
        first_page = document.new_page(width=144, height=72)
        first_page.insert_text((20, 30), "MAIN RELAY")
        document.new_page(width=144, height=72)
        source_bytes = document.tobytes()
        document.close()
        source_path = self.storage_path / f"{document_id}.pdf"
        source_path.write_bytes(source_bytes)
        self.write_metadata(document_id, "two-page.pdf", "application/pdf")

        result = analyze_document_pages(document_id)

        self.assertEqual(source_path.read_bytes(), source_bytes)
        self.assertEqual(result["page_count"], 2)
        self.assertEqual(result["pages"][0]["content_type"], "native_text")
        self.assertEqual(result["pages"][0]["coordinate_units"], "pdf_points")
        self.assertEqual(
            " ".join(region["text"] for region in result["pages"][0]["native_text_regions"]),
            "MAIN RELAY",
        )
        self.assertEqual(result["pages"][1]["processing_status"], "empty")
        self.assertEqual(result["pages"][0]["page_image"]["dpi"], 300)
        self.assertTrue(
            get_page_analysis_image(document_id, 1).read_bytes().startswith(
                b"\x89PNG\r\n\x1a\n"
            )
        )
        self.assertEqual(
            get_document_page_analysis(document_id)["source_sha256"],
            result["source_sha256"],
        )

    def test_image_page_is_copied_unchanged_and_uses_pixel_coordinates(self) -> None:
        document_id = "d" * 32
        image = np.full((32, 48, 3), 255, dtype=np.uint8)
        encoded, output = cv2.imencode(".png", image)
        self.assertTrue(encoded)
        source_bytes = output.tobytes()
        source_path = self.storage_path / f"{document_id}.png"
        source_path.write_bytes(source_bytes)
        self.write_metadata(document_id, "source.png", "image/png")

        result = analyze_document_pages(document_id)

        self.assertEqual(source_path.read_bytes(), source_bytes)
        self.assertEqual(
            get_page_analysis_image(document_id, 1).read_bytes(), source_bytes
        )
        page = result["pages"][0]
        self.assertEqual(page["content_type"], "raster_image")
        self.assertEqual(page["coordinate_units"], "pixels")
        self.assertEqual(page["dimensions"]["width"], 48)
        self.assertEqual(page["dimensions"]["height"], 32)

    def test_pdf_classifies_full_page_raster_and_native_text_overlay(self) -> None:
        document_id = "f" * 32
        raster = np.full((80, 120, 3), 255, dtype=np.uint8)
        cv2.putText(raster, "SCAN", (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        encoded, raster_bytes = cv2.imencode(".png", raster)
        self.assertTrue(encoded)

        document = pymupdf.open()
        scanned_page = document.new_page(width=120, height=80)
        scanned_page.insert_image(scanned_page.rect, stream=raster_bytes.tobytes())
        mixed_page = document.new_page(width=120, height=80)
        mixed_page.insert_image(mixed_page.rect, stream=raster_bytes.tobytes())
        mixed_page.insert_text((12, 16), "NATIVE NOTE")
        source_bytes = document.tobytes()
        document.close()
        (self.storage_path / f"{document_id}.pdf").write_bytes(source_bytes)
        self.write_metadata(document_id, "scan-and-text.pdf", "application/pdf")

        result = analyze_document_pages(document_id)

        self.assertEqual(result["pages"][0]["content_type"], "scanned_content")
        self.assertGreaterEqual(result["pages"][0]["raster_image_coverage"], 0.99)
        self.assertEqual(result["pages"][1]["content_type"], "mixed")
        self.assertIn("native_text", result["pages"][1]["content_sources"])
        self.assertIn("scanned_content", result["pages"][1]["content_sources"])

    def test_pdf_page_records_rotation_matrix_for_render_alignment(self) -> None:
        document_id = "9" * 32
        document = pymupdf.open()
        page = document.new_page(width=120, height=80)
        page.insert_text((15, 25), "ROTATED TEXT")
        page.set_rotation(90)
        source_bytes = document.tobytes()
        document.close()
        (self.storage_path / f"{document_id}.pdf").write_bytes(source_bytes)
        self.write_metadata(document_id, "rotated.pdf", "application/pdf")

        result = analyze_document_pages(document_id)
        dimensions = result["pages"][0]["dimensions"]

        self.assertEqual(dimensions["rotation_degrees"], 90)
        self.assertEqual(dimensions["rotation_matrix"], [0, 1, -1, 0, 80, 0])

    def test_unreadable_uploaded_image_returns_a_clear_processing_error(self) -> None:
        document_id = "e" * 32
        (self.storage_path / f"{document_id}.png").write_bytes(
            b"\x89PNG\r\n\x1a\ninvalid image"
        )
        self.write_metadata(document_id, "broken.png", "image/png")

        with self.assertRaisesRegex(PageAnalysisProcessingError, "could not be decoded"):
            analyze_document_pages(document_id)


if __name__ == "__main__":
    unittest.main()