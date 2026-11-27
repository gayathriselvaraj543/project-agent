import asyncio
import io
import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf
import pytesseract
from starlette.datastructures import Headers, UploadFile

from app.services import document_storage
from app.services.document_processing.ocr_extraction import (
    TesseractUnavailableError,
    process_document_ocr,
)
from app.services.document_storage import store_document


class OCRExtractionTests(unittest.TestCase):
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

    @staticmethod
    def create_text_image() -> bytes:
        image = np.full((600, 1200), 255, dtype=np.uint8)
        for line_number, text in enumerate(
            ("DIAGRAM A1", "CONTROL PANEL", "POWER SUPPLY", "ENGINE SENSOR")
        ):
            cv2.putText(
                image,
                text,
                (30, 120 + line_number * 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                2.2,
                0,
                5,
                cv2.LINE_AA,
            )
        encoded, image_bytes = cv2.imencode(".png", image)
        if not encoded:
            raise RuntimeError("Could not encode the OCR test image.")
        return image_bytes.tobytes()

    def upload(
        self, filename: str, content_type: str, content: bytes
    ) -> dict[str, str]:
        upload = UploadFile(
            filename=filename,
            file=io.BytesIO(content),
            headers=Headers({"content-type": content_type}),
        )
        return asyncio.run(store_document(upload))

    def run_ocr_or_assert_missing_engine(
        self, document_id: str
    ) -> dict[str, Any] | None:
        if not shutil.which("tesseract") and not Path(
            pytesseract.pytesseract.tesseract_cmd
        ).is_file():
            with self.assertRaises(TesseractUnavailableError):
                process_document_ocr(document_id)
            return None

        result = process_document_ocr(document_id)
        text = " ".join(
            region["text"]
            for page in result.get("pages", [])
            for region in page["regions"]
        ) or " ".join(region["text"] for region in result.get("regions", []))
        self.assertIn("DIAGRAM", text.upper())
        return result

    def test_scanned_pdf_uses_ocr_without_affecting_page_numbering(self) -> None:
        image = cv2.imdecode(
            np.frombuffer(self.create_text_image(), dtype=np.uint8),
            cv2.IMREAD_GRAYSCALE,
        )
        self.assertIsNotNone(image)
        rotated_image = cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
        encoded, image_bytes = cv2.imencode(".png", rotated_image)
        self.assertTrue(encoded)
        pdf = pymupdf.open()
        page = pdf.new_page(
            width=float(rotated_image.shape[1]),
            height=float(rotated_image.shape[0]),
        )
        page.insert_image(page.rect, stream=image_bytes.tobytes())
        pdf_bytes = pdf.tobytes()
        pdf.close()
        uploaded = self.upload("scanned diagram.pdf", "application/pdf", pdf_bytes)

        result = self.run_ocr_or_assert_missing_engine(uploaded["document_id"])
        if result is not None:
            page_result = result["pages"][0]
            self.assertEqual(page_result["page_number"], 1)
            self.assertEqual(page_result["source"], "ocr")
            for region in page_result["regions"]:
                bbox = region["bbox"]
                self.assertGreater(region["confidence"], 0)
                self.assertGreaterEqual(bbox["x0"], 0)
                self.assertGreaterEqual(bbox["y0"], 0)
                self.assertLessEqual(bbox["x1"], rotated_image.shape[1])
                self.assertLessEqual(bbox["y1"], rotated_image.shape[0])

    def test_uploaded_image_uses_ocr(self) -> None:
        uploaded = self.upload("diagram.png", "image/png", self.create_text_image())

        result = self.run_ocr_or_assert_missing_engine(uploaded["document_id"])
        if result is not None:
            for region in result["regions"]:
                self.assertGreater(region["confidence"], 0)
                self.assertLessEqual(region["confidence"], 100)
                self.assertGreaterEqual(region["bbox"]["x0"], 0)
                self.assertGreaterEqual(region["bbox"]["y0"], 0)

    def test_blank_image_returns_no_regions(self) -> None:
        if not shutil.which("tesseract") and not Path(
            pytesseract.pytesseract.tesseract_cmd
        ).is_file():
            self.skipTest("Tesseract is required to exercise empty OCR output.")

        encoded, image = cv2.imencode(
            ".png", np.full((300, 500), 255, dtype=np.uint8)
        )
        self.assertTrue(encoded)
        uploaded = self.upload("blank.png", "image/png", image.tobytes())

        result = process_document_ocr(uploaded["document_id"])

        self.assertEqual(result["regions"], [])

    def test_pdf_with_embedded_text_skips_ocr(self) -> None:
        pdf = pymupdf.open()
        pdf.new_page().insert_text((72, 72), "SELECTABLE LABEL")
        pdf_bytes = pdf.tobytes()
        pdf.close()
        uploaded = self.upload("text diagram.pdf", "application/pdf", pdf_bytes)

        result = process_document_ocr(uploaded["document_id"])

        self.assertEqual(result["pages"][0]["source"], "embedded_text")
        self.assertTrue(result["pages"][0]["regions"])
        self.assertTrue(
            all(
                region["confidence"] is None
                for region in result["pages"][0]["regions"]
            )
        )


if __name__ == "__main__":
    unittest.main()
