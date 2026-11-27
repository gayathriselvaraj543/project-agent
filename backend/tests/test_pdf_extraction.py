import asyncio
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pymupdf
from starlette.datastructures import Headers, UploadFile

from app.api.routes.documents import process_pdf_document
from app.services import document_storage
from app.services.document_storage import store_document
from app.services.document_processing.pdf_extraction import (
    DocumentNotFoundError,
    PDFProcessingError,
    UnsupportedDocumentError,
    process_uploaded_pdf,
)


class PDFExtractionTests(unittest.TestCase):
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

    def create_pdf(self, filename: str = "diagram.pdf") -> str:
        document_id = uuid4().hex
        pdf_path = self.storage_path / f"{document_id}.pdf"
        pdf_path.write_bytes(self.create_pdf_bytes())

        metadata_path = self.storage_path / f"{document_id}.json"
        metadata_path.write_text(
            json.dumps({"filename": filename, "file_type": "application/pdf"}),
            encoding="utf-8",
        )
        return document_id

    @staticmethod
    def create_pdf_bytes() -> bytes:
        document = pymupdf.open()
        document.new_page().insert_text((72, 72), "Main switch")
        document.new_page()
        content = document.tobytes()
        document.close()
        return content

    def test_extracts_text_for_each_page_and_keeps_empty_pages(self) -> None:
        document_id = self.create_pdf()

        result = process_uploaded_pdf(document_id)

        self.assertEqual(result["document_id"], document_id)
        self.assertEqual(result["filename"], "diagram.pdf")
        self.assertEqual(result["page_count"], 2)
        self.assertEqual(
            result["pages"],
            [
                {"page_number": 1, "text": "Main switch\n"},
                {"page_number": 2, "text": ""},
            ],
        )
        stored_result = self.storage_path.parent / "processed" / f"{document_id}.json"
        self.assertEqual(json.loads(stored_result.read_text(encoding="utf-8")), result)

    def test_processing_endpoint_returns_page_summary(self) -> None:
        document_id = self.create_pdf()

        result = process_pdf_document(document_id)

        self.assertEqual(result.page_count, 2)
        self.assertEqual(result.pages[0].page_number, 1)
        self.assertIn("Main switch", result.pages[0].text)
        self.assertEqual(result.pages[1].text, "")

    def test_uploaded_pdf_keeps_original_filename_for_processing(self) -> None:
        upload = UploadFile(
            filename="electrical plan.pdf",
            file=io.BytesIO(self.create_pdf_bytes()),
            headers=Headers({"content-type": "application/pdf"}),
        )

        uploaded = asyncio.run(store_document(upload))
        result = process_uploaded_pdf(uploaded["document_id"])

        self.assertEqual(result["filename"], "electrical plan.pdf")
        self.assertEqual(result["page_count"], 2)

    def test_rejects_uploaded_image(self) -> None:
        document_id = uuid4().hex
        (self.storage_path / f"{document_id}.png").write_bytes(
            b"\x89PNG\r\n\x1a\n"
        )

        with self.assertRaises(UnsupportedDocumentError):
            process_uploaded_pdf(document_id)

    def test_reports_corrupt_pdf(self) -> None:
        document_id = uuid4().hex
        (self.storage_path / f"{document_id}.pdf").write_bytes(
            b"%PDF-1.7\nnot a readable PDF"
        )
        (self.storage_path / f"{document_id}.json").write_text(
            json.dumps({"filename": "broken.pdf", "file_type": "application/pdf"}),
            encoding="utf-8",
        )

        with self.assertRaises(PDFProcessingError):
            process_uploaded_pdf(document_id)

    def test_unknown_document_is_not_found(self) -> None:
        with self.assertRaises(DocumentNotFoundError):
            process_uploaded_pdf("0" * 32)


if __name__ == "__main__":
    unittest.main()
