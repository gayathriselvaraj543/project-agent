import json
import tempfile
import unittest
import zipfile
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pymupdf

from app.services import document_storage
from app.services.annotation_dataset import (
    CLASS_NAMES,
    AnnotationValidationError,
    add_annotation,
    add_candidate,
    create_dataset,
    export_coco,
    export_coco_archive,
    get_dataset,
    update_annotation,
)


class AnnotationDatasetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.storage_path = Path(self.temporary_directory.name) / "storage" / "uploads"
        self.storage_path.mkdir(parents=True)
        self.storage_patch = patch.object(
            document_storage, "STORAGE_DIR", self.storage_path
        )
        self.storage_patch.start()
        self.document_id = "a" * 32
        self.source_bytes = self.create_source_image()
        (self.storage_path / f"{self.document_id}.png").write_bytes(self.source_bytes)
        (self.storage_path / f"{self.document_id}.json").write_text(
            json.dumps({"filename": "diagram.png", "file_type": "image/png"}),
            encoding="utf-8",
        )

    def tearDown(self) -> None:
        self.storage_patch.stop()
        self.temporary_directory.cleanup()

    @staticmethod
    def create_source_image() -> bytes:
        image = np.full((80, 120, 3), 255, dtype=np.uint8)
        encoded, output = cv2.imencode(".png", image)
        if not encoded:
            raise RuntimeError("Could not encode annotation test image.")
        return output.tobytes()

    def test_dataset_keeps_source_image_and_records_manual_review(self) -> None:
        original_path = self.storage_path / f"{self.document_id}.png"
        dataset = create_dataset(self.document_id)

        self.assertEqual(original_path.read_bytes(), self.source_bytes)
        page_image = (
            self.storage_path.parent
            / "datasets"
            / dataset["dataset_id"]
            / dataset["pages"][0]["file_name"]
        )
        self.assertEqual(page_image.read_bytes(), self.source_bytes)
        self.assertEqual(dataset["source_document_id"], self.document_id)
        self.assertEqual(
            tuple(category["name"] for category in dataset["categories"]),
            CLASS_NAMES,
        )
        self.assertEqual(dataset["annotations"], [])
        self.assertEqual(dataset["candidates"], [])

        candidate = add_candidate(
            dataset["dataset_id"],
            1,
            "connector",
            {"x": 9, "y": 11, "width": 31, "height": 21},
            0.82,
        )
        self.assertEqual(candidate["source"], "automatic")
        self.assertEqual(candidate["review_status"], "pending_review")

        annotation = add_annotation(
            dataset["dataset_id"],
            1,
            "connector",
            {"x": 10, "y": 12, "width": 30, "height": 20},
        )
        self.assertEqual(annotation["source"], "manual")
        self.assertEqual(annotation["review_status"], "needs_review")
        self.assertEqual(export_coco(dataset["dataset_id"])["annotations"], [])

        reviewed = update_annotation(
            dataset["dataset_id"],
            annotation["id"],
            1,
            "connector_pin_region",
            {"x": 11, "y": 12, "width": 28, "height": 19},
            True,
        )
        self.assertEqual(reviewed["review_status"], "reviewed")
        exported = export_coco(dataset["dataset_id"])
        self.assertEqual(len(exported["annotations"]), 1)
        self.assertEqual(exported["annotations"][0]["category_id"], 5)
        self.assertEqual(exported["annotations"][0]["bbox"], [11, 12, 28, 19])
        self.assertEqual(len(get_dataset(dataset["dataset_id"])["candidates"]), 1)
        self.assertEqual(exported["images"][0]["source_document_id"], self.document_id)
        self.assertEqual(len(get_dataset(dataset["dataset_id"])["annotations"]), 1)

        with zipfile.ZipFile(BytesIO(export_coco_archive(dataset["dataset_id"]))) as archive:
            self.assertIn("images/page_0001.png", archive.namelist())
            annotation_path = next(
                name for name in archive.namelist() if name.endswith(".json")
            )
            packaged_coco = json.loads(archive.read(annotation_path))
        self.assertEqual(len(packaged_coco["annotations"]), 1)

    def test_rejects_annotation_outside_page_bounds(self) -> None:
        dataset = create_dataset(self.document_id)

        with self.assertRaises(AnnotationValidationError):
            add_annotation(
                dataset["dataset_id"],
                1,
                "junction",
                {"x": 115, "y": 70, "width": 10, "height": 15},
            )

    def test_pdf_pages_keep_page_references_and_source_bytes(self) -> None:
        document = pymupdf.open()
        document.new_page(width=120, height=80)
        document.new_page(width=120, height=80)
        source_bytes = document.tobytes()
        document.close()

        document_id = "b" * 32
        source_path = self.storage_path / f"{document_id}.pdf"
        source_path.write_bytes(source_bytes)
        (self.storage_path / f"{document_id}.json").write_text(
            json.dumps({"filename": "two-page-diagram.pdf", "file_type": "application/pdf"}),
            encoding="utf-8",
        )

        dataset = create_dataset(document_id)

        self.assertEqual(source_path.read_bytes(), source_bytes)
        self.assertEqual([page["page_number"] for page in dataset["pages"]], [1, 2])
        self.assertTrue(all(page["source_document_id"] == document_id for page in dataset["pages"]))
        for page in dataset["pages"]:
            image_path = (
                self.storage_path.parent
                / "datasets"
                / dataset["dataset_id"]
                / page["file_name"]
            )
            self.assertTrue(image_path.read_bytes().startswith(b"\x89PNG\r\n\x1a\n"))


if __name__ == "__main__":
    unittest.main()