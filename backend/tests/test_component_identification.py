import unittest

from app.services import document_storage
from app.services.document_processing.component_identification import (
    identify_from_ocr,
)


class ComponentIdentificationTests(unittest.TestCase):
    def test_component_and_connector_items_preserve_ocr_data(self) -> None:
        ocr_result = {
            "document_id": "abc8431b1c0a4cbda3b132eb7772d98f",
            "filename": "ecm (1).pdf",
            "coordinate_units": "pdf_points",
            "page_count": 1,
            "pages": [{
                "page_number": 1,
                "source": "ocr",
                "regions": [
                    {
                        "text": "Engine",
                        "bbox": {"x0": 100, "y0": 200, "x1": 140, "y1": 220},
                        "confidence": 92,
                    },
                    {
                        "text": "coolant",
                        "bbox": {"x0": 142, "y0": 200, "x1": 190, "y1": 220},
                        "confidence": 90,
                    },
                    {
                        "text": "sensor",
                        "bbox": {"x0": 192, "y0": 200, "x1": 240, "y1": 220},
                        "confidence": 94,
                    },
                    {
                        "text": "J101",
                        "bbox": {"x0": 300, "y0": 300, "x1": 340, "y1": 320},
                        "confidence": 88,
                    },
                    {
                        "text": "Connector",
                        "bbox": {"x0": 342, "y0": 300, "x1": 390, "y1": 320},
                        "confidence": 88,
                    },
                    {
                        "text": "C3",
                        "bbox": {"x0": 450, "y0": 500, "x1": 470, "y1": 520},
                        "confidence": 45,
                    },
                    {
                        "text": "Pin",
                        "bbox": {"x0": 400, "y0": 400, "x1": 420, "y1": 420},
                        "confidence": 86,
                    },
                    {
                        "text": "A1",
                        "bbox": {"x0": 422, "y0": 400, "x1": 440, "y1": 420},
                        "confidence": 84,
                    },
                    {
                        "text": "j",
                        "bbox": {"x0": 500, "y0": 500, "x1": 510, "y1": 520},
                        "confidence": 20,
                    },
                ],
            }],
        }

        result = identify_from_ocr(
            "abc8431b1c0a4cbda3b132eb7772d98f",
            ocr_result,
        )

        sensors = [
            item
            for item in result["items"]
            if item.get("component_type") == "sensor"
        ]
        connectors = [item for item in result["items"] if item["item_type"] == "connector"]
        pins = [item for item in result["items"] if item["item_type"] == "pin"]
        self.assertEqual(len(sensors), 1)
        self.assertEqual(sensors[0]["page_number"], 1)
        self.assertEqual(sensors[0]["source_text"], "sensor")
        self.assertEqual(connectors[0]["connector_id"], "J101")
        self.assertFalse(
            any(item.get("connector_id") == "C3" for item in result["items"])
        )
        self.assertTrue(
            any(region["text"] == "C3" for region in result["ocr_regions"])
        )
        self.assertEqual(pins[0]["pin_label"], "A1")
        self.assertEqual(result["coordinate_units"], "pdf_points")
        self.assertTrue(all("bbox" in item and "confidence" in item for item in result["items"]))
        self.assertIn("visible_region_count", result)
        self.assertIn("counts", result)
        self.assertIn("ocr_regions", result)
        self.assertIn("unclassified_regions", result)
        self.assertIn("visual_geometry", result)
        self.assertFalse(
            any(
                item["item_type"] in ("junction", "electrical_symbol")
                for item in result["items"]
            )
        )
        self.assertEqual(result["counts"]["junctions"], 0)
        self.assertEqual(result["counts"]["electrical_symbols"], 0)
        self.assertTrue(
            any(region["source_text"] == "j" for region in result["unclassified_regions"])
        )
        self.assertIn("evidence", result["items"][0])
        (
            document_storage.STORAGE_DIR.parent
            / "processed"
            / "abc8431b1c0a4cbda3b132eb7772d98f_identifications.json"
        ).unlink(missing_ok=True)

    def test_actual_uploaded_wiring_diagram_can_be_identified(self) -> None:
        from app.services.document_processing.ocr_extraction import process_document_ocr

        uploaded_pdfs = sorted(document_storage.STORAGE_DIR.glob("*.pdf"))
        if not uploaded_pdfs:
            self.skipTest("No uploaded wiring diagram is available.")

        document_path = uploaded_pdfs[-1]
        document_id = document_path.stem
        ocr_result = process_document_ocr(document_id)
        identified = identify_from_ocr(document_id, ocr_result)

        self.assertEqual(identified["document_id"], document_id)
        self.assertGreaterEqual(identified["item_count"], 1)
        self.assertTrue(
            all(
                item["page_number"] >= 1
                and item["source_text"]
                and item["status"] in (
                    "confirmed",
                    "uncertain",
                )
                for item in identified["items"]
            )
        )

    def test_multiple_actual_uploaded_formats_are_supported(self) -> None:
        from app.services.document_processing.ocr_extraction import process_document_ocr

        uploaded_documents = sorted(
            [
                path
                for path in document_storage.STORAGE_DIR.iterdir()
                if path.suffix.lower() in (".pdf", ".jpg", ".jpeg", ".png")
            ],
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        selected_documents = uploaded_documents[:3]
        if len(selected_documents) < 2:
            self.skipTest("At least two uploaded document formats are required.")

        for document_path in selected_documents:
            document_id = document_path.stem
            ocr_result = process_document_ocr(document_id)
            identified = identify_from_ocr(document_id, ocr_result)
            self.assertEqual(identified["document_id"], document_id)
            self.assertGreaterEqual(identified["counts"]["ocr_regions"], 0)
            self.assertGreaterEqual(identified["counts"]["unknown"], 0)
            self.assertIn("ocr_regions", identified)
            self.assertIn("unclassified_regions", identified)


if __name__ == "__main__":
    unittest.main()
