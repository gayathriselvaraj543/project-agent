import unittest

from app.services.document_processing.ocr_extraction import process_document_ocr

from app.services.document_processing.layout_understanding import (
    detect_table_candidates,
    reconstruct_layout_blocks,
    reconstruct_text_lines,
)


class LayoutUnderstandingTests(unittest.TestCase):
    def test_real_pdf_and_jpeg_return_layout_payloads(self) -> None:
        pdf = process_document_ocr("abc8431b1c0a4cbda3b132eb7772d98f")
        jpeg = process_document_ocr("c5671246be134a89b9bbed1415650e4c")

        self.assertGreater(sum(len(page["text_lines"]) for page in pdf["pages"]), 0)
        self.assertGreater(sum(len(page["tables"]) for page in pdf["pages"]), 0)
        self.assertGreater(len(jpeg["text_lines"]), 0)
        self.assertIn("layout_blocks", jpeg)
        self.assertIn("tables", jpeg)

    def test_words_are_grouped_without_inventing_text(self) -> None:
        regions = [
            {
                "text": "Engine",
                "bbox": {"x0": 20, "y0": 10, "x1": 50, "y1": 25},
                "confidence": 90,
            },
            {
                "text": "coolant",
                "bbox": {"x0": 52, "y0": 11, "x1": 90, "y1": 25},
                "confidence": 88,
            },
            {
                "text": "sensor",
                "bbox": {"x0": 92, "y0": 10, "x1": 130, "y1": 25},
                "confidence": 92,
            },
        ]

        lines = reconstruct_text_lines(regions)
        blocks = reconstruct_layout_blocks(lines)

        self.assertEqual(lines[0]["text"], "Engine coolant sensor")
        self.assertEqual(lines[0]["orientation"], "horizontal")
        self.assertEqual(lines[0]["source_region_count"], 3)
        self.assertEqual(blocks[0]["text"], "Engine coolant sensor")

    def test_vertical_words_are_marked_vertical(self) -> None:
        regions = [
            {
                "text": "A",
                "bbox": {"x0": 10, "y0": 10, "x1": 20, "y1": 22},
                "confidence": 80,
            },
            {
                "text": "B",
                "bbox": {"x0": 10, "y0": 24, "x1": 20, "y1": 36},
                "confidence": 82,
            },
        ]

        lines = reconstruct_text_lines(regions)
        self.assertEqual(lines[0]["orientation"], "vertical")

    def test_table_candidate_preserves_rows_and_columns(self) -> None:
        regions = [
            {"text": "J101", "bbox": {"x0": 10, "y0": 10, "x1": 40, "y1": 24}, "confidence": 90},
            {"text": "A1", "bbox": {"x0": 100, "y0": 10, "x1": 120, "y1": 24}, "confidence": 88},
            {"text": "J102", "bbox": {"x0": 10, "y0": 30, "x1": 40, "y1": 44}, "confidence": 91},
            {"text": "B2", "bbox": {"x0": 100, "y0": 30, "x1": 120, "y1": 44}, "confidence": 87},
            {"text": "J103", "bbox": {"x0": 10, "y0": 50, "x1": 40, "y1": 64}, "confidence": 92},
            {"text": "C3", "bbox": {"x0": 100, "y0": 50, "x1": 120, "y1": 64}, "confidence": 86},
        ]
        lines = reconstruct_text_lines(regions)
        tables = detect_table_candidates(lines, regions)

        self.assertEqual(len(tables), 1)
        self.assertGreaterEqual(tables[0]["column_count"], 2)
        self.assertEqual(tables[0]["row_count"], 3)


if __name__ == "__main__":
    unittest.main()
