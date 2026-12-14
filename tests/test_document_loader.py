import importlib.util
import tempfile
import unittest
from pathlib import Path

from src.document_loader import (
    DocumentError,
    build_chunks,
    check_upload,
    load_document_chunks,
    read_pages,
)

HAS_PYPDF = importlib.util.find_spec("pypdf") is not None
HAS_DOCX = importlib.util.find_spec("docx") is not None


class TextAndCodeTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write(self, name, data):
        path = self.dir / name
        path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))
        return path

    def test_python_file_chunks_report_line_numbers(self):
        code = "def load():\n    return 1\n\n\ndef save():\n    return 2\n"
        path = self.write("utils.py", code)
        chunks = load_document_chunks(path)
        self.assertEqual(chunks[0].source, "utils.py")
        self.assertEqual(chunks[0].location, "lines 1-6")
        self.assertEqual(chunks[0].start_line, 1)
        self.assertEqual(chunks[0].end_line, 6)

    def test_long_text_is_split_and_every_chunk_has_a_location(self):
        text = "\n".join(f"Sentence number {i} explains a detail." for i in range(300))
        path = self.write("notes.txt", text)
        chunks = load_document_chunks(path)
        self.assertGreater(len(chunks), 1)
        for chunk in chunks:
            self.assertTrue(chunk.location.startswith("line"))
            self.assertGreaterEqual(chunk.start_line, 1)

    def test_empty_file_is_rejected(self):
        path = self.write("empty.txt", "   \n  ")
        with self.assertRaises(DocumentError):
            load_document_chunks(path)

    def test_binary_file_is_rejected(self):
        path = self.write("image.txt", b"\x89PNG\r\n\x1a\n\x00\x00binary")
        with self.assertRaises(DocumentError):
            read_pages(path)

    def test_upload_checks(self):
        check_upload("guide.md", 100)
        with self.assertRaises(DocumentError):
            check_upload("photo.jpg", 100)
        with self.assertRaises(DocumentError):
            check_upload("empty.txt", 0)
        with self.assertRaises(DocumentError):
            check_upload("huge.pdf", 10**9)

    def test_build_chunks_uses_section_labels_for_word_style_pages(self):
        from src.document_loader import Page
        chunks = build_chunks([Page("docx", None, "alpha\n" * 5)], "report.docx")
        self.assertEqual(chunks[0].location, "section 1")


@unittest.skipUnless(HAS_PYPDF, "pypdf is not installed")
class PdfTests(unittest.TestCase):
    def test_blank_pdf_is_reported_as_scanned(self):
        from pypdf import PdfWriter
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "scan.pdf"
            writer = PdfWriter()
            writer.add_blank_page(width=200, height=200)
            with path.open("wb") as handle:
                writer.write(handle)
            with self.assertRaises(DocumentError) as ctx:
                read_pages(path)
            self.assertIn("OCR", str(ctx.exception))

    def test_corrupted_pdf_is_reported_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "broken.pdf"
            path.write_bytes(b"this is not a pdf")
            with self.assertRaises(DocumentError):
                read_pages(path)


@unittest.skipUnless(HAS_DOCX, "python-docx is not installed")
class DocxTests(unittest.TestCase):
    def test_paragraphs_and_tables_are_both_extracted(self):
        from docx import Document
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "spec.docx"
            doc = Document()
            doc.add_paragraph("Battery life is 24 hours.")
            table = doc.add_table(rows=2, cols=2)
            table.cell(0, 0).text = "Weight"
            table.cell(0, 1).text = "1.2 kg"
            table.cell(1, 0).text = "Processor"
            table.cell(1, 1).text = "Quantum Core i9"
            doc.save(str(path))

            text = read_pages(path)[0].text
            self.assertIn("Battery life is 24 hours.", text)
            self.assertIn("Weight | 1.2 kg", text)
            self.assertIn("Processor | Quantum Core i9", text)


if __name__ == "__main__":
    unittest.main()
