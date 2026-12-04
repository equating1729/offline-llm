"""Unit tests for text cleaning, chunking, and file extraction."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import rag_support  # noqa: F401  (sets up env before app imports)

from chunking import chunk_pages, split_text  # noqa: E402
from extraction import ExtractionError, clean_text, extract_pages  # noqa: E402
from rag_helpers import make_docx, make_pdf  # noqa: E402


class CleanTextTests(unittest.TestCase):
    def test_repairs_hyphenation_and_whitespace(self) -> None:
        raw = "A docu-\nment   with\x00 odd\u00a0spacing.\r\n\r\n\r\n\r\nNext."
        self.assertEqual(clean_text(raw), "A document with odd spacing.\n\nNext.")


class SplitTextTests(unittest.TestCase):
    def test_short_text_is_one_chunk(self) -> None:
        self.assertEqual(split_text("Short text.", size=100, overlap=10), ["Short text."])

    def test_empty_text_has_no_chunks(self) -> None:
        self.assertEqual(split_text("   \n ", size=100, overlap=10), [])

    def test_chunks_respect_size_and_overlap(self) -> None:
        text = " ".join(f"Sentence number {i} is here." for i in range(200))
        chunks = split_text(text, size=200, overlap=40)
        self.assertGreater(len(chunks), 5)
        self.assertTrue(all(len(c) <= 200 for c in chunks))
        # Overlap: the start of each chunk reappears at the end of the previous one.
        shared = sum(
            1 for a, b in zip(chunks, chunks[1:]) if b.split(". ")[0][:15] in a
        )
        self.assertGreater(shared, len(chunks) // 2)

    def test_text_without_separators_is_cut_by_characters(self) -> None:
        chunks = split_text("x" * 1000, size=300, overlap=30)
        self.assertTrue(all(len(c) <= 300 for c in chunks))
        self.assertEqual(sum(len(c) for c in chunks) >= 1000, True)

    def test_no_text_is_lost(self) -> None:
        words = [f"word{i}" for i in range(300)]
        chunks = split_text(" ".join(words), size=150, overlap=20)
        joined = " ".join(chunks)
        for word in words:
            self.assertIn(word, joined)

    def test_overlap_must_be_smaller_than_size(self) -> None:
        with self.assertRaises(ValueError):
            split_text("text", size=50, overlap=50)


class ChunkPagesTests(unittest.TestCase):
    def test_chunks_keep_page_numbers_and_global_index(self) -> None:
        pages = [(1, "First page text. " * 30), (2, "Second page text. " * 30)]
        chunks = chunk_pages(pages, size=200, overlap=20)
        self.assertEqual([c.index for c in chunks], list(range(len(chunks))))
        self.assertEqual(chunks[0].page, 1)
        self.assertEqual(chunks[-1].page, 2)
        self.assertTrue(all(c.page in {1, 2} for c in chunks))

    def test_tiny_fragments_are_dropped_unless_alone(self) -> None:
        chunks = chunk_pages([(None, "ok")], size=100, overlap=10)
        self.assertEqual([c.text for c in chunks], ["ok"])


class ExtractionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())

    def _write(self, name: str, data: bytes) -> Path:
        path = self.tmp / name
        path.write_bytes(data)
        return path

    def test_text_and_markdown(self) -> None:
        path = self._write("a.md", "# Title\n\nHello world.".encode())
        self.assertEqual(extract_pages(path, ".md"), [(None, "# Title\n\nHello world.")])

    def test_utf16_text(self) -> None:
        path = self._write("u.txt", "héllo wörld".encode("utf-16"))
        self.assertEqual(extract_pages(path, ".txt"), [(None, "héllo wörld")])

    def test_docx_paragraphs(self) -> None:
        path = self._write("a.docx", make_docx(["First paragraph.", "Second paragraph."]))
        pages = extract_pages(path, ".docx")
        self.assertEqual(pages, [(None, "First paragraph.\n\nSecond paragraph.")])

    def test_pdf_pages_are_numbered(self) -> None:
        path = self._write("a.pdf", make_pdf(["Alpha page one", "Beta page two"]))
        pages = extract_pages(path, ".pdf")
        self.assertEqual([n for n, _ in pages], [1, 2])
        self.assertIn("Alpha page one", pages[0][1])
        self.assertIn("Beta page two", pages[1][1])

    def test_empty_document_is_rejected(self) -> None:
        path = self._write("blank.txt", b"   \n\n  ")
        with self.assertRaises(ExtractionError):
            extract_pages(path, ".txt")

    def test_corrupt_pdf_is_rejected(self) -> None:
        path = self._write("bad.pdf", b"this is not a pdf")
        with self.assertRaises(ExtractionError):
            extract_pages(path, ".pdf")

    def test_corrupt_docx_is_rejected(self) -> None:
        path = self._write("bad.docx", b"this is not a docx")
        with self.assertRaises(ExtractionError):
            extract_pages(path, ".docx")


if __name__ == "__main__":
    unittest.main()
