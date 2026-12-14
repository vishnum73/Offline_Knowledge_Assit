import unittest

from src.text_splitter import line_number_at, split_text


class SplitTextTests(unittest.TestCase):
    def test_short_text_is_one_chunk_with_correct_offsets(self):
        text = "Hello world"
        spans = split_text(text, size=800, overlap=150)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].text, "Hello world")
        self.assertEqual(text[spans[0].start:spans[0].end], spans[0].text)

    def test_every_span_matches_its_offsets(self):
        text = "\n".join(f"line {i} with some words in it" for i in range(200))
        for span in split_text(text, size=120, overlap=20):
            self.assertEqual(text[span.start:span.end], span.text)

    def test_chunks_overlap_and_cover_the_whole_text(self):
        text = "abcdefghij" * 50
        spans = split_text(text, size=100, overlap=20)
        self.assertGreater(len(spans), 1)
        self.assertEqual(spans[0].start, 0)
        self.assertEqual(spans[-1].end, len(text))
        self.assertLess(spans[1].start, spans[0].end)  # overlap

    def test_blank_text_gives_no_chunks(self):
        self.assertEqual(split_text("   \n\n  "), [])

    def test_invalid_parameters_are_rejected(self):
        with self.assertRaises(ValueError):
            split_text("abc", size=0)
        with self.assertRaises(ValueError):
            split_text("abc", size=10, overlap=10)

    def test_line_numbers(self):
        text = "first\nsecond\nthird"
        self.assertEqual(line_number_at(text, 0), 1)
        self.assertEqual(line_number_at(text, text.index("second")), 2)
        self.assertEqual(line_number_at(text, text.index("third")), 3)


if __name__ == "__main__":
    unittest.main()
