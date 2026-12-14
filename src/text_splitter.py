"""Split text into overlapping chunks while keeping exact character offsets.

Offsets let us work out the real line numbers for every chunk, so citations
point at the right place in the original file.
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    text: str
    start: int   # offset of the first character in the original text
    end: int     # offset just after the last character


def split_text(text: str, size: int = 800, overlap: int = 150) -> list[Span]:
    if size <= 0:
        raise ValueError("chunk size must be greater than zero")
    if overlap < 0 or overlap >= size:
        raise ValueError("overlap must be zero or more and smaller than the chunk size")

    spans: list[Span] = []
    length = len(text)
    start = 0
    while start < length:
        end = min(start + size, length)
        if end < length:
            # Prefer ending at a line break so code and sentences stay readable
            cut = text.rfind("\n", start + size // 2, end)
            if cut != -1:
                end = cut
        # Trim whitespace but keep the offsets accurate
        s, e = start, end
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append(Span(text[s:e], s, e))
        if end >= length:
            break
        start = max(end - overlap, start + 1)
    return spans


def line_number_at(text: str, offset: int) -> int:
    """Return the 1-based line number of a character offset."""
    return text.count("\n", 0, max(offset, 0)) + 1
