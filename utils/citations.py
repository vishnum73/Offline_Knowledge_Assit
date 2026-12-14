"""Helpers for citation markers such as [1] and for building readable source labels."""
import re

_MARKER = re.compile(r"\[(\d+)\]")


def cited_indices(answer: str, total_passages: int) -> list[int]:
    """Return the passage numbers (1-based) cited in an answer, ignoring invalid numbers."""
    found = {int(number) for number in _MARKER.findall(answer)}
    return sorted(n for n in found if 1 <= n <= total_passages)


def citation_label(source: str, location: str) -> str:
    return f"{source}, {location}"


def make_snippet(text: str, limit: int = 320) -> str:
    collapsed = " ".join(text.split())
    if len(collapsed) <= limit:
        return collapsed
    return collapsed[: limit - 3].rstrip() + "..."
