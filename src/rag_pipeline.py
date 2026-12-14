"""Retrieval-augmented generation: find matching passages, then ask the local model.

Hallucination control works in three layers:
1. Weak matches are dropped before the model is called.
2. The model must cite passage numbers, and the app keeps only those citations.
3. An answer without a valid citation is replaced by the "not found" message.
"""
from dataclasses import dataclass, field

from config import MAX_DISTANCE, MAX_QUESTION_CHARS, NOT_FOUND_MESSAGE, TOP_K
from src.vector_store import Hit
from utils.citations import cited_indices
from utils.quiz_generator import QuizQuestion, QuizError, build_quiz_prompt, validate_quiz

ANSWER_PROMPT = """You are DocMind, an assistant that answers ONLY from the numbered excerpts below.
Rules:
- Use only facts that appear in the excerpts. Do not use outside knowledge.
- After each fact, cite the excerpt number in square brackets, for example [2].
- If the excerpts do not contain the answer, reply with exactly: {not_found}
- Keep the answer short and clear.

Excerpts:
{context}

Question: {question}
Answer:"""

COMPARE_PROMPT = """You compare two documents using ONLY the excerpts below.
Write three short sections: 1) Similarities, 2) Differences, 3) Points found in only one document.
Cite excerpts like [A1] or [B2]. Do not guess. If a topic is not covered in the excerpts, say so.

=== Document A: {doc_a} ===
{excerpts_a}

=== Document B: {doc_b} ===
{excerpts_b}

Comparison:"""


@dataclass
class Answer:
    text: str
    citations: list[Hit] = field(default_factory=list)
    found: bool = False


@dataclass
class Comparison:
    text: str
    hits_a: list[Hit]
    hits_b: list[Hit]


def _fill(template: str, **values: str) -> str:
    # str.replace is used instead of str.format so braces in documents are safe
    for key, value in values.items():
        template = template.replace("{" + key + "}", value)
    return template


def _context(hits: list[Hit], tag: str = "") -> str:
    return "\n\n".join(
        f"[{tag}{i}] ({hit.source}, {hit.location})\n{hit.text}" for i, hit in enumerate(hits, start=1)
    )


class RAGPipeline:
    def __init__(self, store, llm):
        self.store = store
        self.llm = llm

    @staticmethod
    def validate_question(question: str) -> str:
        cleaned = (question or "").strip()
        if len(cleaned) < 3:
            raise ValueError("Please type a question of at least 3 characters.")
        if len(cleaned) > MAX_QUESTION_CHARS:
            raise ValueError(f"Please keep questions under {MAX_QUESTION_CHARS} characters.")
        return cleaned

    def retrieve(self, question: str, source: str | None = None) -> list[Hit]:
        hits = self.store.search(question, k=TOP_K, source=source)
        return [hit for hit in hits if hit.distance <= MAX_DISTANCE]

    def answer(self, question: str, source: str | None = None) -> Answer:
        query = self.validate_question(question)
        hits = self.retrieve(query, source)
        if not hits:
            return Answer(NOT_FOUND_MESSAGE)

        prompt = _fill(
            ANSWER_PROMPT,
            not_found=NOT_FOUND_MESSAGE,
            context=_context(hits),
            question=query,
        )
        raw = self.llm.generate(prompt, temperature=0.1)

        if NOT_FOUND_MESSAGE.lower() in raw.lower():
            return Answer(NOT_FOUND_MESSAGE)

        indices = cited_indices(raw, len(hits))
        if not indices:
            # No valid citation means the answer cannot be verified, so it is not shown
            return Answer(NOT_FOUND_MESSAGE)

        return Answer(raw, [hits[i - 1] for i in indices], True)

    def compare(self, doc_a: str, doc_b: str, focus: str = "") -> Comparison:
        if doc_a == doc_b:
            raise ValueError("Choose two different documents to compare.")
        query = focus.strip()[:200] or "key facts, specifications, requirements, rules, dates and conclusions"

        hits_a = self.store.search(query, k=TOP_K, source=doc_a)
        hits_b = self.store.search(query, k=TOP_K, source=doc_b)
        if not hits_a or not hits_b:
            raise ValueError("One of the selected documents has no indexed text to compare.")

        prompt = _fill(
            COMPARE_PROMPT,
            doc_a=doc_a,
            doc_b=doc_b,
            excerpts_a=_context(hits_a, "A"),
            excerpts_b=_context(hits_b, "B"),
        )
        text = self.llm.generate(prompt, temperature=0.1)
        return Comparison(text, hits_a, hits_b)

    def generate_quiz(self, source: str, count: int = 5) -> list[QuizQuestion]:
        count = max(1, min(10, int(count)))
        hits = self.store.search("main concepts, definitions and important facts", k=TOP_K + 3, source=source)
        if not hits:
            raise ValueError("This document has no indexed text to build a quiz from.")

        context = _context(hits)
        last_error: QuizError | None = None
        for _ in range(2):  # one retry if the model returns invalid JSON
            raw = self.llm.generate(build_quiz_prompt(context, count), temperature=0.3)
            try:
                return validate_quiz(raw, count)
            except QuizError as exc:
                last_error = exc
        raise last_error
