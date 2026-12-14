"""Build quiz prompts and validate the model's JSON so broken questions never reach the user."""
import json
import re
from dataclasses import dataclass

LETTERS = "ABCD"

QUIZ_PROMPT = """Create {count} multiple-choice questions from the study material below.
Rules:
- Every question must be answerable from the material. Do not use outside knowledge.
- Each question has exactly 4 options.
- Write the options without letters. The app adds A), B), C) and D) itself.
- "answer" must be exactly one letter: A, B, C or D.
- Return ONLY a JSON array, with no text before or after it. Use this format:
[{"question": "...", "options": ["...", "...", "...", "..."], "answer": "A"}]

Material:
{context}
"""


class QuizError(Exception):
    """The model did not return usable quiz questions."""


@dataclass(frozen=True)
class QuizQuestion:
    question: str
    options: list[str]   # always 4 items, each starting with "A) ", "B) ", "C) " or "D) "
    answer: str          # "A", "B", "C" or "D"


def build_quiz_prompt(context: str, count: int) -> str:
    return QUIZ_PROMPT.replace("{count}", str(count)).replace("{context}", context)


def extract_json_array(raw: str):
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None


def _clean_option(option: str) -> str:
    return re.sub(r"^\s*[A-Da-d][\).:]\s*", "", option).strip()


def validate_quiz(raw: str, count: int) -> list[QuizQuestion]:
    data = extract_json_array(raw)
    if not isinstance(data, list):
        raise QuizError("The model did not return a list of questions. Try generating again.")

    questions: list[QuizQuestion] = []
    seen_questions: set[str] = set()
    for item in data:
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        options = item.get("options")
        answer = str(item.get("answer", "")).strip().upper()[:1]

        if not question or question.lower() in seen_questions:
            continue
        if not isinstance(options, list) or len(options) != 4 or not all(isinstance(o, str) for o in options):
            continue
        cleaned = [_clean_option(o) for o in options]
        if any(not c for c in cleaned) or len({c.lower() for c in cleaned}) != 4:
            continue
        if answer not in LETTERS:
            continue

        seen_questions.add(question.lower())
        labelled = [f"{letter}) {text}" for letter, text in zip(LETTERS, cleaned)]
        questions.append(QuizQuestion(question, labelled, answer))
        if len(questions) == count:
            break

    if not questions:
        raise QuizError(
            "No valid questions could be made from this document. Try a longer document, or generate again."
        )
    return questions
