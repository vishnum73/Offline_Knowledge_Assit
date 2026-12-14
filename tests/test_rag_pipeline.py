import json
import unittest

from config import NOT_FOUND_MESSAGE
from src.rag_pipeline import RAGPipeline
from src.vector_store import Hit


class FakeStore:
    """Stands in for VectorStore so the RAG logic can be tested without ChromaDB."""

    def __init__(self, hits_by_source):
        self.hits_by_source = hits_by_source

    def search(self, query, k, source=None):
        if source is None:
            return [h for hits in self.hits_by_source.values() for h in hits][:k]
        return self.hits_by_source.get(source, [])[:k]


class FakeLLM:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.prompts = []

    def generate(self, prompt, temperature=0.1):
        self.prompts.append(prompt)
        return self.responses.pop(0)


def hit(text, distance=0.2, source="spec.pdf", location="page 2"):
    return Hit(text=text, source=source, location=location, page=2, distance=distance)


class RAGPipelineTests(unittest.TestCase):
    def test_question_is_validated(self):
        with self.assertRaises(ValueError):
            RAGPipeline.validate_question("hi")
        with self.assertRaises(ValueError):
            RAGPipeline.validate_question("x" * 2000)

    def test_missing_information_returns_not_found_without_calling_model(self):
        llm = FakeLLM()
        rag = RAGPipeline(FakeStore({}), llm)
        result = rag.answer("What is the warranty period?")
        self.assertEqual(result.text, NOT_FOUND_MESSAGE)
        self.assertFalse(result.found)
        self.assertEqual(llm.prompts, [])

    def test_weak_matches_are_ignored(self):
        llm = FakeLLM()
        store = FakeStore({"spec.pdf": [hit("Unrelated text", distance=0.9)]})
        result = RAGPipeline(store, llm).answer("What is the warranty period?")
        self.assertFalse(result.found)
        self.assertEqual(llm.prompts, [])

    def test_cited_answer_returns_the_matching_chunks(self):
        hits = [hit("Battery life is 24 hours.", location="page 2"), hit("Weight is 1.2 kg.", location="page 4")]
        llm = FakeLLM("The battery lasts 24 hours [1].")
        result = RAGPipeline(FakeStore({"spec.pdf": hits}), llm).answer("How long is the battery?", "spec.pdf")
        self.assertTrue(result.found)
        self.assertEqual([c.location for c in result.citations], ["page 2"])
        self.assertIn("[1]", llm.prompts[0])
        self.assertIn("Battery life is 24 hours.", llm.prompts[0])

    def test_answer_without_citation_is_not_shown_as_fact(self):
        hits = [hit("Battery life is 24 hours.")]
        llm = FakeLLM("The battery lasts about two days.")
        result = RAGPipeline(FakeStore({"spec.pdf": hits}), llm).answer("How long is the battery?")
        self.assertFalse(result.found)
        self.assertEqual(result.text, NOT_FOUND_MESSAGE)

    def test_model_saying_not_found_is_respected(self):
        hits = [hit("Battery life is 24 hours.")]
        llm = FakeLLM(NOT_FOUND_MESSAGE)
        result = RAGPipeline(FakeStore({"spec.pdf": hits}), llm).answer("What colour is the case?")
        self.assertFalse(result.found)

    def test_compare_requires_two_different_documents(self):
        rag = RAGPipeline(FakeStore({}), FakeLLM())
        with self.assertRaises(ValueError):
            rag.compare("a.pdf", "a.pdf")

    def test_compare_uses_excerpts_from_both_documents(self):
        store = FakeStore({
            "v1.pdf": [hit("Price is 999 dollars.", source="v1.pdf")],
            "v2.pdf": [hit("Price is 1099 dollars.", source="v2.pdf")],
        })
        llm = FakeLLM("1) Similarities: none. 2) Differences: price [A1] vs [B1].")
        result = RAGPipeline(store, llm).compare("v1.pdf", "v2.pdf", "price")
        self.assertIn("[A1]", llm.prompts[0])
        self.assertIn("[B1]", llm.prompts[0])
        self.assertEqual(len(result.hits_a), 1)
        self.assertEqual(len(result.hits_b), 1)

    def test_quiz_retries_once_after_invalid_json(self):
        good = json.dumps([{"question": "Q?", "options": ["a", "b", "c", "d"], "answer": "A"}])
        llm = FakeLLM("not json at all", good)
        store = FakeStore({"notes.txt": [hit("Important fact.", source="notes.txt")]})
        questions = RAGPipeline(store, llm).generate_quiz("notes.txt", 3)
        self.assertEqual(len(questions), 1)
        self.assertEqual(len(llm.prompts), 2)

    def test_quiz_fails_after_two_invalid_answers(self):
        llm = FakeLLM("nope", "still nope")
        store = FakeStore({"notes.txt": [hit("Important fact.", source="notes.txt")]})
        with self.assertRaises(Exception):
            RAGPipeline(store, llm).generate_quiz("notes.txt", 3)


if __name__ == "__main__":
    unittest.main()
