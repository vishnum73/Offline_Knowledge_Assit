import hashlib
import importlib.util
import tempfile
import unittest
from pathlib import Path

HAS_CHROMA = importlib.util.find_spec("chromadb") is not None


class HashEmbedder:
    """Deterministic bag-of-words embedder so ChromaDB tests need no model download."""

    DIM = 64

    def __call__(self, input):
        vectors = []
        for text in input:
            vector = [0.0] * self.DIM
            for word in text.lower().split():
                digest = hashlib.md5(word.encode("utf-8")).digest()
                vector[digest[0] % self.DIM] += 1.0
            vectors.append(vector)
        return vectors

    @staticmethod
    def name():
        return "hash-test-embedder"

    def is_legacy(self):
        return False

    def get_config(self):
        return {"dimension": self.DIM}

    @staticmethod
    def build_from_config(config):
        return HashEmbedder()

    def default_space(self):
        return "cosine"

    def supported_spaces(self):
        return ["cosine"]


@unittest.skipUnless(HAS_CHROMA, "chromadb is not installed")
class VectorStoreTests(unittest.TestCase):
    def setUp(self):
        from src.document_loader import Chunk
        from src.vector_store import VectorStore
        self._tmp = tempfile.TemporaryDirectory()
        self.store = VectorStore(persist_dir=Path(self._tmp.name), embedding_function=HashEmbedder())
        self.Chunk = Chunk

    def tearDown(self):
        self.store._client._system.stop()
        self.store._client.clear_system_cache()
        self._tmp.cleanup()

    def test_index_search_and_list(self):
        chunks = [self.Chunk("battery life is 24 hours", "spec.pdf", "page 2", page=2),
                  self.Chunk("weight is 1.2 kg", "spec.pdf", "page 4", page=4)]
        self.assertEqual(self.store.index_document("spec.pdf", "hash1", chunks), 2)
        hits = self.store.search("battery life", k=2, source="spec.pdf")
        self.assertEqual(hits[0].location, "page 2")
        self.assertEqual(hits[0].page, 2)
        docs = self.store.list_documents()
        self.assertEqual([(d.name, d.chunks) for d in docs], [("spec.pdf", 2)])

    def test_same_file_is_detected_by_hash(self):
        chunks = [self.Chunk("some text here", "a.txt", "line 1", start_line=1, end_line=1)]
        self.store.index_document("a.txt", "abc", chunks)
        self.assertEqual(self.store.find_document("a.txt").file_hash, "abc")
        self.assertIsNone(self.store.find_document("missing.txt"))

    def test_reindexing_replaces_old_chunks(self):
        old = [self.Chunk("old version text", "a.txt", "line 1", start_line=1, end_line=1)]
        new = [self.Chunk("new version text one", "a.txt", "line 1", start_line=1, end_line=1),
               self.Chunk("new version text two", "a.txt", "line 2", start_line=2, end_line=2)]
        self.store.index_document("a.txt", "v1", old)
        self.store.index_document("a.txt", "v2", new)
        self.assertEqual(self.store.find_document("a.txt").chunks, 2)
        texts = [h.text for h in self.store.search("version", k=10, source="a.txt")]
        self.assertNotIn("old version text", texts)

    def test_delete_document_removes_only_that_document(self):
        self.store.index_document("a.txt", "h1", [self.Chunk("alpha", "a.txt", "line 1")])
        self.store.index_document("b.txt", "h2", [self.Chunk("beta", "b.txt", "line 1")])
        self.store.delete_document("a.txt")
        self.assertEqual([d.name for d in self.store.list_documents()], ["b.txt"])

    def test_empty_chunk_list_is_rejected(self):
        from src.vector_store import VectorStoreError
        with self.assertRaises(VectorStoreError):
            self.store.index_document("empty.txt", "h", [])


if __name__ == "__main__":
    unittest.main()
