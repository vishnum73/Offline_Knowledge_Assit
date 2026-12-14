"""ChromaDB storage for document chunks.

Chunks are stored locally in data/chroma_db. Every chunk records its source file,
a hash of the file content and a per-indexing id, which lets us detect duplicates
and replace documents safely.
"""
import uuid
from dataclasses import dataclass

from config import CHROMA_COLLECTION, CHROMA_DIR, EMBEDDING_MODEL
from src.document_loader import Chunk


class VectorStoreError(Exception):
    """Raised when the database or the embedding model cannot be used."""


@dataclass
class IndexedDoc:
    name: str
    chunks: int
    file_hash: str
    doc_id: str


@dataclass(frozen=True)
class Hit:
    text: str
    source: str
    location: str
    page: int | None
    distance: float


class VectorStore:
    def __init__(self, persist_dir=CHROMA_DIR, embedding_model: str = EMBEDDING_MODEL, embedding_function=None):
        try:
            import chromadb
        except ImportError as exc:
            raise VectorStoreError("chromadb is not installed. Run: pip install -r requirements.txt") from exc

        if embedding_function is None:
            try:
                from chromadb.utils import embedding_functions
                embedding_function = embedding_functions.SentenceTransformerEmbeddingFunction(
                    model_name=embedding_model
                )
            except Exception as exc:
                raise VectorStoreError(
                    f"The embedding model '{embedding_model}' could not be loaded. "
                    "It is downloaded once from the internet on the first run, then works offline. "
                    f"Details: {exc}"
                ) from exc

        try:
            self._client = chromadb.PersistentClient(path=str(persist_dir))
            self._collection = self._client.get_or_create_collection(
                name=CHROMA_COLLECTION,
                embedding_function=embedding_function,
                metadata={"hnsw:space": "cosine"},
            )
        except Exception as exc:
            raise VectorStoreError(f"The vector database could not be opened in {persist_dir}: {exc}") from exc

    def count(self) -> int:
        return self._collection.count()

    def find_document(self, name: str) -> IndexedDoc | None:
        data = self._collection.get(where={"source": name}, include=["metadatas"])
        metas = data.get("metadatas") or []
        if not metas:
            return None
        return IndexedDoc(name, len(metas), metas[0]["file_hash"], metas[0]["doc_id"])

    def list_documents(self) -> list[IndexedDoc]:
        data = self._collection.get(include=["metadatas"])
        grouped: dict[str, IndexedDoc] = {}
        for meta in data.get("metadatas") or []:
            name = meta["source"]
            if name in grouped:
                grouped[name].chunks += 1
            else:
                grouped[name] = IndexedDoc(name, 1, meta["file_hash"], meta["doc_id"])
        return sorted(grouped.values(), key=lambda d: d.name.lower())

    def index_document(self, name: str, file_hash: str, chunks: list[Chunk], batch_size: int = 64) -> int:
        """Store a document's chunks. The old version is removed only after the new one is fully stored."""
        if not chunks:
            raise VectorStoreError("There is no text to index.")

        doc_id = uuid.uuid4().hex
        ids = [f"{doc_id}:{i}" for i in range(len(chunks))]
        documents = [c.text for c in chunks]
        metadatas = [
            {
                "source": name,
                "file_hash": file_hash,
                "doc_id": doc_id,
                "location": c.location,
                "page": c.page if c.page is not None else -1,
                "start_line": c.start_line if c.start_line is not None else -1,
                "end_line": c.end_line if c.end_line is not None else -1,
            }
            for c in chunks
        ]

        try:
            for start in range(0, len(ids), batch_size):
                end = start + batch_size
                self._collection.add(
                    ids=ids[start:end], documents=documents[start:end], metadatas=metadatas[start:end]
                )
        except Exception as exc:
            self._remove_quietly(where={"doc_id": doc_id})
            raise VectorStoreError(
                f"Indexing '{name}' failed. The previous version, if there was one, was kept. Details: {exc}"
            ) from exc

        # Only now that the new version is complete, remove the old one
        self._remove_quietly(where={"$and": [{"source": name}, {"doc_id": {"$ne": doc_id}}]})
        return len(ids)

    def delete_document(self, name: str) -> None:
        self._collection.delete(where={"source": name})

    def search(self, query: str, k: int, source: str | None = None) -> list[Hit]:
        total = self._collection.count()
        if total == 0 or not query.strip():
            return []
        kwargs = {"query_texts": [query], "n_results": min(k, total), "include": ["documents", "metadatas", "distances"]}
        if source:
            kwargs["where"] = {"source": source}
        result = self._collection.query(**kwargs)

        hits: list[Hit] = []
        for text, meta, distance in zip(
            result["documents"][0], result["metadatas"][0], result["distances"][0]
        ):
            page = meta.get("page", -1)
            hits.append(
                Hit(
                    text=text,
                    source=meta["source"],
                    location=meta["location"],
                    page=page if page and page > 0 else None,
                    distance=float(distance),
                )
            )
        return hits

    def _remove_quietly(self, where: dict) -> None:
        try:
            self._collection.delete(where=where)
        except Exception:
            pass
