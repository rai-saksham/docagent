"""Chroma (vectors) plus an in-memory BM25 index built from the same chunks."""

import re
from collections import Counter

import chromadb
from rank_bm25 import BM25Okapi

from app import config
from app.embeddings import embed, embed_query


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class Store:
    def __init__(self, path=None, embed_fn=embed, query_fn=embed_query):
        self.embed_fn, self.query_fn = embed_fn, query_fn
        client = chromadb.PersistentClient(path=str(path or config.DATA_DIR / "chroma"))
        self.col = client.get_or_create_collection(
            "docs", metadata={"hnsw:space": "cosine"}, embedding_function=None
        )
        self._rebuild()

    def _rebuild(self):
        got = self.col.get(include=["documents", "metadatas"])
        rows = zip(got["ids"], got["documents"], got["metadatas"])
        self.chunks = {i: {"text": d, **m} for i, d, m in rows}
        self.ids = list(self.chunks)
        corpus = [tokenize(self.chunks[i]["text"]) for i in self.ids]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def add(self, chunks: list[dict]):
        # Replace by source, so a re-upload never duplicates chunks
        self.col.delete(where={"source": chunks[0]["source"]})
        texts = [c["text"] for c in chunks]
        self.col.add(
            ids=[c["chunk_id"] for c in chunks],
            documents=texts,
            embeddings=self.embed_fn(texts),
            metadatas=[{k: c[k] for k in ("source", "page", "chunk_id")} for c in chunks],
        )
        self._rebuild()

    def vector_search(self, question: str, n: int) -> list[str]:
        if not self.ids:
            return []
        result = self.col.query(
            query_embeddings=[self.query_fn(question)], n_results=min(n, len(self.ids))
        )
        return result["ids"][0]

    def keyword_search(self, question: str, n: int) -> list[str]:
        if not self.bm25:
            return []
        scores = self.bm25.get_scores(tokenize(question))
        ranked = sorted(zip(self.ids, scores), key=lambda x: x[1], reverse=True)
        return [i for i, score in ranked[:n] if score != 0]

    def documents(self) -> dict[str, int]:
        return dict(Counter(c["source"] for c in self.chunks.values()))
