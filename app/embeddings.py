"""Local embedding model, loaded once."""

from functools import lru_cache

from app import config

QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


@lru_cache
def model():
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(config.EMBEDDING_MODEL)


def embed(texts: list[str]) -> list[list[float]]:
    return model().encode(texts, normalize_embeddings=True).tolist()


def embed_query(question: str) -> list[float]:
    prefix = QUERY_PREFIX if "bge" in config.EMBEDDING_MODEL else ""
    return embed([prefix + question])[0]
