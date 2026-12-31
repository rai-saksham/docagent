"""Hybrid search, Reciprocal Rank Fusion and cross-encoder rerank."""

from functools import lru_cache

from app import config


def rrf(rankings: list[list[str]], k: int = 60) -> list[str]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0) + 1 / (k + rank)
    return sorted(scores, key=scores.get, reverse=True)


@lru_cache
def reranker():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(config.RERANK_MODEL)


def rerank_scores(question: str, texts: list[str]) -> list[float]:
    return reranker().predict([(question, t) for t in texts]).tolist()


def retrieve(store, question, top_k=None, mode="hybrid_rerank", score_fn=rerank_scores):
    top_k = top_k or config.TOP_K
    ids = store.vector_search(question, config.CANDIDATES)
    if mode != "vector":
        ids = rrf([ids, store.keyword_search(question, config.CANDIDATES)])
    hits = [dict(store.chunks[i]) for i in ids[: config.RERANK_CANDIDATES]]
    if mode == "hybrid_rerank" and hits:
        for hit, score in zip(hits, score_fn(question, [h["text"] for h in hits])):
            hit["score"] = score
        hits.sort(key=lambda h: h["score"], reverse=True)
    return hits[:top_k]
