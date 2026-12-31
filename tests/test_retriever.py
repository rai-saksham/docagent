from app.retriever import retrieve
from app.store import Store


def fake_embed(texts):
    return [[1.0, float("leave" in t), float("XJ42" in t)] for t in texts]


def test_keyword_match_is_found(tmp_path):
    store = Store(tmp_path, fake_embed, lambda q: fake_embed([q])[0])
    texts = ["annual leave rules", "product code XJ42", "office parking"]
    store.add(
        [
            {"text": t, "source": "a.pdf", "page": i, "chunk_id": f"c{i}"}
            for i, t in enumerate(texts, 1)
        ]
    )
    hits = retrieve(store, "XJ42", top_k=1, mode="hybrid")
    assert hits[0]["page"] == 2
