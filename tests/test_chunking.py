from app.ingest import chunk_pages


def test_size_overlap_and_metadata():
    text = " ".join(f"word{i}" for i in range(500))
    chunks = chunk_pages([text], "a.pdf")
    assert len(chunks) > 1
    assert all(len(c["text"]) <= 880 for c in chunks)
    assert chunks[1]["text"].split()[0] in chunks[0]["text"]
    assert {"source", "page", "chunk_id"} <= set(chunks[0])
