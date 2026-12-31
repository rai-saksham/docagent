"""Validated ingestion."""

from pathlib import Path

from app import config
from app.ingest import ingest_pdf


def add_pdf(store, name: str, data: bytes) -> int:
    name = Path(name).name
    if not data.startswith(b"%PDF"):
        raise ValueError(f"{name}: not a PDF")
    if len(data) > config.MAX_FILE_MB * 1024 * 1024:
        raise ValueError(f"{name}: larger than {config.MAX_FILE_MB} MB")
    try:
        chunks = ingest_pdf(data, name)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"{name}: could not read this PDF") from exc
    store.add(chunks)
    return len(chunks)


def load_samples(store) -> dict[str, int]:
    indexed = store.documents()
    return {
        p.name: indexed.get(p.name) or add_pdf(store, p.name, p.read_bytes())
        for p in config.SAMPLE_DIR.glob("*.pdf")
    }
