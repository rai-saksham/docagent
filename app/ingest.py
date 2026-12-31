"""PDF -> pages -> chunks with metadata."""

import io

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from app import config

splitter = RecursiveCharacterTextSplitter(
    chunk_size=config.CHUNK_SIZE,
    chunk_overlap=config.CHUNK_OVERLAP,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def chunk_pages(pages: list[str], source: str) -> list[dict]:
    return [
        {"text": piece, "source": source, "page": n, "chunk_id": f"{source}:p{n}:c{i}"}
        for n, text in enumerate(pages, start=1)
        for i, piece in enumerate(splitter.split_text(text))
    ]


def ingest_pdf(data: bytes, source: str) -> list[dict]:
    reader = PdfReader(io.BytesIO(data))
    chunks = chunk_pages([p.extract_text() or "" for p in reader.pages], source)
    if not chunks:
        raise ValueError(f"{source}: no extractable text (scanned PDF?)")
    return chunks
