"""Pure-Python chunking logic (unit-tested locally, no Spark needed)."""

import hashlib

from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

CHUNK_SIZE = 800  # characters; small docs + 1024-dim gte-large embeddings work well at this size
CHUNK_OVERLAP = 100

_header_splitter = MarkdownHeaderTextSplitter(
    headers_to_split_on=[("#", "h1"), ("##", "h2"), ("###", "h3")], strip_headers=False
)
_text_splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP)


def chunk_id(doc_path: str, text: str) -> str:
    """Content-addressed id: unchanged chunks keep their id, so re-ingestion is idempotent."""
    return hashlib.sha256(f"{doc_path}\n{text}".encode()).hexdigest()


def chunk_markdown(text: str, doc_path: str) -> list[dict]:
    """Split by markdown headers first (keeps sections coherent), then by size."""
    chunks = []
    for section in _text_splitter.split_documents(_header_splitter.split_text(text)):
        body = section.page_content.strip()
        if not body:
            continue
        title = " > ".join(section.metadata[h] for h in ("h1", "h2", "h3") if h in section.metadata)
        chunks.append(
            {"chunk_id": chunk_id(doc_path, body), "doc_path": doc_path, "section": title, "chunk": body}
        )
    return chunks
