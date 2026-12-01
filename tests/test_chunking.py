import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "rag"))

from chunking import CHUNK_SIZE, chunk_id, chunk_markdown  # noqa: E402

DOCS = Path(__file__).resolve().parents[1] / "data" / "docs"


def test_chunk_ids_are_stable_and_content_addressed():
    assert chunk_id("a.md", "x") == chunk_id("a.md", "x")
    assert chunk_id("a.md", "x") != chunk_id("a.md", "y")
    assert chunk_id("a.md", "x") != chunk_id("b.md", "x")


def test_sections_carry_header_metadata():
    chunks = chunk_markdown("# Title\n\n## Part\n\nHello world.", "doc.md")
    assert chunks[-1]["section"] == "Title > Part"
    assert chunks[-1]["doc_path"] == "doc.md"


def test_sample_docs_chunk_within_size_and_unique():
    chunks = [c for p in sorted(DOCS.glob("*.md")) for c in chunk_markdown(p.read_text(), p.name)]
    assert len(chunks) >= len(list(DOCS.glob("*.md")))
    assert all(0 < len(c["chunk"]) <= CHUNK_SIZE for c in chunks)
    assert len({c["chunk_id"] for c in chunks}) == len(chunks)


def test_eval_facts_are_answerable_from_docs():
    import json

    corpus = " ".join(p.read_text() for p in DOCS.glob("*.md"))
    eval_file = DOCS.parents[1] / "eval" / "eval_set.jsonl"
    rows = [json.loads(line) for line in eval_file.read_text().splitlines()]
    assert len(rows) >= 5
    for r in rows:
        assert r["question"] and r["expected_facts"]
    assert "15 GB" in corpus and "AES-256" in corpus
