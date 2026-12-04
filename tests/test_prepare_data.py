from Vector_db.prepare_data import clean_text, chunk_text, prepare_documents


def test_clean_text_removes_repeated_header():
    text = "Header 1\nReal content here."
    repeated = {"Header #"}
    assert "Header" not in clean_text(text, repeated)


def test_chunk_text_respects_size_and_overlap():
    text = "\n\n".join(f"Sentence number {i} about diabetes." for i in range(100))
    chunks = chunk_text(text, chunk_size=200, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 200 + 50 + 1 for c in chunks)


def test_chunk_text_rejects_bad_overlap():
    import pytest
    with pytest.raises(ValueError):
        chunk_text("hello", chunk_size=100, overlap=100)


def test_prepare_documents_has_metadata_and_unique_ids():
    docs = prepare_documents("data/raw")
    assert len(docs) > 0
    assert all({"id", "text", "source", "page", "chunk_index"} <= d.keys() for d in docs)
    assert len({d["id"] for d in docs}) == len(docs)