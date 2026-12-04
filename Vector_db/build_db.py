
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

BASE_DIR = Path(__file__).resolve().parent
CHUNKS_PATH = BASE_DIR / "data" / "chunks.json"
DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "diabetes_education_rag"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"


def load_chunks(chunks_path: Path = CHUNKS_PATH) -> list[dict]:
    """Load JSON chunks and convert them to ChromaDB records."""

    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Chunks file not found at {chunks_path}. "
            "Run 'python prepare_data.py' first."
        )

    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))

    if not isinstance(chunks, list) or not chunks:
        raise ValueError(f"No valid chunks found in {chunks_path.name}")

    formatted_chunks = []
    seen_ids = set()

    for index, chunk in enumerate(chunks):
        if not isinstance(chunk, dict):
            raise ValueError(f"Invalid chunk record at index {index}.")

        chunk_id = chunk.get("id")
        text = chunk.get("text")

        if not chunk_id or not isinstance(text, str) or not text.strip():
            raise ValueError(f"Chunk at index {index} has a missing ID or empty text.")

        chunk_id = str(chunk_id)

        if chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk ID: {chunk_id}")

        seen_ids.add(chunk_id)

        source = str(chunk.get("source") or "Unknown source")

        metadata = {
            "source_name": source,
            "source_file": source,
            "chunk_index": int(chunk.get("chunk_index", index)),
        }

        page = chunk.get("page")

        if page is not None:
            metadata["page_start"] = int(page)
            metadata["page_end"] = int(page)

        formatted_chunks.append({
            "chunk_id": chunk_id,
            "text": text,
            "metadata": metadata,
        })

    return formatted_chunks


def build_vector_db(
    chunks_path: Path = CHUNKS_PATH,
    db_dir: Path = DB_DIR,
    reset: bool = True,
) -> chromadb.Collection:
    """Create or rebuild the persistent ChromaDB collection."""

    chunks = load_chunks(chunks_path)

    client = chromadb.PersistentClient(path=str(db_dir))

    embedding_fn = SentenceTransformerEmbeddingFunction(
        model_name=EMBEDDING_MODEL
    )

    existing = client.list_collections()

    # Support ChromaDB versions returning either names or collection objects.
    collection_names = {
        item if isinstance(item, str) else item.name
        for item in existing
    }

    if reset and COLLECTION_NAME in collection_names:
        client.delete_collection(name=COLLECTION_NAME)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    collection.upsert(
        ids=[c["chunk_id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
    )

    # Verify that all submitted chunk IDs exist in the collection.
    expected_ids = {c["chunk_id"] for c in chunks}
    stored_ids = set(collection.get(ids=list(expected_ids))["ids"])

    missing_ids = expected_ids - stored_ids

    if missing_ids:
        raise RuntimeError(
            f"Failed to index {len(missing_ids)} chunks."
        )

    print(f"Database built successfully.")
    print(f"Database location: {db_dir}")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Indexed chunks: {collection.count()}")
    print(f"Embedding model: {EMBEDDING_MODEL}")

    # Smoke test
    sample = collection.query(
        query_texts=[
            "What HbA1c level diagnoses diabetes and prediabetes?"
        ],
        n_results=1,
        include=["metadatas", "distances"],
    )

    if sample["ids"] and sample["ids"][0]:
        meta = sample["metadatas"][0][0]
        similarity = round(
            1.0 - float(sample["distances"][0][0]), 4
        )

        print("\nSmoke test:")
        print(f"Chunk ID: {sample['ids'][0][0]}")
        print(f"Similarity: {similarity}")
        print(f"Source: {meta.get('source_name', 'Unknown')}")
        print(f"Page: {meta.get('page_start', '?')}")

    return collection


if __name__ == "__main__":
    build_vector_db(reset=True)
