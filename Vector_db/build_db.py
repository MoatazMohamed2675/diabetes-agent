
from __future__ import annotations

import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parent
CHUNKS_PATH = BASE_DIR / "data" / "chunks.json"
DB_DIR = BASE_DIR / "chroma_db"

COLLECTION_NAME = "diabetes_education_rag_e5_large"
EMBEDDING_MODEL = "intfloat/multilingual-e5-large"
BATCH_SIZE = 8


def load_chunks(path: Path = CHUNKS_PATH) -> list[dict]:
    """Load the prepared JSON chunks and their metadata."""

    if not path.exists():
        raise FileNotFoundError(
            f"Chunks file not found: {path}. Run prepare_data.py first."
        )

    chunks = json.loads(path.read_text(encoding="utf-8"))

    if not isinstance(chunks, list) or not chunks:
        raise ValueError("No valid chunks found.")

    records = []
    seen_ids = set()

    for chunk in chunks:
        chunk_id = str(chunk["id"])
        text = chunk["text"]

        if not text.strip():
            continue

        if chunk_id in seen_ids:
            raise ValueError(f"Duplicate chunk ID: {chunk_id}")

        seen_ids.add(chunk_id)

        source = chunk.get("source", "Unknown source")
        page = chunk.get("page")

        metadata = {
            "source_name": source,
            "source_file": source,
            "chunk_index": int(chunk.get("chunk_index", 0)),
        }

        if page is not None:
            metadata["page_start"] = int(page)
            metadata["page_end"] = int(page)

        records.append({
            "id": chunk_id,
            "text": text,
            "metadata": metadata,
        })

    if not records:
        raise ValueError("No usable chunks found.")

    return records


def build_vector_db(reset: bool = True) -> chromadb.Collection:
    """Generate E5 passage embeddings and store them in ChromaDB."""

    chunks = load_chunks()

    print(f"Loading embedding model: {EMBEDDING_MODEL}")
    model = SentenceTransformer(EMBEDDING_MODEL)

    passages = [
        f"passage: {chunk['text']}"
        for chunk in chunks
    ]

    print(f"Generating embeddings for {len(passages)} chunks...")

    embeddings = model.encode(
        passages,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    client = chromadb.PersistentClient(path=str(DB_DIR))

    existing = {
        c if isinstance(c, str) else c.name
        for c in client.list_collections()
    }

    if reset and COLLECTION_NAME in existing:
        client.delete_collection(name=COLLECTION_NAME)

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    collection.upsert(
        ids=[chunk["id"] for chunk in chunks],
        embeddings=embeddings.tolist(),
        documents=[chunk["text"] for chunk in chunks],
        metadatas=[chunk["metadata"] for chunk in chunks],
    )

    if collection.count() != len(chunks):
        raise RuntimeError(
            f"Expected {len(chunks)} chunks, found {collection.count()}."
        )

    print("\nChromaDB built successfully.")
    print(f"Collection: {COLLECTION_NAME}")
    print(f"Indexed chunks: {collection.count()}")
    print(f"Embedding model: {EMBEDDING_MODEL}")

    query_embedding = model.encode(
        ["query: What HbA1c levels diagnose diabetes and prediabetes?"],
        normalize_embeddings=True,
        convert_to_numpy=True,
    )[0].tolist()

    sample = collection.query(
        query_embeddings=[query_embedding],
        n_results=1,
        include=["metadatas", "distances"],
    )

    if sample["ids"][0]:
        metadata = sample["metadatas"][0][0]
        similarity = round(1 - sample["distances"][0][0], 4)

        print("\nSmoke test:")
        print(f"Chunk: {sample['ids'][0][0]}")
        print(f"Similarity: {similarity}")
        print(f"Source: {metadata['source_name']}")
        print(f"Page: {metadata.get('page_start', '?')}")

    return collection


if __name__ == "__main__":
    build_vector_db(reset=True)
