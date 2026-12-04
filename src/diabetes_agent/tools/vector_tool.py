from __future__ import annotations

import json
import logging
import os
from dotenv import load_dotenv
from pathlib import Path
from typing import Any, Optional

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
for _log in ("sentence_transformers", "transformers", "huggingface_hub"):
    logging.getLogger(_log).setLevel(logging.ERROR)

import chromadb
from langchain_core.tools import tool
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parents[3]
load_dotenv(BASE_DIR / ".env")
DB_DIR = Path(os.getenv("CHROMA_PERSIST_DIRECTORY", str(BASE_DIR / "chroma_db")))
if not DB_DIR.is_absolute():
    DB_DIR = BASE_DIR / DB_DIR

COLLECTION_NAME = os.getenv("COLLECTION_NAME", "diabetes_knowledge")
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

DEFAULT_TOP_K = 5
DEFAULT_MIN_SIMILARITY = 0.35
MAX_TOP_K = 10
MAX_QUERY_CHARS = 1000

EDUCATIONAL_DISCLAIMER = (
    "Educational information only; not a medical diagnosis or treatment prescription."
)


class ChromaRetrievalService:
    """Semantic retrieval service using SentenceTransformers and ChromaDB."""

    def __init__(
        self,
        persist_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
    ):
        self.persist_dir = Path(persist_dir or DB_DIR)
        if not self.persist_dir.is_absolute():
            self.persist_dir = BASE_DIR / self.persist_dir

        self.collection_name = collection_name or COLLECTION_NAME
        self.model = None
        self.chroma_client = None
        self.collection = None

    def initialize(self) -> None:
        """Load the embedding model and connect to ChromaDB once."""
        if self.model is not None and self.collection is not None:
            return

        if not self.persist_dir.exists():
            raise FileNotFoundError(
                f"ChromaDB directory not found: {self.persist_dir}. Run build_db.py first."
            )

        self.chroma_client = chromadb.PersistentClient(path=str(self.persist_dir))
        names = {
            c if isinstance(c, str) else c.name
            for c in self.chroma_client.list_collections()
        }
        if self.collection_name not in names:
            raise LookupError(
                f"Collection '{self.collection_name}' not found. Run build_db.py first."
            )

        col = self.chroma_client.get_collection(name=self.collection_name)
        if col.count() == 0:
            raise LookupError("The ChromaDB collection is empty. Run build_db.py first.")

        if self.model is None:
            from sentence_transformers import SentenceTransformer

            logging.info(f"Loading embedding model: {EMBEDDING_MODEL}")
            self.model = SentenceTransformer(EMBEDDING_MODEL)

        self.collection = col

    def retrieve(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
    ) -> dict[str, Any]:
        """Validate input, encode query, and return passages above min_similarity."""
        if not isinstance(query, str) or sum(c.isalpha() for c in query) < 2:
            return {
                "status": "invalid_input",
                "query": str(query),
                "result_count": 0,
                "results": [],
                "error": "Query must contain at least 2 alphabetic characters.",
            }

        query = " ".join(query.strip().split())[:MAX_QUERY_CHARS]

        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            return {
                "status": "invalid_input",
                "query": query,
                "result_count": 0,
                "results": [],
                "error": "top_k must be a positive integer.",
            }

        try:
            if self.collection is None or self.model is None:
                self.initialize()

            k = min(top_k, MAX_TOP_K, self.collection.count())
            query_embedding = self.model.encode(
                [query],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )[0].tolist()

            raw = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=k,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:
            return {
                "status": "retrieval_error",
                "query": query,
                "result_count": 0,
                "results": [],
                "error": str(exc),
            }

        sources = []
        highest_similarity: Optional[float] = None
        for cid, document, metadata, distance in zip(
            (raw.get("ids") or [[]])[0],
            (raw.get("documents") or [[]])[0],
            (raw.get("metadatas") or [[]])[0],
            (raw.get("distances") or [[]])[0],
        ):
            metadata = metadata or {}
            score = round(1.0 - float(distance), 4)
            highest_similarity = score if highest_similarity is None else max(highest_similarity, score)
            if score < min_similarity:
                continue

            page_start = metadata.get("page_start", "?")
            page_end = metadata.get("page_end", "?")
            pages = str(page_start) if page_start == page_end else f"{page_start}-{page_end}"
            sources.append({
                "chunk_id": cid,
                "similarity_score": score,
                "source_name": metadata.get("source_name", "Unknown source"),
                "pages": pages,
                "content": document,
            })

        if not sources:
            return {
                "status": "no_relevant_results",
                "query": query,
                "result_count": 0,
                "highest_similarity": highest_similarity,
                "results": [],
                "message": f"No relevant diabetes education passages met the similarity threshold ({min_similarity}).",
            }

        return {
            "status": "ok",
            "query": query,
            "result_count": len(sources),
            "highest_similarity": highest_similarity,
            "results": sources,
            "disclaimer": EDUCATIONAL_DISCLAIMER,
        }


_SERVICE: Optional[ChromaRetrievalService] = None


def get_retrieval_service() -> ChromaRetrievalService:
    """Return the initialized retrieval service."""
    global _SERVICE
    if _SERVICE is None:
        svc = ChromaRetrievalService()
        svc.initialize()
        _SERVICE = svc
    return _SERVICE


def retrieve_diabetes_info(
    query: str,
    top_k: int = DEFAULT_TOP_K,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> dict[str, Any]:
    """Convenience function for semantic retrieval."""
    global _SERVICE
    if _SERVICE is None:
        _SERVICE = ChromaRetrievalService()
    return _SERVICE.retrieve(query, top_k=top_k, min_similarity=min_similarity)


class DiabetesSearchInput(BaseModel):
    query: str = Field(
        ...,
        description=(
            "Question about diabetes, prediabetes, symptoms, "
            "risk factors, screening, diagnosis, prevention, "
            "monitoring, or complications."
        ),
    )
    top_k: int = Field(
        default=DEFAULT_TOP_K,
        ge=1,
        le=MAX_TOP_K,
        description=f"Number of passages to retrieve (1-{MAX_TOP_K}).",
    )


@tool("search_diabetes_guidelines", args_schema=DiabetesSearchInput)
def search_diabetes_guidelines(
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> str:
    """Search diabetes education documents using semantic retrieval."""
    return json.dumps(retrieve_diabetes_info(query, top_k=top_k), indent=2, ensure_ascii=False)


if __name__ == "__main__":
    import sys

    q = (
        " ".join(sys.argv[1:]).strip()
        or "What HbA1c and fasting glucose levels diagnose prediabetes and diabetes?"
    )
    print(json.dumps(retrieve_diabetes_info(q, top_k=DEFAULT_TOP_K), indent=2, ensure_ascii=False))
