"""
Local embeddings using fastembed (ONNX, CPU-only, no API key, no extra server).

Env vars:
    EMBEDDING_MODEL  fastembed model name (default: BAAI/bge-small-en-v1.5, 384 dims)
"""

import os
from functools import lru_cache

from dotenv import load_dotenv
from fastembed import TextEmbedding
from langchain_core.embeddings import Embeddings

load_dotenv()

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
DEFAULT_DIM = 384  # dimension of the default model; used for the pgvector column


class FastEmbedEmbeddings(Embeddings):
    """LangChain-compatible wrapper around fastembed's TextEmbedding."""

    def __init__(self, model_name: str | None = None, batch_size: int = 64):
        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL)
        self.batch_size = batch_size
        self._model = TextEmbedding(model_name=self.model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [
            vector.tolist()
            for vector in self._model.embed(texts, batch_size=self.batch_size)
        ]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


@lru_cache(maxsize=1)
def get_embeddings() -> FastEmbedEmbeddings:
    """Load the model once per process and reuse it."""
    return FastEmbedEmbeddings()