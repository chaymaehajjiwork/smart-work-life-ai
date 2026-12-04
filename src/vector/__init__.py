"""Hybrid retrieval (dense + lexical RRF), chunking and PII-gated ingestion."""

from src.vector.chunker import Chunk, RecursiveChunker, ScrubbedDocument
from src.vector.store import (
    HashingEmbedding,
    LocalVectorStore,
    QdrantVectorStore,
    VectorHit,
    VectorRecord,
    build_vector_store,
)

__all__ = [
    "Chunk",
    "RecursiveChunker",
    "ScrubbedDocument",
    "HashingEmbedding",
    "LocalVectorStore",
    "QdrantVectorStore",
    "VectorHit",
    "VectorRecord",
    "build_vector_store",
]
