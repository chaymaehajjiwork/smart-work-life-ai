"""Vector storage with dense + lexical hybrid retrieval and reciprocal rank fusion.

Qdrant is the production backend; ``LocalVectorStore`` is a fully functional numpy
backend used for offline development, CI and single-node deployments. Both share the
same embedding provider and RRF ranking contract.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence, runtime_checkable

import numpy as np

from src.config import Settings, get_settings
from src.domain import StrictModel
from src.observability import get_logger, log_event
from src.vector.chunker import Chunk

logger = get_logger(__name__)
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


@runtime_checkable
class EmbeddingProvider(Protocol):
    dimension: int

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class VectorRecord:
    id: str
    text: str
    vector: list[float]
    metadata: dict[str, str] = field(default_factory=dict)


class VectorHit(StrictModel):
    id: str
    score: float
    text: str
    metadata: dict[str, str]


class HashingEmbedding:
    """Deterministic signed feature-hashing baseline (no network, reproducible).

    Swappable via configuration for a semantic model (Ollama / sentence-transformers).
    """

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._embed_one(text) for text in texts]

    def _embed_one(self, text: str) -> list[float]:
        tokens = _TOKEN_RE.findall(text.lower())
        vector = np.zeros(self.dimension, dtype=np.float64)
        for index, token in enumerate(tokens):
            self._add(vector, token, 1.0)
            if index + 1 < len(tokens):
                self._add(vector, f"{token}_{tokens[index + 1]}", 0.5)
        norm = float(np.linalg.norm(vector))
        if norm > 0:
            vector /= norm
        return vector.tolist()

    def _add(self, vector: np.ndarray, token: str, weight: float) -> None:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
        bucket = int.from_bytes(digest[:4], "big") % self.dimension
        sign = 1.0 if digest[4] % 2 == 0 else -1.0
        vector[bucket] += sign * weight


class OllamaEmbedding:
    """HTTP embedding provider for Ollama / vLLM-compatible embedding endpoints."""

    def __init__(self, base_url: str, model: str, dimension: int, timeout_s: float = 30.0) -> None:
        import httpx

        self.base_url = base_url.rstrip("/")
        self.model = model
        self.dimension = dimension
        self.timeout_s = timeout_s
        self._httpx = httpx

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        response = self._httpx.post(
            f"{self.base_url}/api/embed",
            json={"model": self.model, "input": list(texts)},
            timeout=self.timeout_s,
        )
        response.raise_for_status()
        payload = response.json()
        embeddings = payload.get("embeddings")
        if not isinstance(embeddings, list) or len(embeddings) != len(texts):
            raise ValueError("embedding endpoint returned an invalid payload")
        result: list[list[float]] = []
        for raw in embeddings:
            vector = [float(value) for value in raw]
            if len(vector) != self.dimension:
                raise ValueError(f"embedding dimension mismatch: {len(vector)} != {self.dimension}")
            norm = math.sqrt(sum(value * value for value in vector))
            result.append([value / norm for value in vector] if norm else vector)
        return result


def sparse_weights(text: str) -> dict[int, float]:
    counts: dict[str, int] = {}
    for token in _TOKEN_RE.findall(text.lower()):
        counts[token] = counts.get(token, 0) + 1
    weights: dict[int, float] = {}
    for token, count in counts.items():
        index = int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big") % 50_000
        weights[index] = 1.0 + math.log(count)
    return weights


def _rrf(rankings: list[list[str]], k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


class LocalVectorStore:
    """In-memory numpy hybrid store with exact cosine and BM25-like lexical ranking."""

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self._records: dict[str, VectorRecord] = {}
        self._ids: list[str] = []
        self._matrix = np.zeros((0, dimension), dtype=np.float64)

    def upsert(self, records: Sequence[VectorRecord]) -> int:
        for record in records:
            if len(record.vector) != self.dimension:
                raise ValueError(f"vector dimension mismatch for {record.id}")
            self._records[record.id] = record
        if self._records:
            ids = list(self._records)
            self._matrix = np.vstack([self._records[key].vector for key in ids])
            self._ids = ids
        else:  # pragma: no cover - defensive
            self._matrix = np.zeros((0, self.dimension))
            self._ids = []
        return len(records)

    def delete(self, ids: Sequence[str]) -> int:
        removed = 0
        for doc_id in ids:
            if doc_id in self._records:
                del self._records[doc_id]
                removed += 1
        self.upsert([])
        return removed

    def count(self) -> int:
        return len(self._records)

    def search(
        self,
        query: str,
        query_vector: Sequence[float],
        top_k: int = 5,
        alpha: float = 0.5,
    ) -> list[VectorHit]:
        if not self._records or top_k <= 0:
            return []
        query_array = np.asarray(query_vector, dtype=np.float64)
        if query_array.shape != (self.dimension,):
            raise ValueError("invalid query vector dimension")
        dense = (self._matrix @ query_array) / (
            np.linalg.norm(self._matrix, axis=1) * np.linalg.norm(query_array) + 1e-12
        )
        dense_order = np.argsort(-dense)
        dense_ranking = [self._ids[index] for index in dense_order]

        query_tokens = set(_TOKEN_RE.findall(query.lower()))
        doc_freq: dict[str, int] = {}
        for record in self._records.values():
            for token in set(_TOKEN_RE.findall(record.text.lower())) & query_tokens:
                doc_freq[token] = doc_freq.get(token, 0) + 1
        total = len(self._records)
        lexical: dict[str, float] = {}
        for doc_id, record in self._records.items():
            tokens = _TOKEN_RE.findall(record.text.lower())
            score = 0.0
            for token in query_tokens:
                if token not in tokens:
                    continue
                idf = math.log((total + 1) / (doc_freq.get(token, 0) + 1)) + 1.0
                score += tokens.count(token) * idf
            lexical[doc_id] = score
        lexical_ranking = [key for key, _ in sorted(lexical.items(), key=lambda item: (-item[1], item[0]))]

        fused = _rrf([dense_ranking, lexical_ranking])
        ordered = sorted(fused, key=lambda doc_id: (-fused[doc_id], doc_id))[:top_k]
        return [
            VectorHit(
                id=doc_id,
                score=round(fused[doc_id] + alpha * lexical.get(doc_id, 0.0) / (1 + lexical.get(doc_id, 0.0)), 6),
                text=self._records[doc_id].text,
                metadata=self._records[doc_id].metadata,
            )
            for doc_id in ordered
        ]

    def index_chunks(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        if len(chunks) != len(vectors):
            raise ValueError("chunks and vectors must have equal length")
        return self.upsert(
            [
                VectorRecord(
                    id=chunk.chunk_id,
                    text=chunk.text,
                    vector=list(vector),
                    metadata=chunk.metadata,
                )
                for chunk, vector in zip(chunks, vectors)
            ]
        )


class QdrantVectorStore:
    """Qdrant backend with named dense vector + sparse vector and RRF fusion."""

    def __init__(self, url: str, collection: str, embedding: EmbeddingProvider) -> None:
        try:
            from qdrant_client import QdrantClient, models  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise RuntimeError("qdrant-client is required for the Qdrant backend") from exc
        self._models = models
        self.client = QdrantClient(url=url, timeout=30)
        self.collection = collection
        self.embedding = embedding
        self._ensure_collection()

    def _ensure_collection(self) -> None:
        models = self._models
        if not self.client.collection_exists(self.collection):
            self.client.create_collection(
                collection_name=self.collection,
                vectors_config={"dense": models.VectorParams(size=self.embedding.dimension, distance=models.Distance.COSINE)},
                sparse_vectors_config={"sparse": models.SparseVectorParams()},
            )

    def upsert(self, records: Sequence[VectorRecord]) -> int:
        models = self._models
        points = [
            models.PointStruct(
                id=record.id,
                vector={
                    "dense": record.vector,
                    "sparse": models.SparseVector(
                        indices=list(sparse_weights(record.text)),
                        values=list(sparse_weights(record.text).values()),
                    ),
                },
                payload={"text": record.text, **record.metadata},
            )
            for record in records
        ]
        if points:
            self.client.upsert(collection_name=self.collection, points=points, wait=True)
        return len(points)

    def index_chunks(self, chunks: Sequence[Chunk], vectors: Sequence[Sequence[float]]) -> int:
        return self.upsert(
            [
                VectorRecord(chunk.chunk_id, chunk.text, list(vector), chunk.metadata)
                for chunk, vector in zip(chunks, vectors)
            ]
        )

    def count(self) -> int:
        return int(self.client.count(collection_name=self.collection, exact=True).count)

    def search(
        self,
        query: str,
        query_vector: Sequence[float],
        top_k: int = 5,
        alpha: float = 0.5,
    ) -> list[VectorHit]:
        models = self._models
        sparse = sparse_weights(query)
        response = self.client.query_points(
            collection_name=self.collection,
            prefetch=[
                models.Prefetch(query=list(query_vector), using="dense", limit=top_k * 4),
                models.Prefetch(
                    query=models.SparseVector(indices=list(sparse), values=list(sparse.values())),
                    using="sparse",
                    limit=top_k * 4,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=top_k,
            with_payload=True,
        )
        return [
            VectorHit(
                id=str(point.id),
                score=round(float(point.score), 6),
                text=str((point.payload or {}).get("text", "")),
                metadata={key: str(value) for key, value in (point.payload or {}).items() if key != "text"},
            )
            for point in response.points
        ]


def build_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    settings = settings or get_settings()
    if settings.embedding_backend == "ollama":
        return OllamaEmbedding(settings.ollama_url, settings.embedding_model, settings.embedding_dim, settings.llm_timeout_s)
    if settings.embedding_backend == "sentence_transformers":
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("sentence-transformers is not installed") from exc
        model = SentenceTransformer(settings.embedding_model)

        class _STEmbedding:
            dimension = model.get_sentence_embedding_dimension()

            def embed(self, texts: Sequence[str]) -> list[list[float]]:
                return model.encode(list(texts), normalize_embeddings=True).tolist()

        return _STEmbedding()  # type: ignore[return-value]
    return HashingEmbedding(settings.embedding_dim)


def build_vector_store(
    settings: Settings | None = None,
    embedding: EmbeddingProvider | None = None,
) -> LocalVectorStore | QdrantVectorStore:
    settings = settings or get_settings()
    embedding = embedding or build_embedding_provider(settings)
    if settings.vector_backend == "qdrant":
        try:
            return QdrantVectorStore(settings.qdrant_url, settings.qdrant_collection, embedding)
        except (ImportError, RuntimeError, OSError, ValueError) as exc:
            log_event(logger, "vector.qdrant_unavailable", level=logging.WARNING, error=str(exc))
    return LocalVectorStore(embedding.dimension)
