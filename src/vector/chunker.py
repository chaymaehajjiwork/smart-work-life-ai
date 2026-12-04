"""Structure-aware chunking. The chunker refuses any document that bypassed PII scrubbing."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

from pydantic import Field

from src.domain import StrictModel
from src.governance.pii_scrubber import PIIGate, ScrubResult

_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")


class ScrubbedDocument(StrictModel):
    """Type-level proof that source text was scrubbed before chunking/indexing."""

    doc_id: str = Field(min_length=1, max_length=256)
    text: str
    source: str
    scrub_result: ScrubResult
    safe: bool


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    token_count: int
    metadata: dict[str, str]


class RecursiveChunker:
    """Paragraph -> sentence -> token-window recursive splitting with overlap."""

    def __init__(self, chunk_size: int = 180, overlap: int = 30) -> None:
        if chunk_size <= overlap or overlap < 0:
            raise ValueError("chunk_size must be greater than overlap")
        self.chunk_size = chunk_size
        self.overlap = overlap
        self._gate = PIIGate()

    @staticmethod
    def tokenize(text: str) -> list[str]:
        return _TOKEN_RE.findall(text)

    def chunk(self, document: ScrubbedDocument) -> list[Chunk]:
        self._gate.assert_clean(document.scrub_result)
        if not document.safe:
            raise ValueError("document failed PII verification")
        sentences: list[str] = []
        for paragraph in re.split(r"\n{2,}", document.text.strip()):
            sentences.extend(part.strip() for part in _SENTENCE_RE.split(paragraph) if part.strip())

        windows: list[list[str]] = []
        buffer: list[str] = []
        for sentence in sentences:
            tokens = self.tokenize(sentence)
            if not tokens:
                continue
            if len(tokens) > self.chunk_size:
                if buffer:
                    windows.append(buffer)
                    buffer = []
                windows.extend(self._window_split(tokens))
                continue
            if len(buffer) + len(tokens) > self.chunk_size:
                windows.append(buffer)
                buffer = tokens[-self.overlap :] if self.overlap else []
            buffer.extend(tokens)
        if buffer:
            windows.append(buffer)

        chunks: list[Chunk] = []
        for index, tokens in enumerate(windows):
            text = " ".join(tokens)
            if not text.strip():
                continue
            chunk_id = hashlib.sha256(
                f"{document.doc_id}:{index}:{text}".encode("utf-8")
            ).hexdigest()[:20]
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    doc_id=document.doc_id,
                    text=text,
                    token_count=len(tokens),
                    metadata={
                        "doc_id": document.doc_id,
                        "source": document.source,
                        "chunk_index": str(index),
                        "scrubber_version": document.scrub_result.scrubber_version,
                        "content_sha256": document.scrub_result.original_sha256,
                        "pii_scrubbed": "true",
                    },
                )
            )
        return chunks

    def _window_split(self, tokens: list[str]) -> list[list[str]]:
        step = self.chunk_size - self.overlap
        return [tokens[start : start + self.chunk_size] for start in range(0, len(tokens), step)]
