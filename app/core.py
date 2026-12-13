from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class TranscriptChunk:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class SearchResult:
    start: float
    end: float
    text: str
    score: float


def chunk_transcript(
    segments: Iterable[TranscriptSegment],
    *,
    target_seconds: float = 45.0,
    overlap_seconds: float = 5.0,
) -> list[TranscriptChunk]:
    if target_seconds <= overlap_seconds:
        raise ValueError("target_seconds must be greater than overlap_seconds")

    ordered = sorted(
        (s for s in segments if s.text.strip()),
        key=lambda s: s.start,
    )
    if not ordered:
        return []

    chunks: list[TranscriptChunk] = []
    n = len(ordered)
    start_idx = 0
    cursor = ordered[0].start

    while start_idx < n:
        # Skip segments that ended before the current window
        while start_idx < n and ordered[start_idx].end <= cursor:
            start_idx += 1
        if start_idx >= n:
            break

        # If there was a long silent gap, jump cursor to the next available segment
        if ordered[start_idx].start > cursor:
            cursor = ordered[start_idx].start

        window_end = cursor + target_seconds
        current = []
        idx = start_idx
        while idx < n and ordered[idx].start < window_end:
            current.append(ordered[idx])
            idx += 1

        chunk = _make_chunk(current)
        chunks.append(chunk)

        if chunk.end >= ordered[-1].end:
            break

        cursor += target_seconds - overlap_seconds

    return chunks


def _make_chunk(segments: Sequence[TranscriptSegment]) -> TranscriptChunk:
    return TranscriptChunk(
        start=segments[0].start,
        end=segments[-1].end,
        text=" ".join(segment.text.strip() for segment in segments),
    )


def normalize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    matrix = np.asarray(embeddings, dtype=np.float32)
    if matrix.ndim != 2:
        raise ValueError("embeddings must be a two-dimensional array")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return np.divide(
        matrix,
        norms,
        out=np.zeros_like(matrix),
        where=norms != 0,
    )


def search_chunks(
    query_embedding: np.ndarray,
    chunk_embeddings: np.ndarray,
    chunks: Sequence[TranscriptChunk],
    *,
    limit: int = 3,
) -> list[SearchResult]:
    """Return the highest-scoring chunks using cosine similarity."""
    if len(chunks) != chunk_embeddings.shape[0]:
        raise ValueError("chunk_embeddings must match the number of chunks")
    if limit < 1:
        raise ValueError("limit must be at least one")

    query = normalize_embeddings(query_embedding.reshape(1, -1))[0]
    indexed = normalize_embeddings(chunk_embeddings)
    scores = indexed @ query
    ranked = np.argsort(-scores, kind="stable")[:limit]

    return [
        SearchResult(
            start=chunks[index].start,
            end=chunks[index].end,
            text=chunks[index].text,
            score=float(scores[index]),
        )
        for index in ranked
    ]

