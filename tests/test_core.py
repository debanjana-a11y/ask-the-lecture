import numpy as np
import pytest

from app.core import (
    TranscriptChunk,
    TranscriptSegment,
    chunk_transcript,
    search_chunks,
)


def test_chunks_overlap_and_remain_within_target() -> None:
    segments = [
        TranscriptSegment(start=float(index * 10), end=float(index * 10 + 9), text=f"part {index}")
        for index in range(7)
    ]

    chunks = chunk_transcript(segments, target_seconds=30, overlap_seconds=5)

    assert len(chunks) == 3
    assert chunks[0].start == 0
    assert chunks[0].end == 39
    assert chunks[1].start == 25
    assert chunks[1].end == 59
    assert chunks[2].start == 50
    assert chunks[2].end == 69
    assert "part 2" in chunks[0].text
    assert "part 2" in chunks[1].text


def test_search_returns_three_best_chunks() -> None:
    chunks = [
        TranscriptChunk(0, 5, "first"),
        TranscriptChunk(5, 10, "second"),
        TranscriptChunk(10, 15, "third"),
        TranscriptChunk(15, 20, "fourth"),
    ]
    embeddings = np.array(
        [
            [1.0, 0.0],
            [0.9, 0.1],
            [0.0, 1.0],
            [0.1, 0.9],
        ],
        dtype=np.float32,
    )

    results = search_chunks(
        np.array([1.0, 0.0], dtype=np.float32),
        embeddings,
        chunks,
        limit=3,
    )

    assert [result.text for result in results] == ["first", "second", "third"]
    assert results[0].score >= results[1].score >= results[2].score


def test_chunk_target_must_exceed_overlap() -> None:
    with pytest.raises(ValueError):
        chunk_transcript([], target_seconds=5, overlap_seconds=5)

