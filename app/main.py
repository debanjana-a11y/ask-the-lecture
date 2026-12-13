from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.core import (
    SearchResult,
    TranscriptChunk,
    TranscriptSegment,
    chunk_transcript,
    normalize_embeddings,
    search_chunks,
)


DATA_DIR = Path(os.getenv("ASK_THE_LECTURE_DATA", "data"))
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL",
    "intfloat/multilingual-e5-small",
)
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(2 * 1024**3)))

DATA_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class LectureJob:
    id: str
    filename: str
    status: str = "queued"
    progress: str = "Waiting to start"
    error: str | None = None
    video_path: Path | None = None
    chunks: list[TranscriptChunk] = field(default_factory=list)
    embeddings: np.ndarray | None = None


class SearchRequest(BaseModel):
    query: str


class ModelCache:
    def __init__(self) -> None:
        self._whisper: Any | None = None
        self._embeddings: Any | None = None
        self._lock = Lock()

    def whisper(self) -> Any:
        if self._whisper is None:
            with self._lock:
                if self._whisper is None:
                    from faster_whisper import WhisperModel

                    device = os.getenv("WHISPER_DEVICE", "cpu")
                    compute_type = os.getenv("WHISPER_COMPUTE_TYPE", "int8")
                    self._whisper = WhisperModel(
                        WHISPER_MODEL,
                        device=device,
                        compute_type=compute_type,
                    )
        return self._whisper

    def embeddings(self) -> Any:
        if self._embeddings is None:
            with self._lock:
                if self._embeddings is None:
                    from sentence_transformers import SentenceTransformer

                    self._embeddings = SentenceTransformer(EMBEDDING_MODEL)
        return self._embeddings


app = FastAPI(title="Ask the Lecture")
models = ModelCache()
jobs: dict[str, LectureJob] = {}
jobs_lock = Lock()


def _job_payload(job: LectureJob) -> dict[str, Any]:
    return {
        "id": job.id,
        "filename": job.filename,
        "status": job.status,
        "progress": job.progress,
        "error": job.error,
        "chunks": [asdict(chunk) for chunk in job.chunks],
    }


def _update_job(job: LectureJob, **changes: Any) -> None:
    with jobs_lock:
        for key, value in changes.items():
            setattr(job, key, value)


def _transcribe(job: LectureJob) -> None:
    try:
        _update_job(job, status="processing", progress="Transcribing lecture")
        segments, _ = models.whisper().transcribe(
            str(job.video_path),
            task="translate",
            word_timestamps=False,
            vad_filter=True,
        )
        transcript_segments = [
            TranscriptSegment(
                start=float(segment.start),
                end=float(segment.end),
                text=segment.text.strip(),
            )
            for segment in segments
            if segment.text.strip()
        ]
        if not transcript_segments:
            raise ValueError("No speech was detected in this lecture.")

        chunks = chunk_transcript(transcript_segments)
        _update_job(job, progress="Creating multilingual search index")
        passages = [f"passage: {chunk.text}" for chunk in chunks]
        embeddings = normalize_embeddings(
            np.asarray(models.embeddings().encode(passages), dtype=np.float32)
        )
        _update_job(
            job,
            status="ready",
            progress="Ready",
            chunks=chunks,
            embeddings=embeddings,
        )
    except Exception as exc:
        _update_job(
            job,
            status="error",
            progress="Processing failed",
            error=str(exc),
        )


@app.post("/api/lectures")
async def upload_lecture(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="A lecture file is required.")

    lecture_id = uuid4().hex
    suffix = Path(file.filename).suffix.lower() or ".mp4"
    video_path = DATA_DIR / f"{lecture_id}{suffix}"
    total_bytes = 0

    try:
        with video_path.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="The lecture exceeds the upload limit.",
                    )
                output.write(chunk)
    except Exception:
        video_path.unlink(missing_ok=True)
        raise

    job = LectureJob(
        id=lecture_id,
        filename=file.filename,
        video_path=video_path,
    )
    with jobs_lock:
        jobs[job.id] = job
    background_tasks.add_task(_transcribe, job)
    return {"id": job.id, "status": job.status}


@app.get("/api/lectures/{lecture_id}")
async def lecture_status(lecture_id: str) -> dict[str, Any]:
    job = _get_job(lecture_id)
    return _job_payload(job)


@app.get("/api/lectures/{lecture_id}/video")
async def lecture_video(lecture_id: str) -> FileResponse:
    job = _get_job(lecture_id)
    if job.video_path is None or not job.video_path.exists():
        raise HTTPException(status_code=404, detail="Lecture video not found.")
    return FileResponse(job.video_path)


@app.post("/api/lectures/{lecture_id}/search")
async def search_lecture(
    lecture_id: str,
    request: SearchRequest,
) -> dict[str, Any]:
    job = _get_job(lecture_id)
    query = request.query.strip()
    if not query:
        raise HTTPException(status_code=400, detail="Enter a question to search.")
    if job.status != "ready":
        raise HTTPException(
            status_code=409,
            detail="The lecture is not ready for search yet.",
        )
    if job.embeddings is None:
        raise HTTPException(status_code=500, detail="The search index is missing.")

    query_embedding = np.asarray(
        models.embeddings().encode([f"query: {query}"]),
        dtype=np.float32,
    )
    results = search_chunks(
        query_embedding[0],
        job.embeddings,
        job.chunks,
        limit=3,
    )
    return {"results": [_search_result_payload(result) for result in results]}


def _get_job(lecture_id: str) -> LectureJob:
    with jobs_lock:
        job = jobs.get(lecture_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Lecture not found.")
    return job


def _search_result_payload(result: SearchResult) -> dict[str, Any]:
    return {
        "start": result.start,
        "end": result.end,
        "text": result.text,
        "score": result.score,
    }


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))

