from __future__ import annotations

import json
import os
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path
from threading import Lock
from typing import Any
from uuid import uuid4

import numpy as np
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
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
CPU_THREADS = int(os.getenv("WHISPER_CPU_THREADS", "3"))

DATA_DIR.mkdir(parents=True, exist_ok=True)


@dataclass
class LectureJob:
    id: str
    filename: str
    language: str | None = None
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
                        cpu_threads=CPU_THREADS,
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
        "language": job.language,
        "status": job.status,
        "progress": job.progress,
        "error": job.error,
        "chunks": [asdict(chunk) for chunk in job.chunks],
    }


def _save_job(job: LectureJob) -> None:
    """Persist lecture metadata, transcript chunks, and vectors to disk."""
    meta_path = DATA_DIR / f"{job.id}.json"
    payload = _job_payload(job)
    payload["video_path"] = str(job.video_path) if job.video_path else None
    meta_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    if job.embeddings is not None:
        np.savez_compressed(DATA_DIR / f"{job.id}.npz", embeddings=job.embeddings)


def _load_existing_jobs() -> None:
    """Reload previously processed lectures from disk on startup."""
    for meta_path in sorted(
        DATA_DIR.glob("*.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    ):
        try:
            data = json.loads(meta_path.read_text(encoding="utf-8"))
            npz_path = DATA_DIR / f"{data['id']}.npz"
            embeddings = None
            if npz_path.exists():
                with np.load(npz_path) as npz:
                    embeddings = npz["embeddings"]

            job = LectureJob(
                id=data["id"],
                filename=data["filename"],
                language=data.get("language"),
                status=data["status"],
                progress=data["progress"],
                error=data.get("error"),
                video_path=Path(data["video_path"]) if data.get("video_path") else None,
                chunks=[TranscriptChunk(**c) for c in data.get("chunks", [])],
                embeddings=embeddings,
            )
            if job.status in {"queued", "processing"}:
                job.status = "error"
                job.progress = "Interrupted by server restart"
                job.error = "Server restarted before processing completed."
                _save_job(job)

            jobs[job.id] = job
        except Exception:
            continue


_load_existing_jobs()


def _update_job(job: LectureJob, *, persist: bool = False, **changes: Any) -> None:
    with jobs_lock:
        for key, value in changes.items():
            setattr(job, key, value)
        if persist:
            _save_job(job)


def _extract_audio(video_path: Path, wav_path: Path) -> Path:
    """Extract lightweight 16kHz mono WAV for faster CPU transcription."""
    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-acodec",
        "pcm_s16le",
        "-ar",
        "16000",
        "-ac",
        "1",
        str(wav_path),
    ]
    try:
        subprocess.run(
            cmd,
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return wav_path
    except Exception:
        return video_path


def _transcribe(job: LectureJob) -> None:
    wav_path = DATA_DIR / f"{job.id}.wav"
    try:
        _update_job(job, persist=True, status="processing", progress="Extracting audio")
        audio_input = _extract_audio(job.video_path, wav_path)

        _update_job(job, progress="Transcribing lecture")
        transcribe_kwargs: dict[str, Any] = {
            "task": "translate",
            "beam_size": 1,
            "word_timestamps": False,
            "vad_filter": True,
        }
        if job.language and job.language != "auto":
            transcribe_kwargs["language"] = job.language

        segments, _ = models.whisper().transcribe(
            str(audio_input),
            **transcribe_kwargs,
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

        chunks = chunk_transcript(
            transcript_segments,
            target_seconds=15.0,
            overlap_seconds=3.0,
        )
        _update_job(job, progress="Creating multilingual search index")
        passages = [f"passage: {chunk.text}" for chunk in chunks]
        embeddings = normalize_embeddings(
            np.asarray(models.embeddings().encode(passages), dtype=np.float32)
        )
        _update_job(
            job,
            persist=True,
            status="ready",
            progress="Ready",
            chunks=chunks,
            embeddings=embeddings,
        )
    except Exception as exc:
        _update_job(
            job,
            persist=True,
            status="error",
            progress="Processing failed",
            error=str(exc),
        )
    finally:
        wav_path.unlink(missing_ok=True)


@app.get("/api/lectures")
async def list_lectures() -> dict[str, Any]:
    """List all saved lectures so the UI can restore them across restarts."""
    with jobs_lock:
        items = [
            {
                "id": job.id,
                "filename": job.filename,
                "language": job.language,
                "status": job.status,
                "progress": job.progress,
            }
            for job in jobs.values()
        ]
    return {"lectures": items}


@app.post("/api/lectures")
async def upload_lecture(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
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

    clean_lang = language.strip().lower() if language and language.strip() else None
    job = LectureJob(
        id=lecture_id,
        filename=file.filename,
        language=clean_lang,
        video_path=video_path,
    )
    with jobs_lock:
        jobs[job.id] = job
        _save_job(job)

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
        min_percent=30,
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
        "match_percent": result.match_percent,
    }

@app.post("/api/lectures")
async def upload_lecture(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    language: str | None = Form(default=None),
) -> dict[str, Any]:
    if not file.filename:
        raise HTTPException(status_code=400, detail="A lecture file is required.")

    lecture_id = uuid4().hex
    suffix = Path(file.filename).suffix.lower() or ".mp4"
    video_path = DATA_DIR / f"{lecture_id}{suffix}"
    total_bytes = 0
    hasher = hashlib.sha256()

    try:
        with video_path.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail="The lecture exceeds the upload limit.",
                    )
                hasher.update(chunk)
                output.write(chunk)
    except Exception:
        video_path.unlink(missing_ok=True)
        raise

    file_hash = hasher.hexdigest()

    # Reuse existing indexed lecture if the exact same video was already processed
    with jobs_lock:
        for existing in jobs.values():
            if existing.file_hash == file_hash and existing.status == "ready":
                video_path.unlink(missing_ok=True)
                return {"id": existing.id, "status": existing.status}

    clean_lang = language.strip().lower() if language and language.strip() else None
    job = LectureJob(
        id=lecture_id,
        filename=file.filename,
        language=clean_lang,
        file_hash=file_hash,
        video_path=video_path,
    )
    with jobs_lock:
        jobs[job.id] = job
        _save_job(job)

    background_tasks.add_task(_transcribe, job)
    return {"id": job.id, "status": job.status}


app.mount("/", StaticFiles(directory=Path(__file__).parent / "static", html=True))
