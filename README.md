# Ask the Lecture

Ask the Lecture turns a lecture recording into a searchable, timestamped
knowledge base. It uses Whisper for transcription, overlapping 45-second
chunks, and a multilingual embedding model so questions can be asked in
Bengali or English.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>, upload a lecture, wait for indexing, and search.
The first run downloads the Whisper and embedding models.

## Configuration

- `WHISPER_MODEL` defaults to `small`; use `tiny` for lower memory use.
- `WHISPER_DEVICE` defaults to `cpu`.
- `WHISPER_COMPUTE_TYPE` defaults to `int8`.
- `EMBEDDING_MODEL` defaults to `intfloat/multilingual-e5-small`.
- `ASK_THE_LECTURE_DATA` sets the upload directory.
- `MAX_UPLOAD_BYTES` defaults to 2 GiB.

## Test

```bash
pytest -q
```