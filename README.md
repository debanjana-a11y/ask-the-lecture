# Ask the Lecture
<img width="1046" height="610" alt="Screenshot 2026-12-13 212736" src="https://github.com/user-attachments/assets/42b0c3b9-870d-4c3d-8a2f-b8231c3924af" />

Ask the Lecture turns a lecture recording into a searchable, timestamped knowledge base. It uses Whisper for transcription, overlapping 45-second chunks, and a multilingual embedding model so questions can be asked in any language.

## Run locally

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload
or if run in VM
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open <http://127.0.0.1:8000> or <http://VMIP:8000>, upload a lecture, wait for indexing, and search.
The first run downloads the Whisper and embedding models.

## Configuration

- `WHISPER_MODEL` defaults to `small`; use `tiny` for lower memory use.
- `WHISPER_DEVICE` defaults to `cpu`.
- `WHISPER_COMPUTE_TYPE` defaults to `int8`.
- `EMBEDDING_MODEL` defaults to `intfloat/multilingual-e5-small`.
- `ASK_THE_LECTURE_DATA` sets the upload directory.
- `MAX_UPLOAD_BYTES` defaults to 2 GiB.

## Steps

### 1. Upload Video

<img width="1912" height="960" alt="image" src="https://github.com/user-attachments/assets/3a73d1c3-731d-44ea-9139-4f5652641d21" />

### 2. Ask your question in any language

<img width="1635" height="877" alt="image" src="https://github.com/user-attachments/assets/dea08260-bf17-4f64-8003-79927a092392" />

### 3. Click to the results and find the exact moment
[Check the demo video out](https://youtu.be/7vC1bo1W6Ek)

## The Generated metadata
```
total 19604
-rw-rw-r-- 1 user user 19992438 Dec 13 20:31 224cba2974ce4901914e6cd93a6325e8.mp4
-rw-rw-r-- 1 user user    15141 Dec 13 20:42 224cba2974ce4901914e6cd93a6325e8.json
-rw-rw-r-- 1 user user    65149 Dec 13 20:42 224cba2974ce4901914e6cd93a6325e8.npz

{
   "id":"224cba2974ce4901914e6cd93a6325e8",
   "filename":"Hindi_English_Mix.mp4",
   "language":null,
   "status":"ready",
   "progress":"Ready",
   "error":null,
   "chunks":[
      {
         "start":0.66,
         "end":19.66,
         "text":"Let's get some insights from... Sir, you want to know the past, the present and the future of commerce in the country. You can't tell anyone better than you. I think whatever 30-35 years we have worked, there is a lot of things which we learned during the journey."
      },
      {
         "start":10.66,
         "end":26.66,
         "text":"I think whatever 30-35 years we have worked, there is a lot of things which we learned during the journey. And journey is... a lot of people believe India is the infinite market because of the 20% of the world's population."
      }
   ],
   "video_path": "data/224cba2974ce4901914e6cd93a6325e8.mp4"
}
```
