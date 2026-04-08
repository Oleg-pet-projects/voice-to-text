from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from faster_whisper import WhisperModel
import tempfile
import os
from contextlib import asynccontextmanager

model = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    print("🚀 Загружаю модель...")
    model = WhisperModel(
        "h2oai/faster-whisper-large-v3-turbo",
        device="cpu",
        compute_type="int8"
    )
    print("✅ Модель загружена!")
    yield

app = FastAPI(
    title="Мой Whisper CPU",
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/v1/audio/transcriptions")
async def transcribe(
    file: UploadFile = File(...),
    language: str = Form("ru")
):
    suffix = os.path.splitext(file.filename or "recording.webm")[1] or ".webm"
    
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        segments, info = model.transcribe(
            tmp_path,
            language=language if language else None,
            beam_size=5,
            vad_filter=True,
            word_timestamps=False
        )
        text = " ".join(segment.text.strip() for segment in segments).strip()
        return {"text": text}
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
