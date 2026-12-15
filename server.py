"""FastAPI + WebSocket backend.

* WS  /ws/sign             webcam frames in -> hand landmarks, live sign and sentence out
* POST /api/speech-to-sign audio upload -> Whisper transcript -> ASL gloss + sign cards
* POST /api/text-to-sign   typed text -> ASL gloss + sign cards
* GET  /api/health         models, GPU and engine status

Run:  uvicorn signsense.server:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import os
import tempfile
import threading
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .config import ROOT, settings
from .gloss_dictionary import display_gloss, english_to_gloss, render_tokens
from .sign_classifier import SentenceBuilder, Stabilizer, load_classifier

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("signsense")

STATIC_DIR = ROOT / "static"


class Models:
    """Lazily-created singletons, so startup is fast and unused models never load."""

    def __init__(self):
        self._lock = threading.Lock()
        self._tracker = None
        self._speech = None
        self._llm = None
        self.classifier = load_classifier(settings.knn_model_path)

    @property
    def tracker(self):
        with self._lock:
            if self._tracker is None:
                from .hand_tracker import HandTracker

                self._tracker = HandTracker(settings.hand_model_path)
            return self._tracker

    @property
    def speech(self):
        with self._lock:
            if self._speech is None:
                from .speech import SpeechRecognizer

                self._speech = SpeechRecognizer(settings.whisper_model, settings.whisper_device)
            return self._speech

    @property
    def llm(self):
        if not settings.use_llm:
            return None
        with self._lock:
            if self._llm is None:
                from .llm_translator import LLMTranslator

                self._llm = LLMTranslator(settings.llm_base_url, settings.llm_model, settings.llm_timeout)
            return self._llm

    def close(self):
        if self._tracker is not None:
            self._tracker.close()
        if self._speech is not None:
            self._speech.close()


models: Models | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global models
    models = Models()
    log.info("Sign classifier: %s | LLM layer: %s", models.classifier.name, "on" if settings.use_llm else "off")
    yield
    models.close()  # free GPU memory so no orphaned allocations survive a reload


app = FastAPI(title="SignSense", version=__version__, lifespan=lifespan)
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


class TextIn(BaseModel):
    text: str = Field(min_length=1, max_length=500)


def translate(text: str) -> dict:
    llm = models.llm if models else None
    if llm is not None:
        gloss, engine = llm.translate(text)
    else:
        gloss, engine = english_to_gloss(text), "dictionary"
    return {"text": text, "gloss": display_gloss(gloss), "tokens": render_tokens(gloss), "engine": engine}


@app.get("/")
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/health")
def health():
    from .speech import gpu_info

    return {
        "status": "ok",
        "version": __version__,
        "classifier": models.classifier.name if models else None,
        "signs": getattr(models.classifier, "labels", []) if models else [],
        "translation_engine": "llm+dictionary-fallback" if settings.use_llm else "dictionary",
        "whisper_model": settings.whisper_model,
        "gpu": gpu_info(),
    }


@app.post("/api/text-to-sign")
def text_to_sign(body: TextIn):
    return translate(body.text)


@app.post("/api/speech-to-sign")
async def speech_to_sign(audio: UploadFile = File(...)):
    suffix = Path(audio.filename or "audio.webm").suffix or ".webm"
    data = await audio.read()
    if not data:
        raise HTTPException(400, "Empty audio upload")
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as f:
        f.write(data)
        path = f.name
    try:
        text = await run_in_threadpool(lambda: models.speech.transcribe(path))
    except Exception as exc:  # noqa: BLE001
        log.exception("Transcription failed")
        raise HTTPException(500, f"Transcription failed: {exc}") from exc
    finally:
        os.unlink(path)
    if not text:
        return {"text": "", "gloss": "", "tokens": [], "engine": "none"}
    return await run_in_threadpool(translate, text)


def _recognize(frame: str):
    from .hand_tracker import decode_image

    hands = models.tracker.process(decode_image(frame))
    pred = models.classifier.predict(hands[0].landmarks, hands[0].handedness) if hands else None
    return hands, pred


@app.websocket("/ws/sign")
async def sign_socket(ws: WebSocket):
    """Client sends {"frame": "<base64 jpeg>"} or {"action": "space"|"backspace"|"clear"}.

    The client waits for each reply before sending the next frame, which gives
    natural backpressure: a slow GPU lowers the frame rate instead of queueing.
    """
    await ws.accept()
    stabilizer = Stabilizer(settings.stable_frames, settings.min_confidence)
    sentence = SentenceBuilder()
    try:
        while True:
            msg = await ws.receive_json()
            action = msg.get("action")
            if action in {"space", "backspace", "clear"}:
                getattr(sentence, action)()
                await ws.send_json({"type": "sentence", "sentence": sentence.text})
                continue
            if "frame" not in msg:
                continue
            try:
                hands, pred = await run_in_threadpool(_recognize, msg["frame"])
            except Exception as exc:  # noqa: BLE001 - one bad frame shouldn't kill the session
                await ws.send_json({"type": "error", "error": str(exc)})
                continue
            committed = stabilizer.update(pred)
            if committed:
                sentence.add(committed)
            await ws.send_json(
                {
                    "type": "frame",
                    "hands": [h.to_dict() for h in hands],
                    "label": pred.label if pred else None,
                    "confidence": round(pred.confidence, 3) if pred else 0.0,
                    "committed": committed,
                    "sentence": sentence.text,
                }
            )
    except WebSocketDisconnect:
        pass
