"""Speech-to-text with OpenAI Whisper on PyTorch.

On AMD GPUs, install the ROCm build of PyTorch: ROCm devices are exposed
through the torch.cuda API, so device="cuda" uses the AMD GPU.
Decoding browser audio (webm/ogg) requires ffmpeg on the PATH.
"""

from __future__ import annotations

import logging
import threading

log = logging.getLogger(__name__)


class SpeechRecognizer:
    def __init__(self, model_name: str = "base.en", device: str | None = None):
        import torch
        import whisper

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        log.info("Loading Whisper '%s' on %s", model_name, self.device)
        self.model = whisper.load_model(model_name, device=self.device)
        self._lock = threading.Lock()

    def transcribe(self, audio_path: str) -> str:
        with self._lock:
            result = self.model.transcribe(audio_path, fp16=self.device == "cuda", language="en")
        return result["text"].strip()

    def close(self) -> None:
        """Release GPU memory (avoids leaks when reloading during development)."""
        import gc

        import torch

        del self.model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def gpu_info() -> dict:
    try:
        import torch
    except ImportError:
        return {"available": False, "backend": None}
    if not torch.cuda.is_available():
        return {"available": False, "backend": "cpu"}
    backend = "rocm" if getattr(torch.version, "hip", None) else "cuda"
    free, total = torch.cuda.mem_get_info()
    return {
        "available": True,
        "backend": backend,
        "device": torch.cuda.get_device_name(0),
        "memory_free_gb": round(free / 1e9, 2),
        "memory_total_gb": round(total / 1e9, 2),
    }
