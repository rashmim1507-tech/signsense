"""Runtime configuration, read from environment variables (or a .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path) -> None:
    """Minimal .env loader so we don't need an extra dependency."""
    if not path.is_file():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv(ROOT / ".env")


def _bool(name: str, default: bool) -> bool:
    return os.getenv(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    # Whisper speech-to-text
    whisper_model: str = field(default_factory=lambda: os.getenv("WHISPER_MODEL", "base.en"))
    whisper_device: str | None = field(default_factory=lambda: os.getenv("WHISPER_DEVICE") or None)

    # MediaPipe hand landmarker
    hand_model_path: Path = field(
        default_factory=lambda: Path(os.getenv("HAND_MODEL_PATH", ROOT / "models" / "hand_landmarker.task"))
    )
    knn_model_path: Path = field(
        default_factory=lambda: Path(os.getenv("KNN_MODEL_PATH", ROOT / "models" / "signs_knn.npz"))
    )

    # Optional LLM translation layer (vLLM's OpenAI-compatible server).
    # Off by default: the rule-based dictionary is what made the live demo reliable.
    use_llm: bool = field(default_factory=lambda: _bool("USE_LLM", False))
    llm_base_url: str = field(default_factory=lambda: os.getenv("LLM_BASE_URL", "http://localhost:8001/v1"))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "Qwen/Qwen2.5-1.5B-Instruct"))
    llm_timeout: float = field(default_factory=lambda: float(os.getenv("LLM_TIMEOUT", "4")))

    # Sign recognition smoothing
    stable_frames: int = field(default_factory=lambda: int(os.getenv("STABLE_FRAMES", "6")))
    min_confidence: float = field(default_factory=lambda: float(os.getenv("MIN_CONFIDENCE", "0.6")))


settings = Settings()
