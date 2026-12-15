"""MediaPipe hand landmark detection (Tasks API).

Heavy imports (mediapipe, cv2) happen lazily so the rest of the app and the
tests run without them installed.
"""

from __future__ import annotations

import base64
import logging
import threading
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)


@dataclass
class HandResult:
    landmarks: np.ndarray  # shape (21, 3): normalized x, y and relative z
    handedness: str  # "Left" or "Right"
    score: float

    def to_dict(self) -> dict:
        return {
            "landmarks": self.landmarks.round(4).tolist(),
            "handedness": self.handedness,
            "score": round(self.score, 3),
        }


def ensure_model(path: Path) -> Path:
    """Download the hand landmarker model on first use."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        log.info("Downloading MediaPipe hand model to %s", path)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(path)
    return path


def decode_image(data: str | bytes) -> np.ndarray:
    """Decode a base64 (optionally data-URL) JPEG/PNG into an RGB array."""
    import cv2

    if isinstance(data, str):
        if data.startswith("data:"):
            data = data.split(",", 1)[1]
        data = base64.b64decode(data)
    buf = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("Could not decode image")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


class HandTracker:
    def __init__(self, model_path: Path, num_hands: int = 1, min_confidence: float = 0.5):
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(ensure_model(model_path))),
            running_mode=vision.RunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=min_confidence,
            min_hand_presence_confidence=min_confidence,
            min_tracking_confidence=min_confidence,
        )
        self._mp = mp
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._lock = threading.Lock()  # the landmarker is not thread-safe

    def process(self, rgb: np.ndarray) -> list[HandResult]:
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        with self._lock:
            result = self._landmarker.detect(image)
        hands: list[HandResult] = []
        for i, lms in enumerate(result.hand_landmarks):
            pts = np.array([[p.x, p.y, p.z] for p in lms], dtype=np.float32)
            cat = result.handedness[i][0] if result.handedness else None
            hands.append(
                HandResult(pts, cat.category_name if cat else "Right", float(cat.score) if cat else 1.0)
            )
        return hands

    def close(self) -> None:
        self._landmarker.close()
