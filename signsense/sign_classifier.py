"""Sign recognition from 21 MediaPipe hand landmarks.

Two classifiers share one interface:

* RuleBasedClassifier - geometric rules for a subset of static ASL handshapes.
  Needs no training data, so the app works out of the box.
* KNNClassifier - k-nearest-neighbours over normalized landmarks, trained with
  scripts/collect_samples.py + scripts/train_knn.py. Use this for real accuracy.

Landmark indices: 0 wrist; thumb 1-4; index 5-8; middle 9-12; ring 13-16; pinky 17-20.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WRIST = 0
THUMB = (1, 2, 3, 4)
FINGERS = {  # name: (mcp, pip, dip, tip)
    "index": (5, 6, 7, 8),
    "middle": (9, 10, 11, 12),
    "ring": (13, 14, 15, 16),
    "pinky": (17, 18, 19, 20),
}

# Labels longer than one character are whole-word signs, not fingerspelled letters.
WORD_LABELS = {"HELLO": "HELLO", "ILY": "I LOVE YOU"}


@dataclass
class Prediction:
    label: str | None
    confidence: float


def _d(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.linalg.norm(a - b))


def palm_size(pts: np.ndarray) -> float:
    return max(_d(pts[WRIST], pts[9]), 1e-6)


def normalize(pts: np.ndarray, handedness: str = "Right") -> np.ndarray:
    """Translate to the wrist, scale by palm size and mirror left hands -> (63,)."""
    pts = np.asarray(pts, dtype=np.float32)[:, :3].copy()
    pts -= pts[WRIST]
    pts /= palm_size(pts)
    if handedness.lower().startswith("left"):
        pts[:, 0] *= -1
    return pts.reshape(-1)


def finger_states(pts: np.ndarray) -> dict[str, bool]:
    """Which fingers are extended. Distance-based, so it is rotation-invariant."""
    pts = np.asarray(pts, dtype=np.float32)[:, :3]
    palm = palm_size(pts)
    states = {}
    for name, (_mcp, pip, _dip, tip) in FINGERS.items():
        states[name] = _d(pts[WRIST], pts[tip]) > 1.15 * _d(pts[WRIST], pts[pip])
    thumb_tip, thumb_ip = pts[THUMB[3]], pts[THUMB[2]]
    states["thumb"] = (
        _d(thumb_tip, pts[5]) / palm > 0.55 and _d(thumb_tip, pts[17]) > _d(thumb_ip, pts[17])
    )
    return states


class RuleBasedClassifier:
    name = "rules"
    labels = ["A", "B", "D", "F", "I", "L", "O", "U", "V", "W", "Y", "HELLO", "ILY"]

    def predict(self, pts: np.ndarray, handedness: str = "Right") -> Prediction:
        pts = np.asarray(pts, dtype=np.float32)[:, :3]
        palm = palm_size(pts)
        s = finger_states(pts)
        t, i, m, r, p = s["thumb"], s["index"], s["middle"], s["ring"], s["pinky"]
        thumb_tip = pts[4]
        touch = lambda tip: _d(pts[tip], thumb_tip) / palm < 0.3  # noqa: E731

        # O: fingertips meet the thumb in a ring; a fist (A) has them pressed into the palm.
        if touch(8) and touch(12) and not (i or m or r or p) and _d(pts[WRIST], pts[8]) / palm > 0.9:
            return Prediction("O", 0.75)
        if touch(8) and not i and m and r and p:
            return Prediction("F", 0.8)
        pattern = (t, i, m, r, p)
        table = {
            (True, True, True, True, True): "HELLO",
            (False, True, True, True, True): "B",
            (True, True, False, False, True): "ILY",
            (True, False, False, False, True): "Y",
            (True, True, False, False, False): "L",
            (False, False, False, False, True): "I",
            (False, True, False, False, False): "D",
            (False, False, False, False, False): "A",
        }
        if pattern in table:
            return Prediction(table[pattern], 0.8)
        if i and m and r and not p:
            return Prediction("W", 0.8)
        if i and m and not r and not p:
            spread = _d(pts[8], pts[12]) / palm
            return Prediction("V" if spread > 0.35 else "U", 0.75)
        if not (i or m or r or p):  # thumb out, rest curled: A with thumb at the side
            return Prediction("A", 0.65)
        return Prediction(None, 0.0)


class KNNClassifier:
    name = "knn"

    def __init__(self, features: np.ndarray, labels: np.ndarray, k: int = 5):
        self.features = np.asarray(features, dtype=np.float32)
        self.labels_arr = np.asarray(labels)
        self.k = min(k, len(self.features))
        self.labels = sorted(set(self.labels_arr.tolist()))

    @classmethod
    def load(cls, path: Path) -> KNNClassifier:
        data = np.load(path, allow_pickle=False)
        return cls(data["features"], data["labels"], int(data["k"]) if "k" in data else 5)

    def save(self, path: Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, features=self.features, labels=self.labels_arr, k=self.k)

    def predict(self, pts: np.ndarray, handedness: str = "Right") -> Prediction:
        x = normalize(pts, handedness)
        dists = np.linalg.norm(self.features - x, axis=1)
        idx = np.argsort(dists)[: self.k]
        votes: Counter[str] = Counter()
        for j in idx:
            votes[str(self.labels_arr[j])] += 1.0 / (dists[j] + 1e-3)
        label, weight = votes.most_common(1)[0]
        return Prediction(label, float(weight / sum(votes.values())))


def load_classifier(knn_path: Path | None = None):
    if knn_path and Path(knn_path).is_file():
        return KNNClassifier.load(knn_path)
    return RuleBasedClassifier()


class Stabilizer:
    """Only commit a sign once it has been held steadily for N frames.

    The same sign is not committed again until the hand changes shape or
    leaves the frame, so holding a letter does not spam it.
    """

    def __init__(self, stable_frames: int = 6, min_confidence: float = 0.6):
        self.stable_frames = stable_frames
        self.min_confidence = min_confidence
        self.history: deque[str | None] = deque(maxlen=stable_frames)
        self.last_committed: str | None = None

    def update(self, pred: Prediction | None) -> str | None:
        label = pred.label if pred and pred.confidence >= self.min_confidence else None
        self.history.append(label)
        if label is None:
            if self.history.count(None) == len(self.history):
                self.last_committed = None  # hand gone: allow repeating a letter
            return None
        if len(self.history) == self.stable_frames and self.history.count(label) == self.stable_frames:
            if label != self.last_committed:
                self.last_committed = label
                return label
        return None


class SentenceBuilder:
    """Turns committed signs into text: letters build words, word-signs add words."""

    def __init__(self):
        self.words: list[str] = []
        self.current = ""

    def add(self, label: str) -> None:
        if label in WORD_LABELS:
            self.space()
            self.words.append(WORD_LABELS[label])
        elif len(label) == 1:
            self.current += label
        else:
            self.space()
            self.words.append(label.replace("_", " "))

    def space(self) -> None:
        if self.current:
            self.words.append(self.current)
            self.current = ""

    def backspace(self) -> None:
        if self.current:
            self.current = self.current[:-1]
        elif self.words:
            self.words.pop()

    def clear(self) -> None:
        self.words, self.current = [], ""

    @property
    def text(self) -> str:
        return " ".join(self.words + ([self.current] if self.current else []))
