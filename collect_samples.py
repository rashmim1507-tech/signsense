"""Record labelled hand-landmark samples from your webcam for the k-NN classifier.

Usage:  python scripts/collect_samples.py --out data/samples.csv
Hold a sign, then press its letter key (a-z) to record ~30 frames of it.
Press 1 for HELLO, 2 for ILY (I love you), q to quit.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2  # noqa: E402

from signsense.config import settings  # noqa: E402
from signsense.hand_tracker import HandTracker  # noqa: E402
from signsense.sign_classifier import normalize  # noqa: E402

SPECIAL = {"1": "HELLO", "2": "ILY"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/samples.csv")
    parser.add_argument("--frames", type=int, default=30, help="frames recorded per key press")
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tracker = HandTracker(settings.hand_model_path)
    cap = cv2.VideoCapture(args.camera)
    recording, remaining, count = None, 0, 0

    with out.open("a", newline="") as f:
        writer = csv.writer(f)
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            hands = tracker.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            h, w = frame.shape[:2]
            for hand in hands:
                for x, y, _ in hand.landmarks:
                    cv2.circle(frame, (int(x * w), int(y * h)), 3, (0, 255, 0), -1)
            if recording and hands:
                writer.writerow([recording, *normalize(hands[0].landmarks, hands[0].handedness).round(5)])
                remaining -= 1
                count += 1
                if remaining <= 0:
                    recording = None
            status = f"REC {recording} ({remaining})" if recording else "press a-z / 1 / 2 to record, q to quit"
            shown = cv2.flip(frame, 1)
            cv2.putText(shown, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
            cv2.putText(shown, f"samples: {count}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
            cv2.imshow("SignSense - collect samples", shown)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            ch = chr(key) if key < 128 else ""
            if ch.isalpha() or ch in SPECIAL:
                recording, remaining = SPECIAL.get(ch, ch.upper()), args.frames

    cap.release()
    cv2.destroyAllWindows()
    tracker.close()
    print(f"Saved {count} samples to {out}")


if __name__ == "__main__":
    main()
