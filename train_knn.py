"""Train the k-NN sign classifier from samples recorded by collect_samples.py.

Usage:  python scripts/train_knn.py --data data/samples.csv
Writes models/signs_knn.npz, which the server picks up automatically on start.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np  # noqa: E402

from signsense.config import settings  # noqa: E402
from signsense.sign_classifier import KNNClassifier  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/samples.csv")
    parser.add_argument("--out", default=str(settings.knn_model_path))
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--test-split", type=float, default=0.2)
    args = parser.parse_args()

    rows = np.genfromtxt(args.data, delimiter=",", dtype=str)
    labels, features = rows[:, 0], rows[:, 1:].astype(np.float32)
    print("Samples per sign:", dict(sorted(Counter(labels.tolist()).items())))

    rng = np.random.default_rng(0)
    idx = rng.permutation(len(labels))
    n_test = int(len(idx) * args.test_split)
    test, train = idx[:n_test], idx[n_test:]
    clf = KNNClassifier(features[train], labels[train], k=args.k)
    if n_test:
        # Features are already normalized, so compare directly against the training set.
        correct = 0
        for j in test:
            d = np.linalg.norm(clf.features - features[j], axis=1)
            nearest = clf.labels_arr[np.argsort(d)[: clf.k]]
            correct += Counter(nearest.tolist()).most_common(1)[0][0] == labels[j]
        print(f"Hold-out accuracy: {correct / n_test:.1%} on {n_test} samples")

    KNNClassifier(features, labels, k=args.k).save(Path(args.out))
    print(f"Saved model to {args.out}")


if __name__ == "__main__":
    main()
