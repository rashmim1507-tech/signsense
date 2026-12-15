import numpy as np
import pytest

from signsense.sign_classifier import (
    KNNClassifier,
    Prediction,
    RuleBasedClassifier,
    SentenceBuilder,
    Stabilizer,
    load_classifier,
    normalize,
)


@pytest.mark.parametrize(
    "fingers, expected",
    [
        (dict(thumb=True, index=True, middle=True, ring=True, pinky=True), "HELLO"),
        (dict(index=True, middle=True, ring=True, pinky=True), "B"),
        (dict(thumb=True, index=True, pinky=True), "ILY"),
        (dict(thumb=True, pinky=True), "Y"),
        (dict(thumb=True, index=True), "L"),
        (dict(pinky=True), "I"),
        (dict(index=True), "D"),
        (dict(), "A"),
        (dict(index=True, middle=True, ring=True), "W"),
        (dict(index=True, middle=True, spread=True), "V"),
        (dict(index=True, middle=True), "U"),
    ],
)
def test_rules(hand, fingers, expected):
    assert RuleBasedClassifier().predict(hand(**fingers)).label == expected


def test_rule_o_vs_fist(hand):
    pts = hand()
    pts[8] = pts[12] = (-0.2, 1.05, 0.1)  # fingertips curve round to meet the thumb
    pts[4] = (-0.2, 1.0, 0.05)
    assert RuleBasedClassifier().predict(pts).label == "O"
    assert RuleBasedClassifier().predict(hand()).label == "A"


def test_rules_are_rotation_and_scale_invariant(hand):
    pts = hand(thumb=True, pinky=True)
    theta = np.deg2rad(40)
    rot = np.array([[np.cos(theta), -np.sin(theta), 0], [np.sin(theta), np.cos(theta), 0], [0, 0, 1]])
    moved = (pts @ rot.T) * 0.3 + np.array([0.5, 0.4, 0])
    assert RuleBasedClassifier().predict(moved).label == "Y"


def test_normalize_mirrors_left_hand(hand):
    pts = hand(thumb=True, index=True)
    right = normalize(pts, "Right").reshape(21, 3)
    left = normalize(pts * np.array([-1, 1, 1]), "Left").reshape(21, 3)
    np.testing.assert_allclose(right, left, atol=1e-6)


def test_knn_roundtrip(tmp_path, hand):
    shapes = {
        "L": dict(thumb=True, index=True),
        "Y": dict(thumb=True, pinky=True),
        "B": dict(index=True, middle=True, ring=True, pinky=True),
    }
    rng = np.random.default_rng(0)
    feats, labels = [], []
    for label, fingers in shapes.items():
        for _ in range(10):
            feats.append(normalize(hand(**fingers) + rng.normal(0, 0.02, (21, 3))))
            labels.append(label)
    clf = KNNClassifier(np.array(feats), np.array(labels), k=3)
    path = tmp_path / "knn.npz"
    clf.save(path)
    loaded = load_classifier(path)
    assert loaded.name == "knn"
    pred = loaded.predict(hand(thumb=True, pinky=True))
    assert pred.label == "Y" and pred.confidence > 0.9


def test_load_classifier_falls_back_to_rules(tmp_path):
    assert load_classifier(tmp_path / "missing.npz").name == "rules"


def test_stabilizer_requires_hold_and_no_repeat():
    s = Stabilizer(stable_frames=3, min_confidence=0.5)
    a = Prediction("A", 0.9)
    assert [s.update(a) for _ in range(3)] == [None, None, "A"]
    assert s.update(a) is None  # holding does not repeat
    for _ in range(3):
        s.update(None)  # hand leaves the frame
    assert [s.update(a) for _ in range(3)] == [None, None, "A"]


def test_stabilizer_ignores_low_confidence():
    s = Stabilizer(stable_frames=2, min_confidence=0.7)
    assert [s.update(Prediction("B", 0.5)) for _ in range(4)] == [None] * 4


def test_sentence_builder():
    sb = SentenceBuilder()
    for ch in "HI":
        sb.add(ch)
    sb.add("ILY")
    sb.add("Y")
    sb.backspace()
    sb.add("O")
    assert sb.text == "HI I LOVE YOU O"
    sb.clear()
    assert sb.text == ""
