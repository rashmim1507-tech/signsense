import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MCP_X = {"index": -0.3, "middle": -0.1, "ring": 0.1, "pinky": 0.3}
BASE = {"index": 5, "middle": 9, "ring": 13, "pinky": 17}


def make_hand(thumb=False, index=False, middle=False, ring=False, pinky=False, spread=False):
    """Build a synthetic 21-point hand with the given fingers extended."""
    pts = np.zeros((21, 3), dtype=np.float32)
    pts[1] = (-0.4, 0.2, 0)
    pts[2] = (-0.6, 0.45, 0)
    if thumb:
        pts[3], pts[4] = (-0.75, 0.7, 0), (-0.95, 0.95, 0)
    else:
        pts[3], pts[4] = (-0.5, 0.65, 0), (-0.15, 0.7, 0)
    states = {"index": index, "middle": middle, "ring": ring, "pinky": pinky}
    for name, ext in states.items():
        b, x = BASE[name], MCP_X[name]
        dx = {"index": -0.25, "middle": 0.25}.get(name, 0) if spread else 0
        pts[b] = (x, 1.0, 0)
        if ext:
            pts[b + 1], pts[b + 2], pts[b + 3] = (x + dx * 0.4, 1.4, 0), (x + dx * 0.7, 1.65, 0), (x + dx, 1.9, 0)
        else:
            pts[b + 1], pts[b + 2], pts[b + 3] = (x, 1.3, 0.1), (x, 1.1, 0.2), (x, 0.75, 0.15)
    return pts


@pytest.fixture
def hand():
    return make_hand
