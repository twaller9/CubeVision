"""Session-relative red/orange split (vision/colour.py) and the wide-margin acceptance path
(ScanConfig.margin_strong) added after real scans failed on an orange face read as red."""
import math
import random

import numpy as np
import pytest

pytest.importorskip("cv2")  # the vision extras (requirements-vision.txt)

from cubevision.assemble import DEFAULT_SCAN_CONFIG, FaceObservation, ScanBuffer, observation_of
from cubevision.cube import FACES
from cubevision.solver.cfop import DEFAULT_SCHEME
from cubevision.vision.colour import RedOrangeSplit
from cubevision.vision.common import COLOURS
from test_coach import coloured

R, O, Y = COLOURS.index("R"), COLOURS.index("O"), COLOURS.index("Y")


def lab_at(angle_deg, chroma=55.0, n=1, rng=None, jitter=2.0):
    rng = rng or np.random.default_rng(0)
    a = np.radians(angle_deg + rng.normal(0, jitter, n))
    return np.stack([np.full(n, 150.0), 128 + chroma * np.cos(a), 128 + chroma * np.sin(a)], 1)


def probs_of(cls, n, p=0.9):
    out = np.full((n, 7), (1 - p) / 6)
    out[:, cls] = p
    return out


def test_split_overrides_a_cnn_that_calls_orange_red():
    rng = np.random.default_rng(1)
    ro = RedOrangeSplit()
    # this light: red at 24 deg, orange at 41 deg (what a real failed scan looked like); the CNN
    # calls both "red"
    for _ in range(12):
        ro.update(probs_of(R, 18), lab_at(24, n=18, rng=rng))
        ro.update(probs_of(R, 18), lab_at(41, n=18, rng=rng))
    assert ro.split is not None and 28 < ro.split < 37
    out = ro.apply(probs_of(R, 4), np.concatenate([lab_at(24, n=2, rng=rng, jitter=0.5), lab_at(41, n=2, rng=rng, jitter=0.5)]))
    assert (out[:2].argmax(1) == R).all() and (out[2:].argmax(1) == O).all()
    np.testing.assert_allclose(out.sum(1), 1.0, atol=1e-6)          # only the red/orange division changed
    np.testing.assert_allclose(out[:, R] + out[:, O], 0.9 + 0.1 / 6, atol=1e-6)


def test_split_is_relative_not_absolute():
    """The same hue angle is orange in one session and red in another."""
    rng = np.random.default_rng(2)
    a, b = RedOrangeSplit(), RedOrangeSplit()
    for _ in range(12):
        a.update(probs_of(R, 18), lab_at(24, n=18, rng=rng)); a.update(probs_of(R, 18), lab_at(41, n=18, rng=rng))
        b.update(probs_of(O, 18), lab_at(41, n=18, rng=rng)); b.update(probs_of(O, 18), lab_at(60, n=18, rng=rng))
    x = lab_at(41, n=1, rng=rng, jitter=0.1)
    assert a.apply(probs_of(R, 1), x).argmax(1)[0] == O
    assert b.apply(probs_of(O, 1), x).argmax(1)[0] == R


def test_split_stays_off_with_one_colour_or_overlapping_colours():
    rng = np.random.default_rng(3)
    one = RedOrangeSplit()
    for _ in range(30):
        one.update(probs_of(R, 18), lab_at(30, n=18, rng=rng, jitter=3.0))          # only red seen so far
    assert one.split is None
    p = probs_of(R, 5)
    assert one.apply(p, lab_at(30, n=5, rng=rng)) is p                             # CNN untouched
    warm = RedOrangeSplit()
    for _ in range(30):                                                           # warm light: 7 deg apart, overlapping
        warm.update(probs_of(R, 18), lab_at(45, n=18, rng=rng, jitter=3.5))
        warm.update(probs_of(O, 18), lab_at(52, n=18, rng=rng, jitter=3.5))
    assert warm.split is None


def test_split_ignores_other_colours_and_dull_patches_and_resets():
    rng = np.random.default_rng(4)
    ro = RedOrangeSplit()
    for _ in range(12):
        ro.update(probs_of(R, 18), lab_at(24, n=18, rng=rng)); ro.update(probs_of(O, 18), lab_at(41, n=18, rng=rng))
    assert ro.split is not None
    yellow = probs_of(Y, 3)
    np.testing.assert_array_equal(ro.apply(yellow, lab_at(41, n=3, rng=rng)), yellow)       # not red/orange mass
    dull = probs_of(R, 3)
    np.testing.assert_array_equal(ro.apply(dull, lab_at(41, chroma=15, n=3, rng=rng)), dull)  # skin / wood / shadow
    ro.reset()
    assert ro.split is None and not ro.angles


def _soft(state, face, k, wrong=None, rng=None):
    """A model-style observation (with probs). `wrong`: {sticker index: colour} misreads."""
    d = observation_of(state, face, k, with_up=True)
    grid = [list(r) for r in d["grid"]]
    for i, c in (wrong or {}).items():
        grid[i // 3][i % 3] = c
    cols = "WYROGB"
    probs = [[[0.9 if cols[j] == grid[r][c] else 0.02 for j in range(6)] for c in range(3)] for r in range(3)]
    return FaceObservation.from_dict({**d, "grid": grid, "confidence": [[0.9] * 3] * 3, "probs": probs})


def test_wide_margin_sustained_cube_is_accepted_despite_persistent_misreads():
    state = coloured("R U R' U' F2 D L")
    cfg = DEFAULT_SCAN_CONFIG
    buf = ScanBuffer(dict(DEFAULT_SCHEME))
    rng = random.Random(0)
    # three stickers on three different faces are misread in a minority of views of each face
    # ... but enough of them that the per-sticker vote on a few stickers goes the wrong way
    bad = {"U": {0: "B"}, "R": {2: "G"}, "F": {6: "Y"}, "D": {8: "O"}}
    got = None
    for n in range(60):
        f = FACES[n % 6]
        wrong = bad.get(f) if n % 12 < 8 else None       # misread in 2 of 3 views of those faces
        obs = _soft(state, f, 0, wrong)
        buf.add(obs)
        res = buf.step()
        if res.ok:
            got = (n, res)
            break
    assert got is not None, "never accepted"
    n, res = got
    assert res.state == state
    # it went in through the wide-margin path: more stickers overruled than the normal rule allows
    assert res.disagree > cfg.max_disagree and res.margin >= cfg.margin_strong


def test_strong_path_needs_a_sustained_run_and_resets():
    state = coloured("R U R' U' F2 D L")
    buf = ScanBuffer(dict(DEFAULT_SCHEME))
    assert buf._strong_n == 0
    for n in range(12):
        buf.add(_soft(state, FACES[n % 6], 0))
        buf.step()
    buf.reset()
    assert buf._strong_n == 0 and buf._strong_state is None
    assert math.isfinite(DEFAULT_SCAN_CONFIG.margin_strong) and DEFAULT_SCAN_CONFIG.stable_strong >= 3
