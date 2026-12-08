"""Probabilistic scan assembly: most-likely legal cube, margins, stability, robustness."""
import random

import numpy as np

from cubevision.assemble import FaceObservation, ScanBuffer, ScanConfig, observation_of, rotate
from cubevision.cube import FACES, FACE_TURNS, SOLVED, apply
from cubevision.cubefit import fit, hungarian
from cubevision.solver.cfop import DEFAULT_SCHEME
from cubevision.tracker import Session

COLS = "WYROGB"


def coloured(scr):
    return "".join(DEFAULT_SCHEME[c] for c in apply(SOLVED, scr))


def random_state(rng):
    return coloured([rng.choice(FACE_TURNS) for _ in range(25)])


def loglik(state_letters, p_true=0.8, flips=(), rng=None):
    L = np.zeros((54, 6))
    for i, ch in enumerate(state_letters):
        p = np.full(6, (1 - p_true) / 5)
        k = FACES.index(ch)
        if i in flips:
            k = (k + 1 + rng.integers(5)) % 6
        p[k] = p_true
        L[i] = np.log(p)
    return L


def test_hungarian_matches_brute_force():
    import itertools
    rng = np.random.default_rng(0)
    for _ in range(20):
        c = rng.random((5, 5))
        best = min(itertools.permutations(range(5)), key=lambda p: sum(c[i, p[i]] for i in range(5)))
        got = hungarian(c)
        assert abs(sum(c[i, got[i]] for i in range(5)) - sum(c[i, best[i]] for i in range(5))) < 1e-9


def test_fit_recovers_clean_cubes_with_margin():
    rng = random.Random(0)
    for _ in range(20):
        st = apply(SOLVED, [rng.choice(FACE_TURNS) for _ in range(25)])
        f = fit(loglik(st))
        assert f.state == st
        assert f.margin > 5


def test_fit_corrects_single_misread_and_unseen_sticker():
    rng = random.Random(1)
    nrng = np.random.default_rng(1)
    fixed = 0
    for _ in range(30):
        st = apply(SOLVED, [rng.choice(FACE_TURNS) for _ in range(25)])
        i = rng.choice([j for j in range(54) if j % 9 != 4])
        L = loglik(st, flips=(i,), rng=nrng)
        L[(i + 1) % 54 if (i + 1) % 9 != 4 else (i + 2) % 54] = 0.0   # and one sticker never seen
        f = fit(L)
        # either corrected, or genuinely tied with another legal cube (then the margin says so)
        fixed += f.state == st or f.margin < 1e-6
    assert fixed == 30


def soft_view(state, face, k, rng, p=0.85, wrong=(), neighbors=True, swap=None):
    """A model-like observation: per-sticker probabilities (image orientation)."""
    d = observation_of(state, face, k, with_neighbors=neighbors)
    probs = []
    for r in range(3):
        row = []
        for c in range(3):
            if (r, c) == (1, 1):
                row.append(None)
                continue
            col = d["grid"][r][c]
            if (r, c) in wrong:
                col = swap.get(col, rng.choice([x for x in COLS if x != col])) if swap else \
                    rng.choice([x for x in COLS if x != col])
            v = [(1 - p) / 5] * 6
            v[COLS.index(col)] = p
            row.append(v)
        probs.append(row)
    d["probs"] = probs
    d["grid"] = [[COLS[int(np.argmax(probs[r][c]))] if probs[r][c] else d["grid"][r][c] for c in range(3)]
                 for r in range(3)]
    return FaceObservation.from_dict(d)


def test_soft_views_are_accepted_only_after_stable_frames():
    rng = random.Random(2)
    st = random_state(rng)
    sess = Session()
    locked_at = None
    for n in range(12):
        faces = [FACES[(2 * n) % 6], FACES[(2 * n + 1) % 6]]
        ev = sess.on_frame([soft_view(st, f, rng.randrange(4), rng) for f in faces])
        if any(e["type"] == "solution" for e in ev):
            locked_at = n
            break
    assert locked_at is not None and locked_at >= 5        # every face twice, then stable
    assert sess.phase == "solving"
    assert sess.scanned_state == st


def test_early_misreads_and_wrong_rotation_hints_are_outvoted():
    rng = random.Random(3)
    st = random_state(rng)
    sb = ScanBuffer(DEFAULT_SCHEME)
    for f in FACES:     # first look at every face: two stickers misread AND a wrong rotation hint
        k = rng.randrange(4)
        o = soft_view(st, f, k, rng, wrong=[(0, 0), (2, 1)])
        o.neighbors = {key: v for key, v in zip(("top", "right", "bottom", "left"),
                                                 list(o.neighbors.values())[1:] + list(o.neighbors.values())[:1])}
        sb.add(o)
    for rep in range(4):
        for f in FACES:
            sb.add(soft_view(st, f, rng.randrange(4), rng, neighbors=rep % 2 == 0))
    r = sb.assemble()
    assert r.ok and r.state == st


def test_consistent_red_orange_confusion_is_corrected_by_legality():
    rng = random.Random(4)
    st = random_state(rng)
    sb = ScanBuffer(DEFAULT_SCHEME)
    # one sticker is ALWAYS read as its red/orange twin, but more weakly
    bad_face = "F"
    for rep in range(6):
        for f in FACES:
            k = rng.randrange(4)
            o = soft_view(st, f, k, rng)
            if f == bad_face:
                d = observation_of(st, f, k, with_neighbors=True)
                r, c = next((r, c) for r in range(3) for c in range(3) if (r, c) != (1, 1) and d["grid"][r][c] in "RO")
                true = d["grid"][r][c]
                other = "O" if true == "R" else "R"
                v = [0.02] * 6
                v[COLS.index(other)], v[COLS.index(true)] = 0.55, 0.35
                o.probs[r][c] = v
            sb.add(o)
    r = sb.assemble()
    assert r.state == st


def test_weak_evidence_is_not_accepted():
    rng = random.Random(5)
    st = random_state(rng)
    sb = ScanBuffer(DEFAULT_SCHEME)
    for f in FACES:
        sb.add(soft_view(st, f, rng.randrange(4), rng, p=0.3))
    r = sb.assemble()
    assert not r.ok


def test_never_accepts_a_wrong_cube_from_a_systematic_misread():
    """Two stickers consistently misread so that the per-sticker majority is a different
    LEGAL-looking colouring is the worst case: it must either be corrected or not accepted."""
    rng = random.Random(6)
    nrng = np.random.default_rng(6)
    wrong_locks = 0
    for trial in range(15):
        st = random_state(rng)
        sess = Session()
        bad = {f: [(rng.randrange(3), rng.choice((0, 2)))] for f in rng.sample(FACES, 2)}
        for n in range(30):
            faces = rng.sample(FACES, 2)
            obs = [soft_view(st, f, rng.randrange(4), rng, p=float(nrng.uniform(0.5, 0.95)),
                             wrong=bad.get(f, ())) for f in faces]
            ev = sess.on_frame(obs)
            if any(e["type"] == "solution" for e in ev):
                wrong_locks += sess.scanned_state != st
                break
    assert wrong_locks == 0


def test_stale_views_age_out():
    rng = random.Random(7)
    st = random_state(rng)
    sb = ScanBuffer(DEFAULT_SCHEME, ScanConfig(max_obs=10))
    for f in FACES:
        for _ in range(10):       # a bad patch of frames for every face...
            sb.add(soft_view(st, f, rng.randrange(4), rng, wrong=[(0, 0), (0, 1), (1, 0)]))
    for f in FACES:
        for _ in range(10):       # ...is forgotten once enough good ones arrive
            sb.add(soft_view(st, f, rng.randrange(4), rng))
    r = sb.assemble()
    assert r.ok and r.state == st


def test_hard_grids_without_hints_still_assemble():
    rng = random.Random(8)
    st = random_state(rng)
    sb = ScanBuffer(DEFAULT_SCHEME)
    for f in FACES:
        sb.add(FaceObservation.from_dict(observation_of(st, f, rng.randrange(4))))
    r = sb.assemble()
    assert r.ok and r.state == st
    # the display shows every face, the anchored ones in net orientation
    assert "?" not in sb.partial_state()


def test_contract_probs_validation():
    import pytest
    with pytest.raises(ValueError):
        FaceObservation.from_dict({"grid": [["W"] * 3] * 3, "probs": [[[0.5] * 5] * 3] * 3})
    o = FaceObservation.from_dict({"grid": [["W"] * 3] * 3, "probs": [[None] * 3] * 3})
    assert o.probs is not None


def test_contradicting_rotation_hints_never_raise():
    """Regression: every anchored view of a face disagreeing with the others (so all get
    dropped by the leave-one-out check) used to raise from partial_state()/snapshot()."""
    rng = random.Random(9)
    st = random_state(rng)
    sess = Session()
    keys = ("top", "right", "bottom", "left")
    for shift in range(4):
        o = soft_view(st, "F", 0, rng)
        vals = list(o.neighbors.values())
        o.neighbors = dict(zip(keys, vals[shift:] + vals[:shift]))
        sess.on_frame([o])
        sess.snapshot()
    for f in FACES:
        sess.on_frame([soft_view(st, f, rng.randrange(4), rng)])
        snap = sess.snapshot()
        assert len(snap["display_state"]) == 54


def test_snapshot_survives_a_failing_face_model(monkeypatch):
    rng = random.Random(10)
    st = random_state(rng)
    sess = Session()
    for f in FACES:
        sess.on_frame([soft_view(st, f, rng.randrange(4), rng)])

    def boom(self, obs):
        raise ValueError("max() iterable argument is empty")

    monkeypatch.setattr(ScanBuffer, "_build_model", boom)
    sess.scan._cache.clear()
    sess.scan._fit_cache = None
    snap = sess.snapshot()
    assert snap["display_state"] == "?" * 54
    sess.on_frame([soft_view(st, "U", 0, rng)])          # no exception either
