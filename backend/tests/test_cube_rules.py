"""cubefit.fit only ever returns legal cubes: one test per cube rule.

The rules (as the user listed them): 9 stickers of each colour; white opposite yellow, green
opposite blue, red opposite orange; with white on the right the side colours going up are
orange, blue, red, green; 12 distinct edges and 8 distinct corners; corner twist and edge flip
sums; permutation parity (a single 2-cycle is impossible).
"""
import random
from collections import Counter

import numpy as np
import pytest

from cubevision.cube import FACES, FACE_TURNS, NORMALS, FACE_OF_NORMAL, SOLVED, apply
from cubevision.cubefit import fit
from cubevision.pieces import CORNER_STICKERS, EDGE_STICKERS, _parity, from_cubies, validate
from cubevision.solver.cfop import DEFAULT_SCHEME


def colours(letters):
    return "".join(DEFAULT_SCHEME[c] for c in letters)


def onehot(letters, strong=8.0):
    """Log-likelihoods that say each sticker is exactly `letters[i]` ('?' = no evidence)."""
    L = np.zeros((54, 6))
    for i, ch in enumerate(letters):
        if ch != "?" and i % 9 != 4:
            L[i] = -strong
            L[i, FACES.index(ch)] = 0.0
    return L


def scramble(rng, n=25):
    return apply(SOLVED, [rng.choice(FACE_TURNS) for _ in range(n)])


def assert_fit_legal(f):
    """Every rule checked directly on the fit's cubies, and independently by validate()."""
    assert sorted(f.cp) == list(range(8)), "each corner piece exactly once"
    assert sorted(f.ep) == list(range(12)), "each edge piece exactly once"
    assert sum(f.co) % 3 == 0, "corner twist sum"
    assert sum(f.eo) % 2 == 0, "edge flip sum"
    assert _parity(f.cp) == _parity(f.ep), "permutation parity"
    assert f.state == from_cubies(f.cp, f.co, f.ep, f.eo)
    assert all(f.state[i * 9 + 4] == FACES[i] for i in range(6)), "centres fixed"
    assert Counter(f.state) == {c: 9 for c in FACES}, "9 of each colour"
    assert validate(colours(f.state)).ok


# ----------------------------------------------------------------- the colour scheme
def test_scheme_opposites_and_handedness():
    s = DEFAULT_SCHEME
    opposite = {"U": "D", "R": "L", "F": "B"}
    pairs = {frozenset((s[a], s[b])) for a, b in opposite.items()}
    assert pairs == {frozenset("WY"), frozenset("GB"), frozenset("RO")}
    # white on the right (its normal = viewer's right), a side face toward the viewer; "up" is
    # then front x right, and rolling the cube up brings the faces front, up, back, down in turn
    white = next(f for f in FACES if s[f] == "W")
    nw = NORMALS[white]

    def cross(a, b):
        return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])

    n = next(NORMALS[f] for f in FACES if f not in (white, opposite.get(white, "D")))
    ring = []
    for _ in range(4):
        ring.append(s[FACE_OF_NORMAL[n]])
        n = cross(n, nw)            # the face that comes after it going up
    ring = "".join(ring)
    assert ring in "OBRGOBRG", ring
    # and the fitted cube always has those centres, from any evidence at all
    for L in (np.zeros((54, 6)), np.random.default_rng(0).normal(size=(54, 6))):
        st = colours(fit(L).state)
        assert {st[FACES.index(f) * 9 + 4] for f in FACES} == set("WYRGOB")
        assert all(st[FACES.index(f) * 9 + 4] == s[f] for f in FACES)


def test_mirror_image_cube_is_rejected_and_never_fitted():
    """Pieces of the mirror-image scheme (red and orange swapped) around the real centres:
    every corner with red or orange is a mirror image. (validate() takes the centres as given;
    the scan always uses the scheme's centres, which the test above checks.)"""
    st = colours(scramble(random.Random(1)))
    swap = str.maketrans("RO", "OR")
    mirror = "".join(ch if i % 9 == 4 else ch.translate(swap) for i, ch in enumerate(st))
    v = validate(mirror)
    assert not v.ok and any("mirror image" in e for e in v.errors)
    f = fit(onehot("".join({c: f for f, c in DEFAULT_SCHEME.items()}[ch] for ch in mirror)))
    assert_fit_legal(f)


# ----------------------------------------------------------------- one illegal change at a time
def _cubies(letters):
    c = validate(letters).cubies
    return list(c.cp), list(c.co), list(c.ep), list(c.eo)


def _twist_one_corner(letters):
    cp, co, ep, eo = _cubies(letters)
    co[3] = (co[3] + 1) % 3
    return from_cubies(cp, co, ep, eo), "twisted"


def _flip_one_edge(letters):
    cp, co, ep, eo = _cubies(letters)
    eo[5] ^= 1
    return from_cubies(cp, co, ep, eo), "flipped"


def _swap_two_edges(letters):
    cp, co, ep, eo = _cubies(letters)
    ep[0], ep[7] = ep[7], ep[0]
    return from_cubies(cp, co, ep, eo), "parity"


def _swap_two_corners(letters):
    cp, co, ep, eo = _cubies(letters)
    cp[1], cp[6] = cp[6], cp[1]
    return from_cubies(cp, co, ep, eo), "parity"


def _duplicate_pieces(letters):
    """The UF edge twice (no UB) and the UBR corner twice (no URF): the colour counts still
    come out at 9 each, so only piece uniqueness catches it."""
    cp, co, ep, eo = list(range(8)), [0] * 8, list(range(12)), [0] * 12
    ep[3] = 1
    cp[0] = 3
    dup = from_cubies(cp, co, ep, eo)
    assert Counter(dup) == {c: 9 for c in FACES}
    # moved around the cube the same way as `letters` (a scramble of the solved cube)
    return apply(dup, _scramble_of[letters]), "appears 2 times"


def _duplicate_edge(letters):
    cp, co, ep, eo = _cubies(letters)
    ep[2] = ep[9]
    return from_cubies(cp, co, ep, eo), ("appears 2 times", "should be 9")


def _edge_same_colour_twice(letters):
    a, b = EDGE_STICKERS[4]
    s = list(letters)
    s[a] = s[b]
    return "".join(s), ("no edge piece", "should be 9")


def _mirror_corner(letters):
    a, b, _ = CORNER_STICKERS[2]
    s = list(letters)
    s[a], s[b] = s[b], s[a]
    return "".join(s), "mirror image"


def _ten_of_a_colour(letters):
    s = list(letters)
    i = next(i for i in range(54) if i % 9 != 4 and s[i] != "U")
    s[i] = "U"
    return "".join(s), "appears 10 times"


_scramble_of: dict[str, list[str]] = {}


@pytest.mark.parametrize("breaker", [_twist_one_corner, _flip_one_edge, _swap_two_edges, _swap_two_corners,
                                     _duplicate_pieces, _duplicate_edge, _edge_same_colour_twice,
                                     _mirror_corner, _ten_of_a_colour])
def test_each_rule_is_enforced(breaker):
    rng = random.Random(sum(map(ord, breaker.__name__)))
    for _ in range(5):
        moves = [rng.choice(FACE_TURNS) for _ in range(25)]
        st = apply(SOLVED, moves)
        _scramble_of[st] = moves
        bad, why = breaker(st)
        why = (why,) if isinstance(why, str) else why
        v = validate(colours(bad))
        assert not v.ok and any(w in e for e in v.errors for w in why), (why, v.errors)
        f = fit(onehot(bad))                    # strong evidence for the impossible cube...
        assert_fit_legal(f)                     # ...still gives a legal one
        assert f.state != bad
        # and the cheapest legal fix, so close to what was seen
        assert sum(a != b for a, b in zip(f.state, bad)) <= 6


def test_fit_is_legal_for_any_evidence():
    rng = np.random.default_rng(3)
    cases = [np.zeros((54, 6)), np.tile([0, -9, -9, -9, -9, -9.0], (54, 1))]   # flat; "everything is U"
    cases += [np.log(rng.dirichlet(np.full(6, a), size=54) + 1e-12) for a in (0.1, 0.5, 2.0) for _ in range(10)]
    for _ in range(10):                          # partial evidence: some faces unseen (flat)
        L = np.log(rng.dirichlet(np.full(6, 0.3), size=54))
        unseen = rng.choice(6, size=int(rng.integers(1, 6)), replace=False)
        L[np.concatenate([np.arange(f * 9, f * 9 + 9) for f in unseen])] = 0
        cases.append(L)
    for L in cases:
        assert_fit_legal(fit(L))
        assert_fit_legal(fit(L, with_margin=False))
        assert fit(L).state == fit(L, with_margin=False).state


def test_fit_is_never_less_likely_than_the_true_cube():
    """Noisy evidence for a real cube: the fitted legal cube is at least as likely as the truth
    (a weak optimality check of the parity step, which is a one-transposition search)."""
    rng = random.Random(4)
    nrng = np.random.default_rng(4)
    worse = 0
    for _ in range(60):
        st = scramble(rng)
        L = np.log(nrng.dirichlet(np.full(6, 0.6), size=54) * 0.5 + 0.5 * np.eye(6)[[FACES.index(c) for c in st]])
        for i in range(4, 54, 9):
            L[i] = 0
        f = fit(L)
        assert_fit_legal(f)
        true_ll = float(L[np.arange(54), [FACES.index(c) for c in st]].sum())
        worse += f.loglik < true_ll - 1e-6
    assert worse == 0
