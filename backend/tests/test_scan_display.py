"""What the web cube shows while scanning (ScanBuffer.partial_state) is always part of a legal cube."""
import random
from collections import Counter

import numpy as np

from cubevision import assemble
from cubevision.assemble import FaceObservation, ScanBuffer, _FaceModel
from cubevision.cube import FACES, apply, SOLVED, FACE_TURNS
from cubevision.cubefit import fit
from cubevision.pieces import CORNER_FACES, CORNER_STICKERS, EDGE_FACES, EDGE_STICKERS, validate
from cubevision.solver.cfop import DEFAULT_SCHEME
from test_scan_fit import COLS, random_state, soft_view

F_OF = {c: f for f, c in DEFAULT_SCHEME.items()}
OPP = {"U": "D", "D": "U", "R": "L", "L": "R", "F": "B", "B": "F"}


def impossible_pieces(disp: str) -> list[str]:
    """Search-free reasons why a partly shown cube can't be real (independent of cubefit)."""
    out = [f"{c} x{n}" for c, n in Counter(ch for ch in disp if ch != "?").items() if n > 9]
    for kind, stickers, real in (("edge", EDGE_STICKERS, EDGE_FACES), ("corner", CORNER_STICKERS, CORNER_FACES)):
        real = {frozenset(x) for x in real}
        seen = set()
        for sts in stickers:
            fs = [F_OF[disp[i]] for i in sts if disp[i] != "?"]
            if len(set(fs)) < len(fs) or any(OPP[a] == b for a in fs for b in fs):
                out.append(f"{kind} {''.join(disp[i] for i in sts)}")
            elif len(fs) == len(sts):
                k = frozenset(fs)
                if k not in real or k in seen:
                    out.append(f"{kind} {''.join(disp[i] for i in sts)} twice")
                seen.add(k)
    return out


def completable(disp: str) -> bool:
    """Some legal cube shows exactly these colours on the shown stickers (and these centres)."""
    L = np.zeros((54, 6))
    for i, ch in enumerate(disp):
        if ch != "?" and i % 9 != 4:
            L[i] = -50.0
            L[i, FACES.index(F_OF[ch])] = 0.0
    cube = "".join(DEFAULT_SCHEME[f] for f in fit(L, with_margin=False).state)
    return all(c == "?" or c == cube[i] for i, c in enumerate(disp))


def check_legal_subset(sb: ScanBuffer) -> str:
    disp = sb.partial_state()
    assert len(disp) == 54
    letters, _ = sb._display_cube
    cube = "".join(DEFAULT_SCHEME[c] for c in letters)
    assert validate(cube).ok
    assert all(c == "?" or c == cube[i] for i, c in enumerate(disp)), "shown stickers come from the legal cube"
    assert not impossible_pieces(disp)
    assert completable(disp)
    # '?' means exactly what it meant before: not read yet
    assert [c == "?" for c in disp] == [c == "?" for c in sb.vote_state()]
    return disp


def test_one_two_three_faces_true_reads_show_the_truth():
    rng = random.Random(11)
    for trial in range(5):
        st = random_state(rng)
        sb = ScanBuffer(DEFAULT_SCHEME)
        assert sb.partial_state() == "?" * 54
        for n, f in enumerate(rng.sample(FACES, 3)):
            sb.add(soft_view(st, f, rng.randrange(4), rng, neighbors=True))
            disp = check_legal_subset(sb)
            shown = [i for i, c in enumerate(disp) if c != "?"]
            assert len(shown) == 9 * (n + 1)
            assert all(disp[i] == st[i] for i in shown)


def test_single_face_without_rotation_hint_is_shown_as_seen():
    rng = random.Random(12)
    st = random_state(rng)
    sb = ScanBuffer(DEFAULT_SCHEME)
    sb.add(soft_view(st, "F", 1, rng, neighbors=False))
    disp = check_legal_subset(sb)
    assert disp == sb.vote_state()


def _view_with(state, face, k, rng, override: dict, p=0.95):
    """A confident view of `face` where stickers (net row, col) -> colour are misread."""
    o = soft_view(state, face, k, rng, p=0.9)
    # override in net coordinates: image = net rotated counter-clockwise k times
    for (r, c), col in override.items():
        net = [[(rr, cc) for cc in range(3)] for rr in range(3)]
        img = assemble.rotate(net, (4 - k) % 4)
        ir, ic = next((a, b) for a in range(3) for b in range(3) if img[a][b] == (r, c))
        v = [(1 - p) / 5] * 6
        v[COLS.index(col)] = p
        o.probs[ir][ic] = v
    return o


def test_contradictory_reads_never_show_an_impossible_cube():
    rng = random.Random(13)
    cases = 0
    for trial in range(8):
        st = random_state(rng)
        sb = ScanBuffer(DEFAULT_SCHEME)
        # U face: the sticker of the UF edge reads as the F sticker's colour (an edge "green on both
        # sides") and two more stickers read as white (too many whites once F and R are seen)
        uf_u, uf_f = EDGE_STICKERS[1]
        white_spots = [i for i in (0, 2, 6, 8) if st[i] != "W"][:2]
        over = {(uf_u % 9 // 3, uf_u % 3): st[uf_f], **{(i // 3, i % 3): "W" for i in white_spots}}
        for rep in range(3):
            sb.add(_view_with(st, "U", rng.randrange(4), rng, over))
            check_legal_subset(sb)
        for f in ("F", "R"):
            for rep in range(3):
                sb.add(soft_view(st, f, rng.randrange(4), rng))
                check_legal_subset(sb)
        vote, disp = sb.vote_state(), sb.partial_state()
        assert impossible_pieces(vote), "the raw vote shows the impossible edge"
        assert disp[uf_u] != disp[uf_f]
        cases += 1
    assert cases == 8


def _cubie_break(st_letters, what):
    from cubevision.pieces import from_cubies
    c = validate(st_letters).cubies
    cp, co, ep, eo = list(c.cp), list(c.co), list(c.ep), list(c.eo)
    if what == "twist":
        co[0] = (co[0] + 1) % 3
    elif what == "flip":
        eo[0] ^= 1
    elif what == "flip2":                 # legal: two edges flipped
        eo[0] ^= 1
        eo[5] ^= 1
    else:
        ep[0], ep[1] = ep[1], ep[0]
    return from_cubies(cp, co, ep, eo)


def test_all_faces_seen_consistently_misread_twist_flip_swap():
    """Every view agrees on an impossible cube (one twisted corner / flipped edge / 2-cycle):
    the vote shows it, the display shows a legal cube instead."""
    rng = random.Random(14)
    for what in ("twist", "flip", "swap"):
        letters = apply(SOLVED, [rng.choice(FACE_TURNS) for _ in range(25)])
        bad = "".join(DEFAULT_SCHEME[c] for c in _cubie_break(letters, what))
        assert not validate(bad).ok
        sb = ScanBuffer(DEFAULT_SCHEME)
        for rep in range(2):
            for f in FACES:
                sb.add(soft_view(bad, f, rng.randrange(4), rng, p=0.9))
                check_legal_subset(sb)
                sb.step()
        assert sb.vote_state() == bad
        disp = check_legal_subset(sb)
        assert "?" not in disp and disp != bad and validate(disp).ok
        assert sum(a != b for a, b in zip(disp, bad)) <= 6


def test_partial_cube_misread_is_corrected_by_what_else_was_seen():
    """With two faces seen, an edge read as an impossible pair shows the legal colour."""
    rng = random.Random(15)
    st = random_state(rng)
    sb = ScanBuffer(DEFAULT_SCHEME)
    a, b = EDGE_STICKERS[8]                     # FR edge: F side, R side
    wrong = DEFAULT_SCHEME[OPP[F_OF[st[a]]]]    # the opposite colour of its partner: never on one edge
    for rep in range(3):
        sb.add(soft_view(st, "F", rng.randrange(4), rng))
    for rep in range(2):
        sb.add(_view_with(st, "R", rng.randrange(4), rng, {(b % 9 // 3, b % 3): wrong}, p=0.6))
    disp = check_legal_subset(sb)
    assert sb.vote_state()[b] == wrong
    assert disp[b] != wrong


def test_hysteresis_holds_a_near_tie_and_follows_clear_evidence():
    """Two legal cubes differing by two flipped edges: the shown one changes only when the
    other is more likely by more than DISPLAY_HOLD."""
    rng = random.Random(16)
    st = random_state(rng)
    letters = "".join(F_OF[c] for c in st)
    alt = "".join(DEFAULT_SCHEME[c] for c in _cubie_break(letters, "flip2"))
    sb = ScanBuffer(DEFAULT_SCHEME)

    def models(q):          # q = probability that the four stickers of the two edges are as in `alt`
        out = {}
        for fi, f in enumerate(FACES):
            A = np.zeros((9, 6))
            for i in range(9):
                p = np.full(6, 0.02)
                j = fi * 9 + i
                if st[j] != alt[j]:
                    p[sb.cols.index(alt[j])], p[sb.cols.index(st[j])] = q, 1 - q
                else:
                    p[sb.cols.index(st[j])] = 0.9
                A[i] = np.log(p / p.sum())
            out[DEFAULT_SCHEME[f]] = _FaceModel(A, np.ones(9), True, 3, 3)
        return out

    def shown(q):
        ms = models(q)
        sb._model = lambda col: ms[col]
        d = check_legal_subset(sb)
        assert d in (st, alt)
        return d

    assert shown(0.3) == st
    assert shown(0.53) == st            # alt now slightly more likely (4 x 0.12 nats): held
    assert shown(0.7) == alt            # clearly more likely: shown
    assert shown(0.47) == alt
    sb.reset()
    assert shown(0.53) == alt           # no history: the most likely one


def test_display_is_cached_and_refit_only_after_add(monkeypatch):
    rng = random.Random(17)
    st = random_state(rng)
    sb = ScanBuffer(DEFAULT_SCHEME)
    calls = []
    real = assemble.fit_cube
    monkeypatch.setattr(assemble, "fit_cube", lambda L, **kw: calls.append(1) or real(L, **kw))
    sb.add(soft_view(st, "U", 0, rng))
    sb.add(soft_view(st, "F", 0, rng))
    a = sb.partial_state()
    n = len(calls)
    assert n >= 1 and sb.partial_state() == a and sb.partial_state() == a and len(calls) == n
    sb.add(soft_view(st, "R", 0, rng))
    sb.partial_state()
    assert len(calls) > n


def test_display_falls_back_to_the_vote_and_never_raises(monkeypatch, caplog):
    rng = random.Random(18)
    st = random_state(rng)
    sb = ScanBuffer(DEFAULT_SCHEME)
    for f in "URF":
        sb.add(soft_view(st, f, 0, rng))

    def boom(L, **kw):
        raise RuntimeError("fit exploded")
    monkeypatch.setattr(assemble, "fit_cube", boom)
    assert sb.partial_state() == sb.vote_state()
    assert "legal display fit failed" in caplog.text


def test_display_does_not_change_acceptance():
    """Asking for the display every frame changes nothing about step()/assemble()."""
    rng = random.Random(19)
    for trial in range(3):
        st = random_state(rng)
        seed = rng.random()
        out = []
        for show in (False, True):
            r2 = random.Random(seed)
            sb = ScanBuffer(DEFAULT_SCHEME)
            res = []
            for n in range(14):
                for f in r2.sample(FACES, 2):
                    sb.add(soft_view(st, f, r2.randrange(4), r2, p=r2.uniform(0.5, 0.95),
                                     wrong=[(0, 0)] if n < 4 else ()))
                    if show:
                        check_legal_subset(sb)
                r = sb.step()
                if show:
                    check_legal_subset(sb)
                res.append((r.ok, r.state, round(r.margin, 9), r.disagree, r.ambiguous, r.incomplete, sb.stable_n))
            out.append(res)
        assert out[0] == out[1]
