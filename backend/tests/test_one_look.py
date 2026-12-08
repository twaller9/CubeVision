"""One-step last layer (level "full"): every OLL and PLL case is in the tables, recognised and
solved by exactly one algorithm, the tables hold no duplicate or unreachable case, the names
match the standard numbering, and whole solves have at most one OLL and one PLL step."""
import itertools
import random
from collections import Counter

import pytest

from cubevision.cube import SOLVED, apply, invert, parse, to_face_turns
from cubevision.pieces import from_cubies
from cubevision.solver import last_layer as ll
from cubevision.solver.cfop import DEFAULT_SCHEME, solve

ONE_STEP = "full"
AUFS = ["", "U", "U2", "U'"]
F2L_STICKERS = [i for i in range(54) if not (i < 9 or (i % 9) < 3 and i // 9 in (1, 2, 4, 5))]
U_EDGES, U_CORNERS = (1, 3, 5, 7), (0, 2, 6, 8)


def _au(s, a):
    return apply(s, a) if a else s


def _parity(p):
    return sum(1 for i in range(len(p)) for j in range(i) if p[j] > p[i]) % 2


def oll_states():
    """All 216 orientation states of the last layer (pieces in place)."""
    for co in itertools.product(range(3), repeat=3):
        for eo in itertools.product(range(2), repeat=3):
            yield from_cubies(list(range(8)), list(co) + [(-sum(co)) % 3, 0, 0, 0, 0],
                              list(range(12)), list(eo) + [sum(eo) % 2] + [0] * 8)


def pll_states():
    """All 288 permutation states of an oriented last layer."""
    for cp in itertools.permutations(range(4)):
        for ep in itertools.permutations(range(4)):
            if _parity(cp) == _parity(ep):
                yield from_cubies(list(cp) + [4, 5, 6, 7], [0] * 8, list(ep) + list(range(4, 12)), [0] * 12)


def case_state(alg: str) -> str:
    """The last-layer state that `alg` solves."""
    return apply(SOLVED, invert(list(ll.face_turns(alg))))


def oll_key(s):
    """OLL case of a state: where the top-colour stickers are, up to turning the top layer."""
    return min("".join("1" if c == "U" else "0" for c in t[0:9] + t[9:12] + t[18:21] + t[36:39] + t[45:48])
               for t in (_au(s, a) for a in AUFS))


def pll_class(alg: str) -> frozenset:
    """Every state `alg` solves with a turn of the top layer before it and one after it."""
    inv = invert(list(ll.face_turns(alg)))
    return frozenset(apply(SOLVED, ([a] if a else []) + inv + ([b] if b else [])) for a in AUFS for b in AUFS)


def pll_key(alg: str) -> str:
    return min(pll_class(alg))


def mirror(alg: str) -> str:
    """Left-right mirror of an algorithm (the mirror of an alg solves the mirrored case)."""
    out = []
    for t in parse(alg):
        b = t.rstrip("'2")
        suf = t[len(b):]
        b = {"R": "L", "L": "R", "r": "l", "l": "r"}.get(b, b)
        if b not in ("M", "x"):         # turns about the left-right axis keep their sense
            suf = {"": "'", "'": "", "2": "2"}[suf]
        out.append(b + suf)
    return " ".join(out)


# ------------------------------------------------------------------ tables
@pytest.mark.parametrize("alg", ll.OLL + ll.PLL, ids=lambda a: a.name)
def test_alg_solves_its_own_case_in_one_step(alg):
    s = case_state(alg.alg)
    assert [s[i] for i in F2L_STICKERS] == [SOLVED[i] for i in F2L_STICKERS], "breaks the first two layers"
    table, goal = (ll.OLL, ll.oll_done) if alg in ll.OLL else (ll.PLL, lambda x: ll.solved_up_to_auf(x) is not None)
    assert not goal(s), "case is already solved"
    if alg in ll.PLL:
        assert ll.oll_done(s), "a PLL must not change the orientation"
    step = ll.find(s, table, goal)
    assert step.alg == alg and step.pre_auf == ""         # recognised as itself
    assert goal(apply(s, list(ll.face_turns(alg.alg))))
    assert to_face_turns(alg.alg)[1] == ""                 # no net cube rotation


def test_tables_have_57_oll_and_21_pll_without_duplicates():
    assert len(ll.OLL) == 57 and len(ll.PLL) == 21
    assert len({a.name for a in ll.OLL}) == 57 and len({a.name for a in ll.PLL}) == 21
    assert len({a.alg for a in ll.OLL + ll.PLL}) == 78
    assert len({oll_key(case_state(a.alg)) for a in ll.OLL}) == 57      # 57 different cases
    classes = [pll_class(a.alg) for a in ll.PLL]
    assert sum(len(c) for c in classes) == len(frozenset().union(*classes))  # 21 disjoint cases


def test_every_oll_state_is_one_known_case_solved_in_one_step():
    used = Counter()
    keys = {oll_key(case_state(a.alg)): a for a in ll.OLL}
    for s in oll_states():
        step = ll.find(s, ll.OLL, ll.oll_done)
        if step is None:
            assert ll.oll_done(s)
            continue
        assert keys[oll_key(s)] == step.alg                  # recognised as the right case
        assert ll.oll_done(apply(_au(s, step.pre_auf), list(ll.face_turns(step.alg.alg))))
        used[step.alg.name] += 1
    assert len(used) == 57                                   # none unreachable
    assert sum(used.values()) == 215


def test_every_pll_state_is_one_known_case_solved_in_one_step():
    used = Counter()
    classes = {a.name: pll_class(a.alg) for a in ll.PLL}
    goal = lambda x: ll.solved_up_to_auf(x) is not None  # noqa: E731
    for s in pll_states():
        step = ll.find(s, ll.PLL, goal)
        if step is None:
            assert goal(s)
            continue
        assert [n for n, c in classes.items() if s in c] == [step.alg.name]   # exactly one case
        assert goal(apply(_au(s, step.pre_auf), list(ll.face_turns(step.alg.alg))))
        used[step.alg.name] += 1
    assert len(used) == 21
    assert sum(used.values()) == 288 - 4


# ------------------------------------------------- names match the standard numbering
def _counts(alg):
    s = case_state(alg.alg)
    return sum(s[i] == "U" for i in U_EDGES), sum(s[i] == "U" for i in U_CORNERS)


def test_oll_names_match_their_shape():
    by = {a.name: a for a in ll.OLL}
    dots = {1, 2, 3, 4, 17, 18, 19, 20}
    cross = {21: 0, 22: 0, 23: 2, 24: 2, 25: 2, 26: 1, 27: 1}
    for k in range(1, 58):
        eo, co = _counts(by[f"OLL {k}"])
        assert eo == (0 if k in dots else 4 if k in cross else 2), k
        if k in cross:
            assert co == cross[k], k
        assert (co == 4) == (k in (20, 28, 57)), k
    mirrors = [(5, 6), (7, 8), (9, 10), (13, 14), (15, 16), (26, 27), (29, 30), (31, 32), (36, 38), (39, 40),
               (41, 42), (43, 44), (47, 48), (49, 50), (53, 54)]
    for a, b in mirrors:
        assert oll_key(case_state(mirror(by[f"OLL {a}"].alg))) == oll_key(case_state(by[f"OLL {b}"].alg)), (a, b)


def _perm(s):
    """(corner perm, edge perm) of the top layer as maps position -> position."""
    from cubevision.pieces import CORNER_STICKERS, EDGE_STICKERS
    def where(stickers, n):
        out = []
        for st in stickers[:n]:
            cols = {s[i] for i in st}
            out.append(next(k for k, st2 in enumerate(stickers[:n]) if {SOLVED[i] for i in st2} == cols))
        return out
    return where(CORNER_STICKERS, 4), where(EDGE_STICKERS, 4)


def _shape(p):
    """'id', '3', '2' with 'adj'/'opp' (positions 0..3 go around the layer), or '2+2'."""
    moved = [i for i in range(4) if p[i] != i]
    if not moved:
        return "id"
    if len(moved) == 3:
        return "3"
    if len(moved) == 2:
        return "2" + ("opp" if (moved[1] - moved[0]) % 2 == 0 else "adj")
    return "2+2" + ("opp" if p[0] == 2 else "adj" if all(p[p[i]] == i for i in range(4)) else "4cycle")


EXPECTED_PLL = {
    "Ua perm": ("id", "3"), "Ub perm": ("id", "3"), "H perm": ("id", "2+2opp"), "Z perm": ("id", "2+2adj"),
    "Aa perm": ("3", "id"), "Ab perm": ("3", "id"), "E perm": ("2+2adj", "id"),
    "T perm": ("2adj", "2opp"), "F perm": ("2adj", "2opp"), "Ja perm": ("2adj", "2adj"), "Jb perm": ("2adj", "2adj"),
    "Ra perm": ("2adj", "2adj"), "Rb perm": ("2adj", "2adj"), "V perm": ("2opp", "2adj"), "Y perm": ("2opp", "2adj"),
    "Na perm": ("2opp", "2opp"), "Nb perm": ("2opp", "2opp"),
    "Ga perm": ("3", "3"), "Gb perm": ("3", "3"), "Gc perm": ("3", "3"), "Gd perm": ("3", "3"),
}


@pytest.mark.parametrize("alg", ll.PLL, ids=lambda a: a.name)
def test_pll_name_matches_what_it_moves(alg):
    s = case_state(alg.alg)
    shapes = set()
    for a in AUFS:
        for b in AUFS:
            cp, ep = _perm(_au(_au(s, a), b))
            shapes.add((_shape(cp), _shape(ep)))
    assert EXPECTED_PLL[alg.name] in shapes, sorted(shapes)


def test_pll_inverse_and_mirror_pairs():
    by = {a.name: a for a in ll.PLL}
    key = pll_key
    for a, b in (("Ua", "Ub"), ("Aa", "Ab"), ("Ga", "Gb"), ("Gc", "Gd")):
        assert key(" ".join(invert(by[f"{a} perm"].alg))) == key(by[f"{b} perm"].alg), (a, b)
    for a, b in (("Ja", "Jb"), ("Ra", "Rb"), ("Na", "Nb"), ("Ua", "Ub")):
        assert key(mirror(by[f"{a} perm"].alg)) == key(by[f"{b} perm"].alg), (a, b)


# ------------------------------------------------------------------ whole solves
def random_cube(rng):
    cp, ep = list(range(8)), list(range(12))
    rng.shuffle(cp)
    rng.shuffle(ep)
    if _parity(cp) != _parity(ep):
        ep[0], ep[1] = ep[1], ep[0]
    co = [rng.randrange(3) for _ in range(7)]
    eo = [rng.randrange(2) for _ in range(11)]
    fs = from_cubies(cp, co + [(-sum(co)) % 3], ep, eo + [sum(eo) % 2])
    return "".join(DEFAULT_SCHEME[c] for c in fs)


def _check_one_step(sol):
    assert sol.ok, sol.errors
    s = sol.start_state
    for st in sol.steps:
        s = apply(s, st.moves)
    assert ll.solved(s)
    phases = [st.phase for st in sol.steps]
    assert phases.count("oll") == 1 and phases.count("pll") == 1        # a step each (maybe a skip)
    assert phases.index("oll") < phases.index("pll")
    assert set(phases) <= {"cross", "f2l", "oll", "pll", "auf"} and phases.count("auf") <= 1
    assert phases[-1] in ("pll", "auf")
    for st in sol.steps:
        if st.phase in ("oll", "pll") and st.moves:
            table = ll.OLL if st.phase == "oll" else ll.PLL
            assert any(st.case == a.label for a in table)           # a table case, never a 2-look stage
    return phases


def test_random_cubes_one_oll_and_one_pll_step():
    rng = random.Random(2024)
    cases = Counter()
    for _ in range(200):
        sol = solve(random_cube(rng), level=ONE_STEP)
        _check_one_step(sol)
        cases.update(st.phase for st in sol.steps if st.phase in ("oll", "pll") and st.moves)
    assert cases["oll"] > 190 and cases["pll"] > 190


def test_random_last_layers_one_oll_and_one_pll_step():
    """Every last-layer case appears: cubes with only the last layer scrambled (fast to solve)."""
    rng = random.Random(7)
    seen = set()
    for _ in range(600):
        cp, ep = list(range(4)), list(range(4))
        rng.shuffle(cp)
        rng.shuffle(ep)
        if _parity(cp) != _parity(ep):
            ep[0], ep[1] = ep[1], ep[0]
        co = [rng.randrange(3) for _ in range(3)]
        eo = [rng.randrange(2) for _ in range(3)]
        fs = from_cubies(cp + [4, 5, 6, 7], co + [(-sum(co)) % 3, 0, 0, 0, 0],
                         ep + list(range(4, 12)), eo + [sum(eo) % 2] + [0] * 8)
        # the scan frame has white on U: build the cross on yellow so white is the last layer
        sol = solve("".join(DEFAULT_SCHEME[c] for c in fs), cross_color="Y", level=ONE_STEP)
        assert [st.phase for st in sol.steps[:1]] == ["cross"] and not sol.steps[0].moves
        _check_one_step(sol)
        seen.update(st.case for st in sol.steps if st.case and st.phase in ("oll", "pll"))
    assert len(seen) >= 70


def test_two_look_still_two_steps_each():
    rng = random.Random(3)
    for _ in range(20):
        sol = solve(random_cube(rng), level="2look")
        assert sol.ok
        phases = [st.phase for st in sol.steps]
        assert phases.count("oll") == 2 and phases.count("pll") == 2
