"""What the coach says: no holding orientation, sides by centre colour, and variety
(never the same line twice in a row, short forms for a quick second recovery)."""
import asyncio
import random
import re

import pytest

from cubevision import coach as cm, phrasing
from cubevision.coach import Variety
from cubevision.cube import FACE_TURNS
from test_coach import HOLD, Harness, coloured, settle


async def solve_by_voice(h, scramble_seed, wrong_every=0):
    """Scramble, then do every move by voice ("next"); now and then a wrong turn by voice is
    simulated by an off_track from the tracker's own undo path."""
    rng = random.Random(scramble_seed)
    await h.coach.handle(h.session.load_state(coloured([rng.choice(FACE_TURNS) for _ in range(22)])))
    await settle()
    for _ in range(300):
        if h.session.phase != "solving":
            break
        await h.coach.command("next")
        await settle()
        await h.clock.advance(4)
    assert h.session.phase == "solved"


@pytest.mark.parametrize("level", ["2look", "full"])
@pytest.mark.parametrize("seed", [11, 12, 13])
def test_simulated_solve_says_no_position_notation_or_hold(level, seed):
    async def main():
        h = Harness(level)
        await solve_by_voice(h, seed)
        await settle(200)
        spoken = h.spoken()
        moves = [e for e in h.of("speech") if e["kind"] == "coach"]
        assert len(moves) > 20
        for s in spoken:
            assert not phrasing.has_notation(s), s
            assert not HOLD.search(s), s
            if s != "Great solve, under five minutes!":
                assert not phrasing.POSITIONAL.search(s), s
        # every step's first move is the full form; clockwise is explained on the first quarter turn
        first_q = next(s for s in spoken if s.startswith("Turn the side with the ") and "half turn" not in s)
        assert first_q.endswith(phrasing.LOOK + ".")
        # the caption (snapshot.next.say) follows the same rule
        for st in h.session.steps_view():
            assert not phrasing.POSITIONAL.search(st["title"]), st["title"]
        # move lines vary in form, and two moves in a row never use the same short form
        forms = set()
        kinds = [short_form(x) for x in spoken]
        for a, b in zip(kinds, kinds[1:]):
            if a is not None:
                forms.add(a)
                assert a != b, spoken
        assert len(forms) >= 3
    asyncio.run(main())


_FORM_RX = [re.compile(re.escape(f).replace(r"\{c\}", "[a-z]+").replace(r"\{C\}", "[A-Z][a-z]+")
                       .replace(r"\{d\}", "(?:clockwise|counter-clockwise|a half turn)"))
            for f in phrasing.SHORT_FORMS]


def short_form(text):
    return next((k for k, rx in enumerate(_FORM_RX) if rx.fullmatch(text)), None)


def test_variety_never_repeats_back_to_back_and_is_deterministic():
    v, w = Variety(), Variety()
    seq = [v.pick("k", 4) for _ in range(200)]
    assert seq == [w.pick("k", 4) for _ in range(200)]
    assert all(a != b for a, b in zip(seq, seq[1:]))
    assert set(seq[:4]) == {0, 1, 2, 3}                     # all variants before any repeats
    assert [v.pick("one", 1) for _ in range(3)] == [0, 0, 0]


def test_every_pool_has_four_distinct_variants():
    pools = [getattr(cm, n) for n in dir(cm) if n.isupper() and isinstance(getattr(cm, n), tuple)
             and getattr(cm, n) and isinstance(getattr(cm, n)[0], str)]
    pools += list(cm.FRAMING_LINES.values())
    assert len(pools) > 25
    for p in pools:
        assert len(p) >= 4 and len(set(p)) == len(p), p


def test_repeated_recovery_lines_vary_and_get_short():
    async def main():
        h = Harness()
        await h.coach.handle(h.session.load_state(coloured("R U R' F2 D L B")))
        await settle()
        said = []
        for _ in range(3):                         # three drops within a minute
            mark = len(h.spoken())
            await h.coach.handle([{"type": "lost", "reason": "lost"}])
            await settle()
            said.append(h.spoken()[mark])
            await h.clock.advance(15)
        assert said[0] in cm.LOST
        assert said[1] in cm.LOST_SHORT and said[2] in cm.LOST_SHORT and said[1] != said[2]
        assert all(len(s) < 50 for s in said[1:])
        await h.clock.advance(120)                  # long after: the full, friendly line again
        mark = len(h.spoken())
        await h.coach.handle([{"type": "lost", "reason": "lost"}])
        await settle()
        assert h.spoken()[mark] in cm.LOST and h.spoken()[mark] != said[0]
    asyncio.run(main())


def test_reread_resume_lines_short_on_second_time():
    async def main():
        h = Harness()
        scr = coloured("R U R' F2 D L B U2")
        await h.coach.handle(h.session.load_state(scr))
        await settle()
        got = []
        for k in range(3):
            await h.coach.command("rescan")
            await settle()
            mark = len(h.spoken())
            await h.coach.handle(h.session.load_state(scr))
            await settle()
            got.append(h.spoken()[mark:])
            await h.clock.advance(20)
        assert got[0][0] in cm.RESUME
        assert any(s.startswith(tuple(p.split("{")[0] for p in cm.STILL_ON)) for s in got[0])
        for lines in got[1:]:
            assert lines[0] in cm.RESUME_SHORT
            # no step re-introduction after a quick short "got it again", straight to the move
            assert lines[1].startswith("Turn the side with the ")
        assert got[1][0] != got[2][0]
        rescans = [s for s in h.spoken() if s in cm.RESCAN + cm.RESCAN_SHORT]
        assert rescans[0] in cm.RESCAN and all(s in cm.RESCAN_SHORT for s in rescans[1:])
        assert all(a != b for a, b in zip(rescans, rescans[1:]))
        for s in h.spoken():
            assert not HOLD.search(s), s
    asyncio.run(main())


def test_undo_lines_vary_and_use_colours():
    async def main():
        h = Harness()
        await h.coach.handle(h.session.load_state(coloured("R U R' F2 D L B U2")))
        await settle()
        s = h.session
        nudges, moves = [], []
        for k in range(3):
            plan = s.next_move()[0]
            wrong = next(m for m in FACE_TURNS if m[0] != plan[0])
            s.undo = [phrasing_inverse(wrong)]       # what the tracker does after a wrong turn
            mark = len(h.spoken())
            await h.coach.handle([{"type": "off_track", "detected_moves": [wrong], "undo": list(s.undo)},
                                  s._move_event()])
            await settle()
            nudges.append(h.spoken()[mark])
            moves.append(h.spoken()[mark + 1])
            s.undo = []
            await h.clock.advance(10)
        assert nudges[0] in cm.UNDO and all(n in cm.UNDO_SHORT for n in nudges[1:])
        assert all(a != b for a, b in zip(nudges, nudges[1:]))
        for m in moves:
            assert m.startswith("Turn the side with the ") and not phrasing.POSITIONAL.search(m), m
    asyncio.run(main())


def phrasing_inverse(m):
    from cubevision.cube import invert
    return invert([m])[0]


def test_nags_and_celebrations_never_repeat_back_to_back():
    async def main():
        h = Harness(vision=True)
        await h.coach.handle(h.session.load_state(coloured("R U R' F2 D L B")))
        await h.coach.frame([])
        for _ in range(200):                        # cube out of view for a long time
            await h.clock.advance(1)
            await h.coach.frame([])
            await h.coach.tick()
        await settle()
        nags = [s for s in h.spoken() if s in cm.NO_CUBE]
        assert len(nags) >= 4 and all(a != b for a, b in zip(nags, nags[1:]))
        idle = [s for s in h.spoken() if s.startswith(cm.TAKE_TIME)]
        assert all(a != b for a, b in zip(idle, idle[1:]))
    asyncio.run(main())
