"""Move tracking when vision names the sides wrongly, and turns that are not mistakes.

Written after a real solve (loc, 2026-12-08) with 31 "undo that" prompts, of which the user had
made about seven turns off the plan (most of them obeying earlier false prompts). What went wrong:

* The orange side, in the shadow of the hands, was read with a red centre in a fifth of the
  frames. Vision names the sides of a frame together, so the whole frame came out as the cube
  turned half way round (orange called red, blue called green). The tracker scored those views
  against the red and the green side, which it never sees, and the cube that explains "the red
  side now has orange's top row" is the one after a half turn of the top.
* Orange stickers on such a side read as red, one at a time.
* A half turn made as two quarter turns, and a move seen done a moment too early, were called
  wrong turns.
"""
import random

from cubevision.assemble import FaceObservation, observation_of
from cubevision.cube import FACES, FACE_TURNS, OPPOSITE, apply, invert
from cubevision.solver.cfop import DEFAULT_SCHEME
from test_coach import coloured
from test_tracker_soft import kinds, noisy_views, solving

OPP_COLOUR = {DEFAULT_SCHEME[f]: DEFAULT_SCHEME[OPPOSITE[f]] for f in FACES}


def frame(state, faces, rng, mirrored=False, hints=True, red_for_orange=0.0):
    """One camera frame of `faces` of the cube `state` (solving frame), as vision reports it.
    `mirrored`: named as the cube turned half way round the up/down axis (side centres and
    neighbours are their opposites; the stickers are what they are). `red_for_orange`: chance
    that an orange sticker reads red."""
    cols = {f: state[i * 9 + 4] for i, f in enumerate(FACES)}
    keep = {cols["U"], cols["D"]}
    out = []
    for f in faces:
        d = observation_of(state, f, rng.randrange(4), with_neighbors=hints)
        g = [list(r) for r in d["grid"]]
        for r in range(3):
            for c in range(3):
                if (r, c) != (1, 1) and g[r][c] == "O" and rng.random() < red_for_orange:
                    g[r][c] = "R"
        if mirrored:
            if g[1][1] not in keep:
                g[1][1] = OPP_COLOUR[g[1][1]]
            if hints:
                d["neighbors"] = {k: (v if v in keep else OPP_COLOUR[v]) for k, v in d["neighbors"].items()}
        d["grid"] = g
        out.append(FaceObservation.from_dict(d))
    return out


def start(seed, level="2look"):
    rng = random.Random(seed)
    s, real = solving(coloured([rng.choice(FACE_TURNS) for _ in range(20)]), level=level)
    return s, real, rng


def test_frames_named_half_way_round_raise_no_alarm():
    """Top, front and right in view; every other frame names front and right as back and left."""
    for seed in (1, 2, 3):
        s, real, rng = start(seed)
        got = []
        for n in range(400):
            got += kinds(s.on_frame(frame(real, "UFR", rng, mirrored=n % 2 == 1, hints=n % 3 != 0)))
        assert got == [] and s.pos == 0 and not s.undo, (seed, got[:5])
        assert s.poor_frames == 0


def test_orange_read_as_red_on_a_side_raises_no_alarm():
    for seed in (4, 5):
        s, real, rng = start(seed)
        got = []
        for n in range(400):
            got += kinds(s.on_frame(frame(real, rng.sample("UFRBL", 2), rng, mirrored=n % 4 == 0,
                                          red_for_orange=0.5)))
        assert got == [] and s.pos == 0, (seed, got[:5])


def test_plan_is_followed_through_mislabelled_frames():
    """The whole solve with a third of the frames named half way round and orange often red:
    every move is seen, none is called wrong."""
    s, real, rng = start(6, level="full")
    got = []
    guard = 0
    while s.phase == "solving":
        real = apply(real, s.next_move()[0])
        pos = s.pos
        for _ in range(60):
            guard += 1
            ev = kinds(s.on_frame(frame(real, rng.sample(FACES, 3), rng, mirrored=rng.random() < 0.33,
                                        hints=rng.random() < 0.6, red_for_orange=0.3)))
            got += ev
            if s.pos > pos or s.phase != "solving":
                break
        assert guard < 6000 and (s.pos > pos or s.phase == "solved"), (s.pos, got[-5:])
    assert s.phase == "solved" and "off_track" not in got and "lost" not in got
    assert s.stats.mistakes == 0


def test_top_turn_direction_is_read_from_the_top_side_alone():
    """Only the top is in view, with its neighbours known (the usual close look): a turn of the top
    the wrong way round is told from the right one."""
    hit = 0
    for seed in range(7, 40):
        s, real, rng = start(seed)
        m = s.next_move()[0]
        if m[0] != "U" or m.endswith("2"):
            continue
        hit += 1
        wrong = invert([m])[0]
        real = apply(real, wrong)
        events = []
        for _ in range(40):
            events += s.on_frame(frame(real, "U", rng))
        off = [e for e in events if e["type"] == "off_track"]
        assert off and off[0]["detected_moves"] == [wrong] and s.pos == 0, (seed, events)
    assert hit


def test_half_turn_made_as_two_quarter_turns_is_not_a_wrong_turn():
    hit = 0
    for seed in range(40, 90):
        s, real, rng = start(seed)
        m = s.next_move()[0]
        if not m.endswith("2"):
            continue
        hit += 1
        q = m[0] + rng.choice(["", "'"])
        half = apply(real, q)
        got = []
        for _ in range(40):                                  # they stop half way for a few seconds
            got += kinds(s.on_frame(frame(half, rng.sample(FACES, 3), rng)))
        assert got == [] and s.pos == 0 and not s.undo and s.stats.mistakes == 0, (seed, m, got)
        assert s.poor_frames < 5                              # and the cube is not "lost" meanwhile
        done = apply(half, q)
        for _ in range(40):
            got += kinds(s.on_frame(frame(done, rng.sample(FACES, 3), rng)))
            if s.pos:
                break
        assert got == ["progress"] and s.pos == 1, (seed, m, got)
        if hit >= 5:
            break
    assert hit


def test_last_move_taken_back_is_a_step_back_not_a_mistake():
    """Also what a move seen done a moment too early looks like when the cube is seen again."""
    for seed in (90, 91, 92):
        s, real, rng = start(seed, level="full")
        while s.pos < 2 or s.pos - (s.step_ends[s.cur_step - 1] if s.cur_step else 0) < 1:
            real = apply(real, s.next_move()[0])
            for _ in range(60):
                if "progress" in kinds(s.on_frame(frame(real, rng.sample(FACES, 3), rng))):
                    break
        pos, last = s.pos, s.flat[s.pos - 1]
        real = apply(real, invert([last]))
        events = []
        for _ in range(60):
            events += s.on_frame(frame(real, rng.sample(FACES, 3), rng))
            if s.pos != pos:
                break
        assert s.pos == pos - 1 and not s.undo and s.stats.mistakes == 0, (seed, events)
        assert "off_track" not in [e["type"] for e in events]
        assert events[-1]["type"] == "move" and events[-1]["move"] == last and events[-1]["kind"] == "plan"


def test_a_real_wrong_turn_is_still_caught_through_mislabelled_frames():
    for seed in (93, 94, 95):
        s, real, rng = start(seed)
        nxt = s.next_move()[0]
        wrong = next(m for m in FACE_TURNS if m[0] not in (nxt[0], OPPOSITE[nxt[0]]) and not m.endswith("2"))
        real = apply(real, wrong)
        events = []
        for n in range(80):
            events += s.on_frame(frame(real, rng.sample(FACES, 3), rng, mirrored=n % 3 == 0, red_for_orange=0.3))
            if s.undo:
                break
        assert s.undo == invert([wrong]), (seed, wrong, [e["type"] for e in events])


def test_noisy_views_without_hints_behave_as_before():
    s, real, rng = start(96)
    got = []
    for _ in range(600):
        got += kinds(s.on_frame(noisy_views(real, rng)))
    assert got == []
