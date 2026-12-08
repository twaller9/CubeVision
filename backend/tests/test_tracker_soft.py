"""Soft move tracking (tracker.Session._on_track) under realistic vision noise, and the re-read
shortcut after losing track. Written after a real solve in which the old exact-match tracker
lost the cube 33 times in nine minutes and once declared it solved at the start of the last layer."""
import random

from cubevision.assemble import FaceObservation, observation_of
from cubevision.cube import FACES, FACE_TURNS, apply
from cubevision.solver.cfop import DEFAULT_SCHEME
from cubevision.tracker import Session
from test_coach import coloured

COLS = "WYROGB"


def noisy_views(state, rng, n_faces=2, p_sticker=0.08, p_blank=0.1, p_junk=0.04):
    """What vision gives for a real cube: a few faces, some stickers misread or unreadable, and
    now and then a face that is plain wrong (outline one sticker off, mid-turn, blur)."""
    out = []
    for f in rng.sample(FACES, n_faces):
        d = observation_of(state, f, rng.randrange(4))
        g = [list(r) for r in d["grid"]]
        junk = rng.random() < p_junk
        for r in range(3):
            for c in range(3):
                if (r, c) == (1, 1):
                    continue
                if junk and rng.random() < 0.5:
                    g[r][c] = rng.choice(COLS)
                elif rng.random() < p_sticker:
                    g[r][c] = rng.choice(COLS)
                elif rng.random() < p_blank:
                    g[r][c] = "?"
        out.append(FaceObservation.from_dict({"grid": g}))
    return out


def solving(state, level="2look"):
    """-> (session, the real cube in the session's solving frame: its moves apply to that)."""
    s = Session(scheme=dict(DEFAULT_SCHEME), level=level)
    s.load_state(state)
    assert s.phase == "solving"
    return s, s.actual_state()


def kinds(evs):
    return [e["type"] for e in evs if e["type"] in ("progress", "off_track", "lost", "solved", "step_done")]


def test_held_cube_with_noisy_vision_raises_no_alarm():
    rng = random.Random(1)
    s, state = solving(coloured([rng.choice(FACE_TURNS) for _ in range(20)]))
    got = []
    for _ in range(1500):                       # about two and a half minutes at 10 fps
        got += kinds(s.on_frame(noisy_views(state, rng)))
    assert got == [], got[:10]
    assert s.phase == "solving" and s.pos == 0 and not s.undo


def test_noisy_full_solve_finishes_only_when_the_cube_is_solved():
    for seed in (2, 3, 4):
        rng = random.Random(seed)
        s, real = solving(coloured([rng.choice(FACE_TURNS) for _ in range(20)]))
        frames = 0
        while s.phase == "solving" and frames < 6000:
            m, _ = s.next_move()
            real = apply(real, m)
            for _ in range(40):                 # the user turns, then we look for up to 4 s
                frames += 1
                evs = s.on_frame(noisy_views(real, rng))
                assert "lost" not in kinds(evs)
                if s.phase == "solved":
                    solved = s.states[-1]
                    assert real == solved, "declared solved before the cube was solved"
                if "progress" in kinds(evs) or "off_track" in kinds(evs):
                    break
        assert s.phase == "solved", (seed, s.pos, len(s.flat))
        assert s.stats.rescans == 0


def test_last_layer_is_not_finished_by_views_of_sides_that_do_not_change():
    """At the start of the last layer most sides already look finished. Seeing only those (or
    one misread top) must not run the plan to the end."""
    rng = random.Random(5)
    s, real = solving(coloured([rng.choice(FACE_TURNS) for _ in range(20)]))
    # do the plan up to the first last-layer step
    ll = next(i for i, st in enumerate(s.solution.steps) if st.phase in ("oll", "pll"))
    target = s.step_ends[ll - 1] if ll else 0
    guard = 0
    while s.pos < target:
        real = apply(real, s.next_move()[0])
        for _ in range(60):
            guard += 1
            if "progress" in kinds(s.on_frame(noisy_views(real, rng, p_sticker=0.02))):
                break
        assert guard < 5000 and not s.undo
    assert s.pos == target and s.phase == "solving"
    final = s.states[-1]
    centre = {final[i * 9 + 4]: FACES[i] for i in range(6)}
    bottom, top = s.colours["D"], s.colours["U"]
    for _ in range(400):
        # the bottom face exactly as it is, and a top face that already "looks solved" (a misread)
        fake_top = FaceObservation.from_dict(observation_of(final, centre[top], rng.randrange(4)))
        real_bottom = FaceObservation.from_dict(observation_of(real, centre[bottom], rng.randrange(4)))
        evs = s.on_frame([real_bottom] + ([fake_top] if rng.random() < 0.3 else []) + noisy_views(real, rng, 1))
        assert "solved" not in kinds(evs) and s.phase == "solving"


def test_stray_turns_are_followed_without_losing_track():
    rng = random.Random(6)
    for stray in (["R"], ["U2", "F'"], ["L", "D'", "B2"]):
        s, real = solving(coloured([rng.choice(FACE_TURNS) for _ in range(20)]))
        real = apply(real, stray)
        got = []
        for n in range(300):
            got += kinds(s.on_frame(noisy_views(real, rng, p_sticker=0.04)))
            if s.phase == "solving" and s.actual_state() == real:
                break                            # (three turns may be worked out in two goes)
        assert "off_track" in got and "lost" not in got, (stray, got)
        assert s.phase == "solving" and s.actual_state() == real, (stray, n, got)


def test_reread_after_lost_answers_from_the_old_cube_before_all_sides_are_seen():
    rng = random.Random(7)
    for moved in ([], ["F"]):
        s, believed = solving(coloured([rng.choice(FACE_TURNS) for _ in range(20)]))
        s.rescan("lost")
        assert s.phase == "scanning" and s.lost_state == believed
        real2 = apply(believed, moved)
        four = FACES[:4]                         # two sides are never shown: a full scan cannot finish
        for n in range(60):
            fs = rng.sample(four, 2)
            s.on_frame([FaceObservation.from_dict(observation_of(real2, f, rng.randrange(4))) for f in fs])
            if s.phase == "solving":
                break
        assert s.phase == "solving", moved
        assert s.actual_state() == real2 and n < 40
        assert s.stats.rescans == 1


def test_reread_far_from_the_old_cube_waits_for_the_full_scan():
    rng = random.Random(8)
    s, real = solving(coloured([rng.choice(FACE_TURNS) for _ in range(20)]))
    s.rescan("lost")
    far = apply(real, "R U F' D2 L B' U R2 F L'")
    for _ in range(80):                          # four sides only: the shortcut must not guess
        s.on_frame([FaceObservation.from_dict(observation_of(far, f, rng.randrange(4))) for f in rng.sample(FACES[:4], 2)])
    assert s.phase == "scanning"
    for _ in range(40):
        s.on_frame([FaceObservation.from_dict(observation_of(far, f, rng.randrange(4), with_up=True)) for f in rng.sample(FACES, 3)])
        if s.phase == "solving":
            break
    assert s.phase == "solving" and s.scanned_state is not None


def _to_last_layer(seed):
    rng = random.Random(seed)
    s, real = solving(coloured([rng.choice(FACE_TURNS) for _ in range(20)]), level="full")
    ll = next(i for i, st in enumerate(s.solution.steps) if st.phase == "pll")
    target = s.step_ends[ll - 1]
    guard = 0
    while s.pos < target:
        real = apply(real, s.next_move()[0])
        for _ in range(80):
            guard += 1
            if "progress" in kinds(s.on_frame(noisy_views(real, rng, p_sticker=0.02))):
                break
        assert guard < 8000 and not s.undo
    return s, real, rng


def test_user_who_finishes_the_last_step_alone_is_caught_up_with():
    """They know the algorithm and do the whole last step (a dozen turns) without waiting for the
    coach, then hold the finished cube up. Real case: the tracker sat on the step's first move."""
    for seed in (11, 12, 13):
        s, real, rng = _to_last_layer(seed)
        left = len(s.flat) - s.pos
        if left < 6:
            continue
        final = s.states[-1]
        got = []
        for n in range(120):                                   # the finished cube, seen from all round
            got += kinds(s.on_frame(noisy_views(final, rng, p_sticker=0.04)))
            if s.phase == "solved":
                break
        assert s.phase == "solved" and "lost" not in got and "off_track" not in got, (seed, left, got)
        assert n < 60, (seed, n)                               # within a few seconds, not after a long wait


def test_finished_cube_shown_from_one_side_only_is_still_recognised_but_needs_more_looks():
    s, real, rng = _to_last_layer(14)
    final = s.states[-1]
    cur = s.actual_state()
    # a side whose top row differs between where we think we are and the finished cube
    side = next(f for i, f in enumerate(FACES) if cur[i * 9:i * 9 + 9] != final[i * 9:i * 9 + 9] and f not in "UD")
    n_solved = None
    for n in range(200):
        s.on_frame([FaceObservation.from_dict(observation_of(final, side, rng.randrange(4)))])
        if s.phase == "solved":
            n_solved = n
            break
    assert n_solved is not None and n_solved >= 20            # one side alone: only after many consistent views


def test_no_run_ahead_from_a_few_lucky_views():
    s, real, rng = _to_last_layer(15)
    final = s.states[-1]
    cur = s.actual_state()
    side = next(f for i, f in enumerate(FACES) if cur[i * 9:i * 9 + 9] != final[i * 9:i * 9 + 9] and f not in "UD")
    for _ in range(40):
        # mostly the real cube; now and then one view that happens to look finished
        views = noisy_views(real, rng, p_sticker=0.04)
        if rng.random() < 0.1:
            views.append(FaceObservation.from_dict(observation_of(final, side, rng.randrange(4))))
        s.on_frame(views)
    assert s.phase == "solving" and s.actual_state() == real
