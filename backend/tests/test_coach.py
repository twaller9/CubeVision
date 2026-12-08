"""The coach end to end with fake TTS / LLM / clock: scan -> one move at a time -> solved,
recovery, barge-in, echo rejection, commands, and the hub's audio routing and mic gating."""
import asyncio
import random

import pytest

from cubevision import coach as coach_mod, phrasing
from cubevision.assemble import FaceObservation, observation_of
from cubevision.coach import Coach, is_noise, quick_intent
from cubevision.cube import FACES, FACE_TURNS, SOLVED, apply, centers
from cubevision.solver.cfop import DEFAULT_SCHEME, solve
from cubevision.tracker import Session


# ------------------------------------------------------------------ fakes
async def settle(n=60):
    for _ in range(n):
        await asyncio.sleep(0)


class FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.waiters = []

    def now(self):
        return self.t

    async def wait(self, event, timeout):
        if event.is_set():
            return True
        fut = asyncio.get_running_loop().create_future()
        entry = [self.t + timeout, fut]
        self.waiters.append(entry)
        evt = asyncio.ensure_future(event.wait())
        try:
            await asyncio.wait({evt, fut}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            evt.cancel()
            if entry in self.waiters:
                self.waiters.remove(entry)
        return event.is_set()

    async def advance(self, dt):
        self.t += dt
        for d, f in list(self.waiters):
            if d <= self.t and not f.done():
                f.set_result(None)
        await settle()


class FakeTTS:
    audio_format = "mp3"

    def __init__(self):
        self.calls = []

    async def synth(self, text, sid=None):
        self.calls.append(text)
        return b"ID3" + text.encode()

    def prefetch(self, text):
        pass

    def duration(self, audio, text):
        return 2.0


class FakeLLM:
    def __init__(self, chunks=None, tools=()):
        self.chunks = chunks or ["Because the cross ", "is the foundation. ", "Everything builds on it."]
        self.tools = list(tools)
        self.instructions = []

    async def stream(self, instructions, messages, tools=None):
        self.instructions.append(instructions)
        for c in self.chunks:
            await asyncio.sleep(0)
            yield ("text", c)
        for t in self.tools:
            yield ("tool", t, {})

    async def complete_json(self, instructions, prompt, schema, name="result"):
        return {"summary": "Great solve, under five minutes!", "tip": "Practise the cross on its own."}


class Harness:
    """A coach whose client plays audio instantly (acks speech_ended) unless `player` is off."""

    def __init__(self, level="2look", llm=None, player=True, vision=False):
        self.clock = FakeClock()
        self.session = Session(level=level)
        self.events = []          # (event, display_state at send time)
        self.player = player
        self.coach = Coach("t", self.session, self.send, tts=FakeTTS(), llm=llm or FakeLLM(),
                           clock=self.clock, vision_enabled=vision)

    async def send(self, events):
        disp = self.session.snapshot()["display_state"]
        for ev in events:
            self.events.append((ev, disp))
            if ev["type"] == "speech" and self.player:
                await self.coach.ack("speech_started", ev["id"])
                await self.coach.ack("speech_ended", ev["id"])

    def types(self):
        return [e["type"] for e, _ in self.events]

    def spoken(self):
        return [e["text"] for e, _ in self.events if e["type"] == "speech"]

    def of(self, t):
        return [e for e, _ in self.events if e["type"] == t]


def coloured(scr):
    return "".join(DEFAULT_SCHEME[c] for c in apply(SOLVED, scr))


def views(state, faces, rng, with_up=False):
    return [FaceObservation.from_dict(observation_of(state, f, rng.randrange(4), with_up)) for f in faces]


def turn(real, sess, move):
    """Apply a solving-frame move to the real cube (find the face by centre colour)."""
    colour = centers(sess.solution.start_state)[move[0]]
    face = next(f for f, c in centers(real).items() if c == colour)
    return apply(real, face + move[1:])


async def scan(h, real, rng):
    for f in FACES:
        await h.coach.frame(views(real, [f], rng, with_up=True))
    await settle()
    assert h.session.phase == "solving"


async def do_move(h, real, rng, move):
    """The user turns the real cube; the camera sees it until the tracker reacts."""
    real = turn(real, h.session, move)
    before = len(h.events)
    for _ in range(40):
        ev = await h.coach.frame(views(real, rng.sample(FACES, 2), rng))
        if ev:
            break
    await settle()
    return real, [e for e, _ in h.events[before:]]


# a line that tells the user how to hold the cube
HOLD = __import__("re").compile(r"\bhold (?:it|the cube) with\b|\bon (?:the )?top\b|\bon the bottom\b|"
                                r"facing you\b|\bin front\b.*\bfacing\b", __import__("re").I)


def check_step_done(h):
    for ev, disp in h.events:
        if ev["type"] == "step_done":
            st = h.session.solution  # stickers must be in their solved colour position
            assert all(disp[i] == disp[(i // 9) * 9 + 4] for i in ev["stickers"]), ev
            if ev["phase"] in ("cross", "f2l") and ev.get("title"):
                assert len(ev["stickers"]) >= 5


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------------ full flows
@pytest.mark.parametrize("level", ["2look", "full"])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_full_flow_one_move_at_a_time(seed, level):
    async def main():
        rng = random.Random(seed)
        h = Harness(level)
        real = coloured([rng.choice(FACE_TURNS) for _ in range(22)])
        await scan(h, real, rng)
        types = h.types()
        assert types.index("solution") < types.index("step") < types.index("move")
        assert h.session.snapshot()["display_state"] == h.session.solution.start_state
        guard = 0
        while h.session.phase == "solving":
            guard += 1
            assert guard < 200
            nm = h.session.next_move()
            snap = h.session.snapshot()
            assert snap["next"]["move"] == nm[0] and nm[1] == "plan"
            # the last move event shown is the move to do now
            assert h.of("move")[-1]["move"] == nm[0]
            real, new = await do_move(h, real, rng, nm[0])
            nt = [e["type"] for e in new]
            assert "progress" in nt, nt
            prog = next(e for e in new if e["type"] == "progress")
            assert prog["moves_done"] == [nm[0]]
            if h.session.phase == "solving":
                assert nt.count("move") == 1    # exactly one next move, never a list
        assert h.session.phase == "solved"
        assert "solved" in h.types()
        await settle(200)
        bd = h.session.snapshot()["breakdown"]
        assert bd["summary"] == "Great solve, under five minutes!" and bd["tip"]
        assert bd["total_moves"] == h.session.solution.total_moves and bd["mistakes"] == 0
        assert [p["phase"] for p in bd["phases"]][:2] == ["cross", "f2l"]
        assert sum(p["moves"] for p in bd["phases"]) == bd["total_moves"]
        titles = [p["title"] for p in bd["phases"]]
        assert [p["phase"] for p in bd["phases"]] == ["cross", "f2l", "oll", "pll"][:len(titles)]
        assert len(set(titles)) == len(titles) and titles[-1] == "Finish" and len(titles) == 4
        spoken = h.spoken()
        assert any("solved" in s.lower() for s in spoken)
        assert "Great solve, under five minutes!" in spoken
        assert any("cross" in s for s in spoken)
        for s in spoken:
            assert not phrasing.has_notation(s), s
            assert not HOLD.search(s), s
        # everything said about solving (all but the scan help) is free of positional words
        scan_lines = coach_mod.INTRO + coach_mod.SCAN_HALF + tuple(
            p.split("{")[0] for p in coach_mod.SCAN_MISSING + coach_mod.SCAN_HELP_MISSING)
        for s in spoken:
            if s != "Great solve, under five minutes!" and not s.startswith(scan_lines):
                assert not phrasing.POSITIONAL.search(s), s
        assert h.of("solution")[0]["orientation"]["rotation_from_scan"] is not None
        assert "orientation" in h.session.snapshot()
        check_step_done(h)
        dones = h.of("step_done")
        assert len(dones) == len(h.session.solution.steps)
        assert dones[0]["label"].endswith("cross")
    run(main())


def test_wrong_move_is_undone_then_plan_resumes():
    async def main():
        rng = random.Random(5)
        h = Harness()
        real = coloured([rng.choice(FACE_TURNS) for _ in range(20)])
        await scan(h, real, rng)
        plan = h.session.next_move()[0]
        pos = h.session.pos
        wrong = next(m for m in FACE_TURNS if m[0] not in (plan[0], "D") and m[0] != plan[0])
        real = turn(real, h.session, wrong)
        for _ in range(30):
            await h.coach.frame(views(real, FACES[:3], rng))
            if "off_track" in h.types():
                break
        await settle()
        off = h.of("off_track")[-1]
        assert off["detected_moves"] == [wrong]
        assert h.of("move")[-1]["kind"] == "undo"
        assert h.session.pos == pos
        assert any(s in coach_mod.UNDO for s in h.spoken())
        # display shows the cube as it really is (with the wrong turn)
        assert h.session.snapshot()["display_state"] == apply(h.session.states[pos], wrong)
        while h.session.undo:
            real, _ = await do_move(h, real, rng, h.session.next_move()[0])
        assert h.session.next_move() == (plan, "plan")
        assert h.of("move")[-1] == {"type": "move", "move": plan, "say": h.session.move_say(), "kind": "plan",
                                    "move_index": pos}
        while h.session.phase == "solving":
            real, _ = await do_move(h, real, rng, h.session.next_move()[0])
        await settle(200)
        bd = h.session.stats.breakdown
        assert bd["mistakes"] == 1 and bd["total_moves"] == h.session.solution.total_moves + 2
    run(main())


def test_over_turn_counts_the_planned_move():
    """Doing R2 when R was asked: credit R, undo only the extra quarter turn."""
    s = Session()
    rng = random.Random(9)
    real = coloured([rng.choice(FACE_TURNS) for _ in range(20)])
    s.load_state(real)
    plan = s.next_move()[0]
    if plan.endswith("2"):
        return
    pos = s.pos
    over = plan[0] + "2"
    real2 = apply(s.states[pos], over)
    for _ in range(10):
        s.on_frame([FaceObservation.from_dict(observation_of(real2, f, 0)) for f in FACES])
    assert s.pos == pos + 1 and len(s.undo) == 1 and s.undo[0][0] == plan[0]


def test_drop_lost_rescan_resumes():
    async def main():
        rng = random.Random(8)
        h = Harness()
        real = coloured([rng.choice(FACE_TURNS) for _ in range(20)])
        await scan(h, real, rng)
        for _ in range(6):                                  # some progress first
            real, _ = await do_move(h, real, rng, h.session.next_move()[0])
        await h.coach.handle([])                             # no-op
        # dropped and badly jumbled: nothing within three turns of the cube we knew explains it
        # (one to three stray turns are followed without losing track, see test_tracker_soft.py)
        real = apply(real, "R U2 F' D L2 B' R' U F2 L")
        for _ in range(150):
            await h.coach.frame(views(real, rng.sample(FACES, 3), rng))
            if h.session.phase == "scanning":
                break
        await settle()
        assert h.of("lost")[-1]["reason"] == "lost"
        assert h.session.snapshot()["display_state"] == "?" * 54
        assert h.spoken()[-1] in coach_mod.LOST
        n_solutions = len(h.of("solution"))
        await scan(h, real, rng)
        assert len(h.of("solution")) == n_solutions + 1
        assert any(s in coach_mod.RESUME for s in h.spoken()[-4:])
        assert not any("skip" in s.lower() for s in h.spoken())
        while h.session.phase == "solving":
            real, _ = await do_move(h, real, rng, h.session.next_move()[0])
        await settle(200)
        assert h.session.stats.breakdown["rescans"] == 1
        bd = h.session.stats.breakdown
        assert len({p["title"] for p in bd["phases"]}) == len(bd["phases"]) <= 4
        assert sum(p["moves"] for p in bd["phases"]) == bd["total_moves"]
        assert all(p["seconds"] >= 0 and p["moves"] > 0 for p in bd["phases"])
        check_step_done(h)
        for s in h.spoken():
            assert not phrasing.has_notation(s), s
    run(main())


def test_voice_commands_next_back_repeat():
    async def main():
        h = Harness()
        h.session.load_state(coloured("R U R' F2 D L B"))
        await h.coach.handle(h.session.cmd_repeat())
        await settle()
        flat = h.session.flat
        await h.coach.user_said("next")
        await settle()
        assert h.session.pos == 1 and h.of("progress")[-1]["moves_done"] == [flat[0]]
        assert h.of("move")[-1]["move"] == flat[1]
        await h.coach.user_said("Okay, done.")
        await settle()
        assert h.session.pos == 2
        await h.coach.user_said("go back")
        await settle()
        assert h.session.pos == 1 and h.of("move")[-1]["move"] == flat[1]
        n = len(h.of("move"))
        await h.coach.user_said("Say that again?")
        await settle()
        assert len(h.of("move")) == n + 1 and h.of("move")[-1]["move"] == flat[1]
        # a repeat is said in the clearest full form
        assert h.spoken()[-1].startswith(phrasing.say_move(flat[1], h.session.colours, True)[:-1])
        assert len(h.coach.llm.instructions) == 0      # all fast-path, no LLM
    run(main())


def test_barge_in_stops_audio_and_answers():
    async def main():
        h = Harness(player=False)          # audio "plays" until the clock runs out
        h.session.load_state(coloured("R U R' F2 D L B"))
        await h.coach.handle(h.session.cmd_repeat())
        await settle()
        assert h.coach.playing is not None and h.coach.voice_state == "speaking"
        await h.coach.ack("speech_started", h.coach.playing.id)
        await h.coach.on_partial("why do I need")
        await settle()
        assert "stop_audio" in h.types() and h.coach.voice_state == "hearing"
        assert h.coach.playing is None and not h.coach.queue
        await h.coach.on_final("Why do I need to do that?")
        await settle()
        tr = h.of("transcript")
        assert tr[-1]["final"] is True and tr[0]["final"] is False
        sp = h.of("speech")
        answers = [e for e in sp if e["kind"] == "answer"]
        assert answers and answers[0]["text"] == "Because the cross is the foundation."
        assert answers[0]["audio_b64"]
        # context given to the LLM: plain words, current step and next move
        ctx = h.coach.llm.instructions[-1]
        assert "Next move: Turn the" in ctx and "cross" in ctx
        # play out the rest: the second sentence, then the reminder of the current move
        for _ in range(6):
            await h.clock.advance(5)
        texts = [e["text"] for e in h.of("speech")]
        assert "Everything builds on it." in texts
        assert any(texts[-1].startswith(p + "turn the side with the") for p in coach_mod.READY), texts[-1]
        assert h.session.stats.questions == 1
    run(main())


def test_llm_tool_call_acts():
    async def main():
        h = Harness(llm=FakeLLM(chunks=[], tools=["rescan"]))
        h.session.load_state(coloured("R U R' F2 D L B"))
        await h.coach.user_said("oops I knocked it on the floor and it's all messed up")
        await settle(100)
        assert h.session.phase == "scanning" and h.of("lost")[-1]["reason"] == "rescan"
    run(main())


def test_echo_rejection():
    async def main():
        h = Harness(player=False)
        line = "Turn the side with the red centre clockwise, as if you were looking straight at that side."
        from cubevision.coach import Line
        h.coach.enqueue(Line(line))
        await settle()
        await h.coach.ack("speech_started", h.coach.playing.id)
        assert h.coach.is_echo("turn the side with the red")
        await h.coach.on_partial("turn the side with the red centre")
        await h.coach.on_final("the red centre clockwise as if you were looking")
        await settle()
        assert "stop_audio" not in h.types() and "transcript" not in h.types()
        await h.coach.ack("speech_ended", h.coach.playing.id)
        await settle()
        await h.clock.advance(1.0)
        assert h.coach.is_echo("looking straight at that side")    # still within the echo window
        await h.clock.advance(3.0)
        assert not h.coach.is_echo("looking straight at that side")
        assert not h.coach.is_echo("what does the red one do")
        assert is_noise("um") and is_noise("  ") and is_noise("a.") and not is_noise("next")
    run(main())


def test_new_move_supersedes_stale_instructions():
    async def main():
        h = Harness(player=False)
        h.session.load_state(coloured("R U R' F2 D L B U2 R2"))
        await h.coach.handle(h.session.cmd_repeat())
        await settle()
        first = h.coach.playing.id
        for _ in range(3):        # user does three moves while the coach is still talking
            await h.coach.handle(h.session.cmd_next())
        await settle()
        instr = [q for q in h.coach.queue if q.group == "instruction"]
        assert len(instr) <= 1
        assert h.coach.playing is None or h.coach.playing.id != first
        await h.clock.advance(10)
        await h.clock.advance(10)
        said = h.spoken()
        pos = h.session.pos
        assert said[-1] in (h.coach.plan_move_text(pos), h.coach.full_move_text(explain=True))
        # the intermediate moves' instructions were dropped, not read out
        assert h.coach.plan_move_text(1) not in said
    run(main())


def test_idle_resay_once_and_scan_help():
    async def main():
        h = Harness(vision=True)
        await h.coach.frame([])                 # camera on, nothing seen
        await settle()
        assert any(s in coach_mod.INTRO for s in h.spoken())
        for _ in range(10):
            await h.clock.advance(1)
            await h.coach.frame([])
            await h.coach.tick()
        await settle()
        assert any(s in coach_mod.SCAN_HELP_NONE for s in h.spoken())
        n = len(h.spoken())
        for _ in range(5):                      # not repeated within 20 s
            await h.clock.advance(1)
            await h.coach.frame([])
            await h.coach.tick()
        assert len(h.spoken()) == n
        # solving, user idle on a move: one reminder, then quiet
        h.session.load_state(coloured("R U R' F2 D L B"))
        await h.coach.handle(h.session.cmd_repeat())
        rng = random.Random(1)
        st = h.session.actual_state()
        for _ in range(30):
            await h.clock.advance(1)
            await h.coach.frame(views(st, ["F"], rng))   # cube in view, nothing changes
            await h.coach.tick()
        await settle()
        nudges = [s for s in h.spoken() if any(s.startswith(p + " ") for p in coach_mod.TAKE_TIME)]
        assert len(nudges) == 1
    run(main())


def test_no_cube_prompt_rate_limited():
    async def main():
        h = Harness(vision=True)
        h.session.load_state(coloured("R U R' F2 D L B"))
        await h.coach.handle(h.session.cmd_repeat())
        for _ in range(45):
            await h.clock.advance(1)
            await h.coach.frame([])                 # frames, but no cube in them
            await h.coach.tick()
        await settle()
        prompts = [s for s in h.spoken() if s in coach_mod.NO_CUBE]
        assert 1 <= len(prompts) <= 3
    run(main())


def test_quick_intents():
    assert quick_intent("Next.") == "next" and quick_intent("okay next one") == "next"
    assert quick_intent("I did it!") == "next" and quick_intent("repeat that please") == "repeat"
    assert quick_intent("Go back.") == "back" and quick_intent("start over") == "reset"
    assert quick_intent("why is the next one like that") is None


# ------------------------------------------------------------------ language
COLS = {"U": "Y", "D": "W", "F": "G", "B": "B", "R": "R", "L": "O"}


def test_no_notation_or_position_in_any_move_or_step_line():
    for m in FACE_TURNS:
        texts = [phrasing.say_move(m, COLS, True), phrasing.say_move(m, COLS, True, explain=True),
                 phrasing.short_move(m, COLS), phrasing.short_move(m)]
        texts += [phrasing.say_move(m, COLS, False, form=k) for k in range(len(phrasing.SHORT_FORMS))]
        for s in texts:
            assert not phrasing.has_notation(s), s
            assert not phrasing.POSITIONAL.search(s), s
            assert phrasing.colour_name(COLS[m[0]]) in s.lower() or s.startswith("one side"), s
        assert phrasing.say_move(m, COLS, True).startswith("Turn the side with the ")
    rng = random.Random(4)
    for level in ("2look", "full"):
        for _ in range(8):
            sol = solve(coloured([rng.choice(FACE_TURNS) for _ in range(25)]), level=level)
            c = centers(sol.start_state)
            for k, st in enumerate(sol.steps):
                texts = [phrasing.step_title(st, c, 1), phrasing.step_why(st, c), phrasing.step_name(st, c),
                         phrasing.phase_title(st.phase, c), phrasing.colour_rules(c)]
                for v in range(4):
                    texts += [phrasing.step_intro(st, c, 2, False, False, variant=v),
                              phrasing.step_done_line(st, c, 1, variant=v),
                              phrasing.step_done_line(st, c, 1, True, variant=v), phrasing.skip_line(st, c, v)]
                texts.append(phrasing.step_intro(st, c, 1, True, k == 0))
                for text in texts:
                    assert not phrasing.has_notation(text), text
                    assert not phrasing.POSITIONAL.search(text), text
    assert phrasing.has_notation("then do R' U") and phrasing.has_notation("the OLL case")
    assert not phrasing.has_notation(phrasing.scrub("Do R U R' and then the PLL"))
    assert phrasing.scrub("Do R U'", COLS) == "Do the red side clockwise the yellow side counter-clockwise"
    assert not hasattr(phrasing, "hold_line")


def test_direction_words():
    assert phrasing.say_move("R", COLS) == "Turn the side with the red centre clockwise."
    assert phrasing.say_move("B'", COLS) == "Turn the side with the blue centre counter-clockwise."
    assert phrasing.say_move("U2", COLS) == "Turn the side with the yellow centre a half turn, either way."
    assert phrasing.say_move("F", COLS, explain=True) == \
        "Turn the side with the green centre clockwise, as if you were looking straight at that side."
    assert phrasing.say_move("L'", COLS, False, form=0) == "Now the orange side, counter-clockwise."
    assert phrasing.say_move("D2", COLS, False, form=1) == "White side, a half turn."
    # the words match what the move does: each face of the net is drawn as seen from outside,
    # so a clockwise turn (looking straight at it) takes its top-left sticker to the top-right
    labels = "".join(chr(0x100 + i) for i in range(54))
    for face in FACES:
        base = FACES.index(face) * 9
        for suffix, dest in (("", 2), ("'", 6), ("2", 8)):
            m = face + suffix
            assert apply(labels, m)[base + dest] == labels[base], m
            word = phrasing.direction(m)
            assert word == {"": "clockwise", "'": "counter-clockwise", "2": "a half turn"}[suffix]
            for form in range(len(phrasing.SHORT_FORMS)):
                said = phrasing.say_move(m, COLS, False, form=form)
                assert said.rstrip(".").endswith(word), said
                assert ("counter" in said) == (suffix == "'"), said


# ------------------------------------------------------------------ hub: routing + mic gating
class FakeWS:
    def __init__(self):
        self.sent = []

    async def send_json(self, m):
        self.sent.append(m)


class FakeSTT:
    def __init__(self):
        self.fed = []

    async def feed(self, pcm):
        self.fed.append(pcm)


def test_audio_only_to_selected_output_and_mic_gating():
    from cubevision.server import Hub

    async def main():
        hub = Hub(tts=FakeTTS(), stt_key="test")
        dev, view = FakeWS(), FakeWS()
        hub.devices["r"], hub.viewers["r"] = {dev}, {view}
        speech = {"type": "speech", "id": 1, "text": "hi", "kind": "coach", "interrupt": False,
                  "audio_b64": "AAAA", "audio_format": "mp3"}
        await hub.emit("r", [dict(speech)])
        assert "audio_b64" in view.sent[-1]["events"][0] and "audio_b64" not in dev.sent[-1]
        await hub.set_settings("r", {"voice_output": "glasses"})
        assert dev.sent[-1] == {"type": "settings", "settings": {"voice_output": "glasses", "mic_source": "glasses",
                                                                 "level": "full", "mic": "on", "stt": "local",
                                                                 "tts": "local", "llm": "local"}}
        await hub.emit("r", [dict(speech)])
        assert "audio_b64" in dev.sent[-1] and "audio_b64" not in view.sent[-1]["events"][0]
        snap = view.sent[-1]["snapshot"]
        assert snap["settings"]["voice_output"] == "glasses"
        assert snap["clients"] == {"device": True, "camera": False, "device_mic": False, "viewers": 1}
        assert snap["voice"]["tts"] and not snap["voice"]["llm"]
        # mic: only the selected side reaches speech-to-text
        stt = hub.stt["r"] = FakeSTT()
        await hub.audio("r", b"web", "web")
        await hub.audio("r", b"glasses", "glasses")
        assert stt.fed == [b"glasses"]
        await hub.set_settings("r", {"mic_source": "web"})
        await hub.audio("r", b"glasses2", "glasses")
        await hub.audio("r", b"web2", "web")
        assert stt.fed == [b"glasses", b"web2"]
        await hub.set_settings("r", {"mic_source": "bogus"})
        assert hub.get_settings("r")["mic_source"] == "web"
    run(main())


def test_simulator_drop_and_rescan_and_undo():
    from fastapi.testclient import TestClient
    from cubevision.server import app, hub
    import time

    c = TestClient(app)
    r = c.post("/api/simd/simulate", json={"action": "scramble", "moves": "R U R' F2 D L B2 U'"}).json()
    assert r["snapshot"]["phase"] == "solving" and r["snapshot"]["next"]["kind"] == "plan"
    for _ in range(3):
        c.post("/api/simd/simulate", json={"action": "next_move"})
    r = c.post("/api/simd/simulate", json={"action": "wrong_move"}).json()
    types = [e["type"] for e in r["events"]]
    if "off_track" in types:
        assert r["snapshot"]["next"]["kind"] == "undo"
        for _ in range(4):
            r = c.post("/api/simd/simulate", json={"action": "next_move"}).json()
            if r["snapshot"]["next"]["kind"] == "plan":
                break
        assert r["snapshot"]["next"]["kind"] == "plan"
    elif "lost" in types:        # the wrong turn wasn't identifiable from the views: re-read it
        r = c.post("/api/simd/simulate", json={"action": "show_all"}).json()
    assert r["snapshot"]["phase"] == "solving"
    r = c.post("/api/simd/simulate", json={"action": "drop"}).json()
    types = [e["type"] for e in r["events"]]
    assert "lost" in types or "off_track" in types
    if "lost" in types:
        assert r["snapshot"]["phase"] == "scanning"
        # re-read the dropped cube, synchronously this time
        hub.session("simd")
        r = c.post("/api/simd/simulate", json={"action": "show_all"}).json()
        assert r["snapshot"]["phase"] == "solving"
    for _ in range(150):
        r = c.post("/api/simd/simulate", json={"action": "next_move"}).json()
        if r["snapshot"]["phase"] == "solved":
            break
    assert r["snapshot"]["phase"] == "solved"
    assert r["snapshot"]["breakdown"]["total_moves"] > 0
    r = c.post("/api/simd/say", json={"text": "next"}).json()
    assert r["phase"] == "solved"


def test_level_change_replans_from_current_position():
    from cubevision.server import Hub

    async def main():
        hub = Hub()
        view = FakeWS()
        hub.viewers["lv"] = {view}
        c = hub.coach("lv")
        assert c.session.level == "full"                     # the default: one step each
        await hub.set_settings("lv", {"level": "2look"})
        await c.handle(c.session.load_state(coloured("R U R' F2 D L B U2 R2 F'")))
        for _ in range(3):
            await c.command("next")
        state = c.session.actual_state()
        await hub.set_settings("lv", {"level": "full"})
        await settle()
        assert c.session.level == "full" and c.session.solve_reason == "level"
        assert c.session.actual_state() == state and c.session.pos == 0
        types = [e["type"] for m in view.sent for e in m["events"]]
        assert "settings" in types and types.count("solution") >= 2
        assert not any(s["phase"] == "oll" and s["title"].startswith("Orient") for s in c.session.steps_view())
    run(main())


def test_llm_context_has_accurate_move_log():
    """Regression: after an undone mistake and then a correct move, the context must say the
    last move was the one asked for (and what it was working towards)."""
    async def main():
        rng = random.Random(5)
        h = Harness()
        real = coloured([rng.choice(FACE_TURNS) for _ in range(20)])
        await scan(h, real, rng)
        plan = h.session.next_move()[0]
        wrong = next(m for m in FACE_TURNS if m[0] not in (plan[0], "D"))
        real = turn(real, h.session, wrong)
        for _ in range(30):
            await h.coach.frame(views(real, FACES[:3], rng))
            if "off_track" in h.types():
                break
        while h.session.undo:
            real, _ = await do_move(h, real, rng, h.session.next_move()[0])
        real, _ = await do_move(h, real, rng, plan)
        assert h.session.phase == "solving" and h.session.cur_step == 0
        ctx = h.coach.describe()
        log = ctx[ctx.index("Move log"):]
        lines = [l for l in log.splitlines() if l[:1].isdigit()]
        cols = h.session.colours
        assert "A MISTAKE" in lines[0] and phrasing.short_move(wrong, cols) in lines[0]
        assert "AN UNDO" in lines[1]
        assert lines[-1].startswith(f"{len(lines)}. turned {phrasing.short_move(plan, cols)}: ASKED FOR")
        assert "white cross" in lines[-1] and "edge home" in lines[-1]
        assert "The last move was exactly the move I asked for" in ctx
        assert "never say a move was wrong" in h.coach_prompt().lower()
    Harness.coach_prompt = lambda self: __import__("cubevision.coach", fromlist=["x"]).SYSTEM_PROMPT
    run(main())


def test_fuzzy_late_echo_is_ignored():
    async def main():
        h = Harness()
        from cubevision.coach import Line
        h.coach.enqueue(Line("Turn the side with the red centre clockwise."))
        await settle()
        assert h.coach.playing is None             # played and ended
        await h.clock.advance(2.8)                 # laptop speaker echo arrives late...
        garbled = "turn the site with the read centra clockwise"   # ...and misheard
        assert h.coach.is_echo(garbled)
        await h.coach.on_partial(garbled)
        await h.coach.on_final(garbled)
        await settle()
        assert "transcript" not in h.types()
        await h.clock.advance(0.5)                 # past the 3 s window
        assert not h.coach.is_echo(garbled)
        assert not h.coach.is_echo("why do I turn it up")
    run(main())


def test_reset_line_is_one_natural_sentence():
    async def main():
        h = Harness()
        await h.coach.command("reset")
        await settle()
        line = h.spoken()[-1]
        assert line in coach_mod.RESET and "Hi" not in line
    run(main())
