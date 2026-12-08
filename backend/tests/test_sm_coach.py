"""State-machine repros for the coach (speech queue, turn-taking, LLM answers, post-solve).

Every test here reproduced a bug found in the state-machine audit (see STATE_MACHINES.md); they
were xfail(strict=True) until the fixes landed and now guard against regressions.
"""
import asyncio

import pytest

from cubevision.coach import NO_CAMERA, Line
from test_coach import FakeTTS, Harness, coloured, settle


# ------------------------------------------------------------------ gated fakes
class GatedTTS(FakeTTS):
    """synth() of a text in `slow` blocks until `gate` is set (a slow ElevenLabs request)."""

    def __init__(self, slow=()):
        super().__init__()
        self.slow = set(slow)
        self.gate = asyncio.Event()

    async def synth(self, text, sid=None):
        if text in self.slow:
            await self.gate.wait()
        return await super().synth(text, sid)


class GatedLLM:
    """Streams `before`, then waits for `gate`, then streams `after` and the tool calls."""

    def __init__(self, before=(), after=(), tools=()):
        self.before, self.after, self.tools = list(before), list(after), list(tools)
        self.gate = asyncio.Event()
        self.instructions = []

    async def stream(self, instructions, messages, tools=None):
        self.instructions.append(instructions)
        for c in self.before:
            await asyncio.sleep(0)
            yield ("text", c)
        await self.gate.wait()
        for c in self.after:
            await asyncio.sleep(0)
            yield ("text", c)
        for t in self.tools:
            yield ("tool", t, {})

    async def complete_json(self, instructions, prompt, schema, name="result"):
        await self.gate.wait()
        return {"summary": "OLD SOLVE SUMMARY, great job.", "tip": "Practise the cross."}


def spoken_after(h, idx):
    return [e["text"] for e, _ in h.events[idx:] if e["type"] == "speech"]


def index_of(h, typ):
    return max(i for i, (e, _) in enumerate(h.events) if e["type"] == typ)


INSTR_A = "Turn the side with the red centre clockwise."
INSTR_B = "Now the yellow side, counter-clockwise."


# ------------------------------------------------------------------ SM-2: hidden "synthesising" state
def test_barge_in_during_tts_synthesis_still_plays_the_line():
    async def main():
        h = Harness(player=False)
        h.coach.tts = GatedTTS(slow=[INSTR_A])
        h.coach.enqueue(Line(INSTR_A, group="instruction"))
        await settle()                       # worker popped the line and waits for TTS
        assert h.coach.playing is None and not h.coach.queue
        await h.coach.on_partial("hold on what do you mean")     # the user starts talking
        h.coach.tts.gate.set()               # TTS returns
        await settle()
        assert INSTR_A not in h.spoken(), "coach talked over the user with a line from before the barge-in"
    asyncio.run(main())


@pytest.mark.parametrize("newer", ["instruction", "interrupt"])
def test_stale_instruction_in_synthesis_is_not_superseded(newer):
    async def main():
        h = Harness(player=False)
        h.coach.tts = GatedTTS(slow=[INSTR_A])
        h.coach.enqueue(Line(INSTR_A, group="instruction"))
        await settle()
        if newer == "instruction":
            h.coach.enqueue(Line(INSTR_B, group="instruction"))      # the user already did move A
        else:
            h.coach.enqueue(Line("I lost track of the cube there.", kind="nudge", interrupt=True))
        h.coach.tts.gate.set()
        await settle()
        assert INSTR_A not in h.spoken(), "stale instruction was read out in full before the newer line"
    asyncio.run(main())


# ------------------------------------------------------------------ SM-4/5/6: LLM answer in flight
def test_barge_in_does_not_cancel_streaming_answer():
    async def main():
        llm = GatedLLM(before=["Because the cross comes first. "], after=["Then the corners go in. "])
        h = Harness(player=False, llm=llm)
        await h.coach.user_said("why do we start with the cross?")
        await settle()
        assert h.coach.playing and h.coach.playing.line.text == "Because the cross comes first."
        await h.coach.on_partial("wait hold on a second")       # barge-in while the answer streams
        await settle()
        cut = index_of(h, "stop_audio")
        llm.gate.set()                                          # the rest of the old answer arrives
        await settle()
        assert spoken_after(h, cut) == [], "old answer kept talking after the barge-in"
    asyncio.run(main())


def test_quick_command_during_answer_double_advances():
    async def main():
        llm = GatedLLM(after=["Yes, that's the right way. "], tools=["next"])
        h = Harness(llm=llm)
        h.session.load_state(coloured("R U R' F2 D L B"))
        await h.coach.user_said("am I holding it the right way?")
        await settle()
        await h.coach.user_said("next")                          # fast path, while the LLM is thinking
        await settle()
        assert h.session.pos == 1
        llm.gate.set()
        await settle()
        assert h.session.pos == 1, "the stale answer's 'next' tool skipped a move the user never did"
    asyncio.run(main())


@pytest.mark.parametrize("action", ["reset", "rescan"])
def test_answer_in_flight_survives_reset(action):
    async def main():
        llm = GatedLLM(after=["The yellow and green corner goes in next. "])
        h = Harness(llm=llm)
        h.session.load_state(coloured("R U R' F2 D L B"))
        await h.coach.user_said("which piece am I working on?")
        await settle()
        await h.coach.command(action)
        await settle()
        mark = index_of(h, "reset" if action == "reset" else "lost")
        llm.gate.set()
        await settle()
        assert "The yellow and green corner goes in next." not in spoken_after(h, mark)
    asyncio.run(main())


# ------------------------------------------------------------------ SM-7: post-solve summary
async def _solve_by_voice(h):
    h.session.load_state(coloured("R U R' F2"))
    for _ in range(200):
        if h.session.phase != "solving":
            break
        await h.coach.command("next")
        await settle()
    assert h.session.phase == "solved"


def test_summary_spoken_after_reset():
    async def main():
        llm = GatedLLM()
        h = Harness(llm=llm)
        await _solve_by_voice(h)
        await h.coach.command("reset")          # "start over" right after solving (encore)
        await settle()
        mark = index_of(h, "reset")
        llm.gate.set()
        await settle(200)
        assert h.session.phase == "scanning"
        assert not any("OLD SOLVE SUMMARY" in t for t in spoken_after(h, mark))
    asyncio.run(main())


# ------------------------------------------------------------------ SM-1: playback acks with string ids
@pytest.mark.parametrize("kind", ["speech_ended", "speech_started"])
def test_ack_with_string_id_from_phone(kind):
    async def main():
        h = Harness(player=False)
        h.coach.enqueue(Line(INSTR_A))
        await settle()
        p = h.coach.playing
        assert p is not None
        deadline = p.deadline
        await h.coach.ack(kind, str(p.id))      # what AudioBridge.kt:204/230 sends
        await settle()
        if kind == "speech_ended":
            assert h.coach.playing is None, "speech_ended from the phone was ignored"
        else:
            assert p.started is not None and p.deadline != deadline, "speech_started from the phone was ignored"
    asyncio.run(main())


# ------------------------------------------------------------------ SM-8: barge-in after the server's deadline
def test_barge_in_after_deadline_sends_no_stop_audio():
    async def main():
        h = Harness(player=False)               # client playing, acks lost or late (SM-1)
        h.coach.enqueue(Line(INSTR_A))
        await settle()
        await h.clock.advance(3.1)              # est 2.0 + 1.0: server considers the line over
        assert h.coach.playing is None
        await h.clock.advance(0.5)              # the phone, which started late, is still playing it
        await h.coach.on_partial("wait what was that again please")
        await settle()
        assert "stop_audio" in h.types(), "audio still playing on the client is not stopped"
    asyncio.run(main())


# ------------------------------------------------------------------ fixes without an audit repro
def test_camera_lost_nag_stops_after_two_until_frames_return():
    """The phone stops streaming mid-solve: "lost the camera picture" twice, not every 20 s forever."""
    async def main():
        h = Harness(vision=True)
        h.session.load_state(coloured("R U R' F2 D L B"))
        await h.coach.handle(h.session.cmd_repeat())
        await h.coach.frame([])                  # one frame, then the stream stops
        for _ in range(120):
            await h.clock.advance(1)
            await h.coach.tick()
        await settle()
        lost = [s for s in h.spoken() if s in NO_CAMERA]
        assert len(lost) == 2, h.spoken()
        await h.coach.frame([])                  # the stream is back, then drops again
        for _ in range(30):
            await h.clock.advance(1)
            await h.coach.tick()
        await settle()
        assert len([s for s in h.spoken() if s in NO_CAMERA]) == 3
    asyncio.run(main())


def test_resay_current_after_device_reconnect():
    async def main():
        h = Harness()
        h.coach.resay_current()                  # scanning: nothing to re-say
        await settle()
        assert h.spoken() == []
        h.session.load_state(coloured("R U R' F2 D L B"))
        h.coach.resay_current()
        h.coach.resay_current()                  # rate-limited
        await settle()
        assert h.spoken() == [h.coach.full_move_text()]
    asyncio.run(main())


def test_back_command_removes_move_from_log():
    async def main():
        h = Harness()
        h.session.load_state(coloured("R U R' F2 D L B"))
        await h.coach.command("next")
        await h.coach.command("next")
        assert len(h.session.history) == 2
        await h.coach.command("back")
        assert h.session.pos == 1 and len(h.session.history) == 1
    asyncio.run(main())


def test_llm_tool_reset_is_not_cancelled_by_itself():
    """The answer's own `reset` tool cancels answers in flight, but must not cancel itself."""
    async def main():
        llm = GatedLLM(after=["Sure, let's start over. "], tools=["reset"])
        h = Harness(llm=llm)
        h.session.load_state(coloured("R U R' F2 D L B"))
        resets = []
        h.coach.on_reset = lambda: resets.append(1)
        await h.coach.user_said("can we do a new scramble")
        await settle()
        llm.gate.set()
        await settle(200)
        assert h.session.phase == "scanning" and resets == [1]
        assert "reset" in h.types()
    asyncio.run(main())


def test_new_plan_restarts_idle_timer():
    """move_key uses a plan counter, so a new plan at the same pos always restarts the idle timer."""
    async def main():
        h = Harness()
        h.session.load_state(coloured("R U R' F2 D L B"))
        await h.coach.tick()
        k1 = h.coach.move_key
        await h.coach.command("rescan")
        h.session.load_state(coloured("R U R' F2 D L B"))
        await h.coach.tick()
        assert h.coach.move_key != k1 and h.coach.move_key[0] == 0
    asyncio.run(main())
