"""Two states: idle (Start screen, nothing watched, heard or said) and running. Start and Stop
switch between them without losing the solve; Start over resets and ends up idle."""
import asyncio

import pytest
from fastapi.testclient import TestClient

from cubevision import server
from cubevision.server import Hub, app
from test_coach import FakeSTT, FakeTTS, FakeWS, settle


def speech(ws):
    return [e["text"] for m in ws.sent for e in m.get("events", []) if e.get("type") == "speech"]


def kinds(ws):
    return [e["type"] for m in ws.sent for e in m.get("events", [])]


def test_idle_session_says_and_hears_nothing_until_start():
    async def main():
        hub = Hub(tts=FakeTTS(), stt_key="k", require_start=True)
        view, dev = FakeWS(), FakeWS()
        hub.viewers["i"], hub.devices["i"] = {view}, {dev}
        stt = hub.stt["i"] = FakeSTT()
        assert hub.idle("i") and hub.coach("i").active is False
        await server_handle(hub, "i", {"type": "hello"}, dev)
        for _ in range(30):
            await hub.coach("i").tick()
        await hub.audio("i", b"\x00\x00" * 1600, "glasses")
        await settle()
        assert speech(view) == [] and stt.fed == []                    # no intro, no nudges, mic ignored
        assert await hub.set_started("i", True)
        await settle()
        assert not hub.idle("i") and "start" in kinds(view) and {"type": "start"} in dev.sent
        assert len(speech(view)) == 1                                  # the intro, now
        await hub.audio("i", b"\x00\x00" * 1600, "glasses")
        assert len(stt.fed) == 1
    asyncio.run(main())


async def server_handle(hub, sid, msg, ws):
    """handle_command against a private hub."""
    old = server.hub
    server.hub = hub
    try:
        return await server.handle_command(sid, msg, ws)
    finally:
        server.hub = old


def test_stop_keeps_the_solve_and_start_resumes_it():
    async def main():
        hub = Hub(tts=FakeTTS(), require_start=True)
        view, dev = FakeWS(), FakeWS()
        hub.viewers["s"], hub.devices["s"] = {view}, {dev}
        await hub.set_started("s", True)
        c = hub.coach("s")
        from test_coach import coloured
        await c.handle(c.session.load_state(coloured("R U R' F2 D L B")))
        for _ in range(3):
            await c.command("next")
        await settle()
        pos, state = c.session.pos, c.session.actual_state()
        n = len(speech(view))
        await server_handle(hub, "s", {"type": "stop"}, view)
        await settle()
        assert hub.idle("s") and {"type": "stop"} in dev.sent and kinds(view)[-1] in ("stop", "stop_audio")
        assert view.sent[-1]["snapshot"]["started"] is False
        for _ in range(40):                                            # idle: no "take your time", no nags
            await c.tick()
        await settle()
        assert len(speech(view)) == n
        assert c.session.phase == "solving" and c.session.pos == pos and c.session.actual_state() == state
        await server_handle(hub, "s", {"type": "start"}, view)         # resume
        await settle()
        assert not hub.idle("s") and c.session.pos == pos
        assert len(speech(view)) == n + 1                              # the current move, said again
    asyncio.run(main())


def test_start_over_resets_and_ends_idle_and_silent():
    async def main():
        hub = Hub(tts=FakeTTS(), require_start=True)
        view, dev = FakeWS(), FakeWS()
        hub.viewers["r"], hub.devices["r"] = {view}, {dev}
        await hub.set_started("r", True)
        c = hub.coach("r")
        from test_coach import coloured
        await c.handle(c.session.load_state(coloured("R U R' F2 D L B")))
        await settle()
        n = len(speech(view))
        await server_handle(hub, "r", {"type": "reset"}, view)
        await settle()
        assert hub.idle("r") and c.session.phase == "scanning" and c.session.solution is None
        assert {"type": "stop"} in dev.sent and "reset" in kinds(view)
        assert len(speech(view)) == n, speech(view)[n:]                # no "let's start over" chatter
        for _ in range(40):
            await c.tick()
        await settle()
        assert len(speech(view)) == n
        await server_handle(hub, "r", {"type": "start"}, view)
        await settle()
        assert len(speech(view)) == n + 1                              # a fresh intro on Start
    asyncio.run(main())


def test_camera_frames_are_ignored_while_idle(monkeypatch):
    monkeypatch.setattr(server.hub, "require_start", True)
    seen = []

    class V:
        last = None

        def detect(self, jpeg):
            seen.append(jpeg)
            return []
    monkeypatch.setattr(server, "vision", V())

    async def main():
        assert await server.handle_frame("fi", b"\xff\xd8one") == []
        server.submit_frame("fi", b"\xff\xd8two")
        await asyncio.sleep(0.05)
        assert seen == [] and server.hub.snapshot("fi")["clients"]["camera"] is False
        await server.hub.set_started("fi", True)
        await server.handle_frame("fi", b"\xff\xd8three")
        assert seen == [b"\xff\xd8three"]
        await server.hub.set_started("fi", False)
    asyncio.run(main())


def test_tokens_never_reach_the_access_log():
    import logging
    rec = logging.LogRecord("uvicorn.access", logging.INFO, "", 0, '%s - "WebSocket %s" [accepted]',
                            ("1.2.3.4:5", "/ws/device?session=default&token=sekret123"), None)
    assert server._RedactToken().filter(rec)
    assert "sekret123" not in rec.getMessage() and "token=<redacted>" in rec.getMessage()
