"""Shared Start (phone <-> web app) and the mic on/off setting (one-way coach)."""
import asyncio

from fastapi.testclient import TestClient

from cubevision.server import Hub, app
from test_coach import FakeSTT, FakeWS


class ClosableSTT(FakeSTT):
    closed = False

    async def close(self):
        self.closed = True


def test_start_is_shared_and_idempotent():
    async def main():
        hub = Hub()
        dev, view = FakeWS(), FakeWS()
        hub.devices["s"], hub.viewers["s"] = {dev}, {view}
        assert hub.snapshot("s")["started"] is False
        assert await hub.set_started("s", True)
        assert dev.sent[-1] == {"type": "start"}
        assert view.sent[-1]["events"] == [{"type": "start"}] and view.sent[-1]["snapshot"]["started"] is True
        n_dev, n_view = len(dev.sent), len(view.sent)
        assert not await hub.set_started("s", True)          # repeated start: nothing sent, no loop
        assert (len(dev.sent), len(view.sent)) == (n_dev, n_view)
        assert await hub.set_started("s", False)
        assert dev.sent[-1] == {"type": "stop"} and view.sent[-1]["snapshot"]["started"] is False
    asyncio.run(main())


def test_start_over_websockets_both_directions():
    # one shared event loop for every socket (separate loops never see each other's sends)
    with TestClient(app) as c:
        with c.websocket_connect("/ws/viewer?session=ss1") as view:
            assert view.receive_json()["snapshot"]["started"] is False
            with c.websocket_connect("/ws/device?session=ss1") as dev:
                dev.send_json({"type": "hello"})
                assert dev.receive_json()["type"] == "welcome"
                assert dev.receive_json()["type"] == "settings"
                # phone presses Start -> the web app sees it
                dev.send_json({"type": "start"})
                while True:
                    m = view.receive_json()
                    if {"type": "start"} in m["events"]:
                        assert m["snapshot"]["started"] is True
                        break
                # phone releases the glasses -> not started any more
                dev.send_json({"type": "stop"})
                while view.receive_json()["snapshot"]["started"]:
                    pass
                # web app presses Start -> the phone is told to start
                view.send_json({"type": "start"})
                while dev.receive_json() != {"type": "start"}:
                    pass
            # a phone that connects after the web app started is told right after welcome + settings
            with c.websocket_connect("/ws/device?session=ss1") as dev2:
                dev2.send_json({"type": "hello"})
                assert dev2.receive_json()["type"] == "welcome"
                assert dev2.receive_json()["type"] == "settings"
                assert dev2.receive_json() == {"type": "start"}


def test_mic_off_drops_audio_from_both_sides_and_closes_stt():
    async def main():
        hub = Hub(stt_key="test")
        dev, view = FakeWS(), FakeWS()
        hub.devices["m"], hub.viewers["m"] = {dev}, {view}
        assert hub.get_settings("m")["mic"] == "on"
        stt = hub.stt["m"] = ClosableSTT()
        await hub.audio("m", b"a", "glasses")
        assert stt.fed == [b"a"]
        c = hub.coach("m")
        c.hearing_since = c.clock.now()
        await hub.set_settings("m", {"mic": "off"})
        assert any(m.get("type") == "settings" and m["settings"]["mic"] == "off" for m in dev.sent)
        assert stt.closed and "m" not in hub.stt and c.hearing_since is None
        hub.mic_on["m"] = True
        await hub.audio("m", b"b", "glasses")
        await hub.set_settings("m", {"mic_source": "web"})
        await hub.audio("m", b"c", "web")
        assert "m" not in hub.stt, "muted audio must not reopen speech-to-text"
        assert hub.snapshot("m")["clients"]["device_mic"] is False
        assert hub.snapshot("m")["settings"]["mic"] == "off"
        await hub.set_settings("m", {"mic": "bogus"})
        assert hub.get_settings("m")["mic"] == "off"
        # unmute: audio from the selected side is heard again
        await hub.set_settings("m", {"mic": "on"})
        stt2 = hub.stt["m"] = ClosableSTT()
        await hub.audio("m", b"d", "web")
        assert stt2.fed == [b"d"]
    asyncio.run(main())


def test_coach_keeps_talking_while_muted():
    c = TestClient(app)
    assert c.post("/api/mute1/settings", json={"mic": "off"}).json()["settings"]["mic"] == "off"
    r = c.post("/api/mute1/simulate", json={"action": "scramble"}).json()
    assert r["snapshot"]["phase"] == "solving" and r["snapshot"]["next"]["say"]
    for _ in range(150):
        r = c.post("/api/mute1/simulate", json={"action": "next_move"}).json()
        if r["snapshot"]["phase"] == "solved":
            break
    assert r["snapshot"]["phase"] == "solved"


def test_start_over_ends_the_started_state_so_the_web_app_returns_to_start():
    c = TestClient(app)
    with c.websocket_connect("/ws/viewer?session=so1") as view:
        view.receive_json()
        view.send_json({"type": "start"})
        while not view.receive_json()["snapshot"]["started"]:
            pass
        view.send_json({"type": "reset"})                 # "Start over" (web or phone)
        seen = []
        for _ in range(12):
            m = view.receive_json()
            seen += [e["type"] for e in m["events"]]
            if "stop" in seen and "reset" in seen and m["snapshot"]["started"] is False:
                break
        assert "reset" in seen and "stop" in seen and m["snapshot"]["started"] is False
