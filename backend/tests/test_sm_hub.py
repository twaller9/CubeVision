"""State-machine repros for the hub / websockets / tracker lifecycle (see STATE_MACHINES.md).
Formerly xfail(strict=True) repros; the bugs are fixed and these now guard against regressions."""
import asyncio
import time

import pytest

from cubevision.tracker import Session
from test_coach import FakeWS, Harness, coloured, settle


class StuckWS:
    """A socket whose peer went away without closing (Wi-Fi drop): send blocks until TCP gives up."""

    def __init__(self):
        self.gate = asyncio.Event()

    async def send_json(self, m):
        await self.gate.wait()


def test_stalled_device_socket_blocks_viewers_and_coach():
    from cubevision.server import Hub

    async def main():
        hub = Hub()
        view = FakeWS()
        hub.devices["st"], hub.viewers["st"] = {StuckWS()}, {view}
        first = asyncio.ensure_future(hub.emit("st", [{"type": "voice", "state": "speaking"}]))
        await settle()
        try:
            await asyncio.wait_for(hub.emit("st", [{"type": "progress", "move_index": 1, "moves_done": ["R"]}]), 1.0)
        except (asyncio.TimeoutError, TimeoutError):
            pass
        first.cancel()
        assert view.sent, "viewer got nothing while the device socket was stalled"
    asyncio.run(main())


def test_device_reconnect_old_socket_clears_mic_state():
    from fastapi.testclient import TestClient
    from cubevision.server import app, hub

    # one shared event loop for every socket (separate loops never see each other's sends)
    with TestClient(app) as c:
        sid = "sm-mic"
        d1 = c.websocket_connect(f"/ws/device?session={sid}").__enter__()
        with c.websocket_connect(f"/ws/device?session={sid}") as d2:
            d2.send_json({"type": "mic", "on": True})
            d2.send_json({"type": "hello"})
            assert d2.receive_json()["type"] == "welcome"         # mic message processed
            # the stale socket finally dies (__exit__ = close() + end its portal task, else the
            # shared portal can never shut down when the client exits)
            d1.__exit__(None, None, None)
            for _ in range(100):
                if len(hub.devices.get(sid, ())) == 1:
                    break
                time.sleep(0.02)
            time.sleep(0.1)
            assert hub.mic_on.get(sid) is True, "device mic shown as off although the live device streams"


def test_voice_start_over_does_not_reset_vision():
    import cubevision.server as server

    class FakeVision:
        resets = 0

        def detect(self, jpeg):
            return []

        def reset(self):
            FakeVision.resets += 1

    async def main():
        old = server.vision
        server.vision = FakeVision()
        try:
            c = server.Hub().coach("sm-vis")
            await c.user_said("start over")
            await settle()
        finally:
            server.vision = old
        assert FakeVision.resets == 1
    asyncio.run(main())


def test_failed_solve_leaves_stale_solution():
    s = Session()
    s.load_state(coloured("R U R' F2"))
    bad = list(coloured("R U"))
    bad[0], bad[8] = bad[8], bad[0]                   # impossible cube (twisted/swapped stickers)
    ev = s.load_state("".join(bad))
    assert ev[0]["type"] == "scan_error" and s.phase == "scanning"
    snap = s.snapshot()
    assert s.solution is None and "steps" not in snap and snap["display_state"] == "?" * 54


def test_scan_it_again_is_a_quick_intent():
    from cubevision.coach import quick_intent
    assert quick_intent("scan it again") == "rescan"


def test_rescan_after_solved_carries_old_stats():
    async def main():
        h = Harness()
        h.session.load_state(coloured("R U R' F2"))
        while h.session.phase == "solving":
            await h.coach.command("next")
        first = h.session.stats.breakdown["total_moves"]
        await h.coach.command("rescan")                   # "scan the cube again" / LLM rescan tool
        await settle()
        assert h.session.phase == "scanning"
        h.session.load_state(coloured("F R"))
        while h.session.phase == "solving":
            await h.coach.command("next")
        bd = h.session.stats.breakdown
        assert bd["total_moves"] == h.session.solution.total_moves and bd["rescans"] == 0, (first, bd)
    asyncio.run(main())
