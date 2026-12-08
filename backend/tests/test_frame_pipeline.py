"""Camera frame ingestion: newest-frame-wins worker, frame metadata, stats endpoint."""
import asyncio
import json
import time

import cubevision.server as server


class SlowVision:
    def __init__(self, delay=0.05):
        self.delay, self.seen = delay, []

    def detect(self, jpeg):
        time.sleep(self.delay)
        self.seen.append(jpeg)
        return []


def _jpeg(seq: int, t: float | None = None) -> bytes:
    meta = {"seq": seq, "t": t if t is not None else time.time() * 1e3 - 30, "enc": 5, "glasses_fps": 15}
    body = server.FRAME_META_TAG + json.dumps(meta).encode()
    return b"\xff\xd8\xff\xfe" + (len(body) + 2).to_bytes(2, "big") + body + b"\xff\xd9"


def test_split_frame_meta():
    assert server.split_frame_meta(_jpeg(7))["seq"] == 7
    assert server.split_frame_meta(b"\xff\xd8\xff\xe0\x00\x10JFIF") == {}
    assert server.split_frame_meta(b"") == {}


def test_newest_frame_wins(monkeypatch):
    fake = SlowVision(0.05)
    monkeypatch.setattr(server, "vision", fake)
    monkeypatch.setattr(server, "FRAME_PIPELINE", "latest")
    sid = "pipe-test"

    async def run():
        for i in range(10):              # a burst while vision is busy
            server.submit_frame(sid, _jpeg(i))
            await asyncio.sleep(0.005)
        await asyncio.sleep(0.4)
        server.hub.pipes[sid].task.cancel()

    asyncio.run(run())
    seqs = [server.split_frame_meta(j)["seq"] for j in fake.seen]
    assert seqs[-1] == 9                 # the newest frame is always processed
    assert seqs == sorted(seqs)          # never an older frame after a newer one
    assert len(seqs) < 10                # superseded frames were dropped
    st = server.hub.stats[sid].to_dict()
    assert st["received_total"] == 10
    assert st["processed_total"] == len(seqs)
    assert st["dropped_total"] == 10 - len(seqs)
    assert st["ms"]["age"]["p50"] >= 30
    assert st["phone"]["glasses_fps"] == 15


def test_stats_endpoint():
    from fastapi.testclient import TestClient
    r = TestClient(server.app).get("/api/no-frames-yet/stats")
    assert r.status_code == 200
    assert r.json()["processed_total"] == 0


def test_device_hello_mid_solve_resays_current(monkeypatch):
    """A phone reconnecting mid-solve gets the current move again (the line in flight was lost)."""
    from fastapi.testclient import TestClient
    from cubevision.cube import SOLVED, apply
    from cubevision.solver.cfop import DEFAULT_SCHEME

    calls = []
    monkeypatch.setattr(server.Coach, "resay_current", lambda self: calls.append(self.sid))
    sid = "resay-test"
    state = "".join(DEFAULT_SCHEME[ch] for ch in apply(SOLVED, "R U F' L2 D B"))
    c = TestClient(server.app)
    c.post(f"/api/{sid}/load_state", json={"state": state})
    assert server.hub.session(sid).phase == "solving"
    with c.websocket_connect(f"/ws/device?session={sid}") as d:
        d.send_json({"type": "hello"})
        assert d.receive_json()["type"] == "welcome"
    assert calls == [sid]
    with c.websocket_connect(f"/ws/viewer?session={sid}") as v:   # a viewer hello does not
        v.receive_json()
        v.send_json({"type": "hello"})
    assert calls == [sid]
