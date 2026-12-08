"""Scan diagnostics recorder (cubevision/diag.py)."""
import asyncio
import json
import random

from cubevision import server
from cubevision.assemble import observation_of
from cubevision.cube import FACES
from cubevision.diag import ScanRecorder
from test_coach import coloured


class FakeVision:
    """Returns one true face per frame, cycling through the cube."""
    last = None

    def __init__(self, state):
        self.state, self.i, self.rng = state, 0, random.Random(1)

    def detect(self, jpeg):
        f = FACES[self.i % 6]
        self.i += 1
        return [observation_of(self.state, f, self.rng.randrange(4), with_up=True)]


def test_scan_run_is_recorded_until_lock(tmp_path, monkeypatch):
    state = coloured("R U R' U' F2 D L")
    rec = ScanRecorder(root=tmp_path, mode="scan")
    monkeypatch.setattr(server, "recorder", rec)
    monkeypatch.setattr(server, "vision", FakeVision(state))

    async def main():
        for i in range(60):
            await server.handle_frame("diag-t", b"\xff\xd8fakejpeg%d" % i)
            if server.hub.session("diag-t").phase != "scanning":
                break
        n_at_lock = rec.q.unfinished_tasks
        await server.handle_frame("diag-t", b"\xff\xd8after")      # solving: not recorded in scan mode
        return n_at_lock
    asyncio.run(main())
    rec.flush()
    assert server.hub.session("diag-t").phase == "solving"
    (run,) = [p for p in tmp_path.iterdir() if p.is_dir()]
    summary = json.loads((run / "summary.json").read_text())
    assert summary["outcome"] == "locked" and summary["locked_state_scan_frame"]
    lines = [json.loads(x) for x in (run / "frames.jsonl").read_text().splitlines()]
    assert len(lines) == summary["frames_recorded"] == len(list((run / "frames").iterdir())) >= 6
    first, last = lines[0], lines[-1]
    assert (run / first["file"]).read_bytes() == b"\xff\xd8fakejpeg0"
    assert first["faces"] and first["scan"]["seen"] and "partial_state" in first["scan"]
    assert first["phase_after"] == "scanning" and last["phase_after"] == "solving"
    assert any(e["type"] == "solution" for e in last["events"])
    assert "assembly" in lines[-2]["scan"] and "margin" in lines[-2]["scan"]["assembly"]
    assert rec.latest()[0]["run"] == run.name
    assert not rec.runs, "the run is closed at the lock"


def test_reset_mid_run_closes_it_and_frames_record_display_and_vote(tmp_path, monkeypatch):
    state = coloured("R U R' U' F2 D L")
    rec = ScanRecorder(root=tmp_path, mode="scan")
    monkeypatch.setattr(server, "recorder", rec)
    monkeypatch.setattr(server, "vision", FakeVision(state))

    async def main():
        for i in range(3):
            await server.handle_frame("diag-r", b"\xff\xd8before%d" % i)
        await server.handle_command("diag-r", {"type": "reset"})
        assert "diag-r" not in rec.runs, "a reset closes the run"
        for i in range(2):
            await server.handle_frame("diag-r", b"\xff\xd8after%d" % i)
    asyncio.run(main())
    rec.flush()
    # both runs start within the same second: the second directory gets a suffix
    first, second = sorted((p for p in tmp_path.iterdir() if p.is_dir()), key=lambda p: (len(p.name), p.name))
    s1 = json.loads((first / "summary.json").read_text())
    assert s1["outcome"] == "reset" and s1["frames_recorded"] == 3 and s1["counts"]["reset"] == 1
    assert any(json.loads(x)["type"] == "reset" for x in (first / "events.jsonl").read_text().splitlines())
    lines2 = [json.loads(x) for x in (second / "frames.jsonl").read_text().splitlines()]
    assert len(lines2) == 2 and lines2[0]["i"] == 1
    assert (second / lines2[0]["file"]).read_bytes() == b"\xff\xd8after0"
    assert json.loads((second / "summary.json").read_text())["outcome"] == "in_progress"
    assert rec.runs["diag-r"].dir == second
    for ln in [json.loads(x) for x in (first / "frames.jsonl").read_text().splitlines()] + lines2:
        sc = ln["scan"]
        assert len(ln["display_state"]) == 54 and ln["display_state"] == sc["partial_state"]
        assert len(sc["vote_state"]) == 54
        # the same stickers are read in both; the shown ones agree here (true reads)
        assert [c == "?" for c in sc["vote_state"]] == [c == "?" for c in ln["display_state"]]
    rec.close("diag-r", "test")


def test_recorder_is_off_in_tests_by_default_and_prunes(tmp_path):
    assert not ScanRecorder(root=tmp_path).enabled          # no stray files from the suite
    rec = ScanRecorder(root=tmp_path, mode="scan", max_mb=0.001)
    old = tmp_path / "20200101-000000-old"
    (old / "frames").mkdir(parents=True)
    (old / "frames" / "x.jpg").write_bytes(b"x" * 5000)
    rec._open("s", {})
    rec.flush()
    assert not old.exists()
