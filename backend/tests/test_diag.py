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


def test_mic_audio_is_recorded_with_a_timeline_and_never_while_muted(tmp_path, monkeypatch):
    import wave
    from cubevision.server import Hub
    from test_coach import FakeSTT, FakeWS

    rec = ScanRecorder(root=tmp_path, mode="all")
    monkeypatch.setattr(server, "recorder", rec)

    async def main():
        hub = Hub(stt_key="test")
        hub.devices["mic-t"] = {FakeWS()}
        made = []

        class Stream(FakeSTT):
            def __init__(self, key, on_partial, on_final):
                super().__init__()
                self.on_partial, self.on_final = on_partial, on_final
                made.append(self)

            async def close(self):
                pass
        monkeypatch.setattr(server, "ElevenSTT", Stream)
        chunk = (b"\x01\x00" * 1600)                               # 100 ms
        for _ in range(12):
            await hub.audio("mic-t", chunk, "glasses")
        await hub.audio("mic-t", chunk, "web")                     # not the selected mic: not recorded
        await made[0].on_partial("why did I")
        await made[0].on_final("Why did I turn the red side?")
        await hub.emit("mic-t", [{"type": "speech", "id": 7, "text": "Turn the blue side clockwise.", "kind": "coach",
                                  "interrupt": False, "audio_b64": "AAAA"}])
        await server.handle_command("mic-t", {"type": "speech_started", "id": 7})
        await hub.set_settings("mic-t", {"mic": "off"})            # muted: closes the run
        for _ in range(5):
            await hub.audio("mic-t", chunk, "glasses")             # must not be recorded
    asyncio.run(main())
    rec.flush()
    (run,) = [p for p in tmp_path.iterdir() if p.name.endswith("-mic")]
    with wave.open(str(run / "mic.wav"), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate()) == (1, 2, 16000)
        assert w.getnframes() == 12 * 1600                          # only the selected, unmuted mic
        assert w.readframes(2) == b"\x01\x00\x01\x00"
    lines = [json.loads(x) for x in (run / "mic.jsonl").read_text().splitlines()]
    kinds = [x["type"] for x in lines]
    assert kinds[0] == "source" and lines[0]["side"] == "glasses" and lines[0]["provider"] == "cloud"
    assert "mark" in kinds and "partial" in kinds and "final" in kinds and "coach_line" in kinds
    final = next(x for x in lines if x["type"] == "final")
    assert final["text"] == "Why did I turn the red side?" and final["audio_s"] == 1.2 and final["provider"] == "cloud"
    line = next(x for x in lines if x["type"] == "coach_line")
    assert line["text"].startswith("Turn the blue") and "audio_b64" not in line
    summary = json.loads((run / "summary.json").read_text())
    assert summary["kind"] == "mic" and summary["outcome"] == "muted" and summary["audio_seconds"] == 1.2
    assert not rec.mics


def test_mic_recording_can_be_switched_off(tmp_path, monkeypatch):
    monkeypatch.setenv("CUBEVISION_DIAG_AUDIO", "off")
    rec = ScanRecorder(root=tmp_path, mode="all")
    rec.mic("s", b"\x00\x00" * 1600, "glasses", "local")
    rec.flush()
    assert not list(tmp_path.iterdir()) and not rec.mics
