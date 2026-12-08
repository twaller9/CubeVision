"""Tracker false-alarm test on real footage where the cube is NOT turned.

A Session is put into "solving" on the true cube and fed real per-frame vision output of that
cube being held and looked at from all sides. Nothing happens to the cube, so every `progress`,
`off_track`, `lost`, `step_done` or `solved` the tracker emits is a false alarm.

    .venv/bin/python scripts/track_eval.py                 # current tracker
    .venv/bin/python scripts/track_eval.py --tracker /path/to/another/tracker.py --verbose

Footage: recorded scan runs with a known cube (data/diagnostics), the 5-minute video and the
two no-turn videos in ../../data/newvid (caches from scan_eval_cache.py).
"""
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
os.environ.setdefault("CUBEVISION_NO_DOTENV", "1")

from cubevision.assemble import FaceObservation  # noqa: E402
from cubevision.cube import FACES, apply  # noqa: E402
from cubevision.solver.cfop import DEFAULT_SCHEME  # noqa: E402

SOLVED = "".join(DEFAULT_SCHEME[f] * 9 for f in FACES)
NEW_SCRAMBLE = "F' R' D2 B U2 F D2 F' L2 B2 U2 B2 U2 D R D F L' F D"
OLD_SCRAMBLE = "U R2 B2 U' L2 D2 F2 U2 B2 D L2 F' R2 D F' U' R U L R F2 U'"
DIAG = ROOT / "data" / "diagnostics"
DATA = ROOT.parents[1] / "data"


def diag_frames(run: Path, until: float = 1e9):
    for line in open(run / "frames.jsonl"):
        f = json.loads(line)
        if f["t"] > until:
            break
        obs = []
        for d in f["faces"]:
            try:
                obs.append(FaceObservation.from_dict(d))
            except Exception:
                pass
        yield f["t"], obs


def cache_frames(path: Path):
    from cubevision.vision.colour import RedOrangeSplit
    from cubevision.vision.decode import to_contract
    from cubevision.vision.plugin import VisionConfig, finish_raw
    frames = pickle.load(open(path, "rb"))["frames"]
    ro, cfg = RedOrangeSplit(), VisionConfig()
    for fi in sorted(frames):
        obs = []
        for f in finish_raw(frames[fi], cfg, None, ro).faces:
            try:
                obs.append(FaceObservation.from_dict(to_contract(f)))
            except Exception:
                pass
        yield fi / 30.0, obs


def sources():
    out = []
    # (recorded with an older colour model, so its frames are re-read with the current one)
    office = DATA / "live_eval" / "office" / "cache" / "crop504@cur.pkl"
    if office.exists():
        out.append(("office run (live frames)", "WBRGWRYOYRWGWRROYGOGBWGOWYGORWYYOOWRBYGROGBBBYORGBBWBY", lambda: cache_frames(office)))
    solved = DIAG / "20261207-145808-default"
    if solved.exists():
        out.append(("solved cube (live)", SOLVED, lambda: diag_frames(solved)))
    # re-reads during a real solve that came back with the cube unchanged: nothing was turned
    prev = None
    for r in sorted(glob.glob(str(DIAG / "20261207-20*"))):
        try:
            st = json.load(open(Path(r) / "summary.json")).get("locked_state_scan_frame")
        except Exception:
            continue
        if st and st == prev:
            out.append((f"solve re-read {Path(r).name[9:15]} (live)", st, lambda r=r: diag_frames(Path(r))))
        prev = st or prev
    for name, rel, scr in (("5-min warm video", "eval5min/cache/crop504@split.pkl", OLD_SCRAMBLE),
                           ("new video 1", "newvid/v1/cache/crop504.pkl", NEW_SCRAMBLE),
                           ("new video 3", "newvid/v3/cache/crop504.pkl", NEW_SCRAMBLE)):
        if (DATA / rel).exists():
            out.append((name, apply(SOLVED, scr.split()), lambda rel=rel: cache_frames(DATA / rel)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracker", type=Path, default=None, help="another tracker.py to test instead")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    if a.tracker:
        spec = importlib.util.spec_from_file_location("cubevision.tracker_alt", a.tracker)
        T = importlib.util.module_from_spec(spec)
        sys.modules["cubevision.tracker_alt"] = T
        spec.loader.exec_module(T)
    else:
        import cubevision.tracker as T
    total, secs, ms = Counter(), 0.0, []
    for name, truth, frames in sources():
        if a.only and a.only not in name:
            continue
        t = [0.0]

        def fresh():
            s = T.Session(scheme=dict(DEFAULT_SCHEME), clock=lambda: t[0], level="2look")
            s.load_state(truth)
            return s
        sess, c, t0, n = fresh(), Counter(), None, 0
        for ts, obs in frames():
            t0 = ts if t0 is None else t0
            t[0] = ts
            w = time.perf_counter()
            evs = sess.on_frame(obs)
            ms.append((time.perf_counter() - w) * 1e3)
            n += 1
            for e in evs:
                if e["type"] in ("progress", "off_track", "lost", "solved", "step_done"):
                    c[e["type"]] += 1
                    if a.verbose and e["type"] in ("progress", "off_track", "lost"):
                        print(f"   {name} t={ts - t0:6.1f} {e['type']} {e.get('moves_done') or e.get('detected_moves') or ''} "
                              f"{getattr(sess, '_last_debug', '')}")
            if evs and any(e["type"] in ("progress", "off_track", "lost", "solved") for e in evs):
                sess = fresh()                  # every alarm is judged from the true cube again
        dur = (ts - t0) if t0 is not None else 0.0
        secs += dur
        total.update(c)
        print(f"{name:34} {dur:6.1f} s {n:5d} frames  false alarms: {dict(c) or 'none'}")
    ms.sort()
    alarms = sum(v for k, v in total.items() if k in ("progress", "off_track", "lost", "solved"))
    print(f"TOTAL {secs / 60:.1f} min: {dict(total) or 'none'} -> {alarms / max(secs / 60, 1e-9):.2f} false alarms per minute; "
          f"per-frame ms p50 {ms[len(ms) // 2]:.2f} p90 {ms[int(len(ms) * .9)]:.2f} max {ms[-1]:.1f}")


if __name__ == "__main__":
    main()
