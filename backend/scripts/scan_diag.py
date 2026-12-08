"""Read the scan diagnostics the server records (cubevision/diag.py, data/diagnostics/).

    .venv/bin/python scripts/scan_diag.py                      # list runs, newest first
    .venv/bin/python scripts/scan_diag.py latest               # timeline of the newest run
    .venv/bin/python scripts/scan_diag.py <run> --truth "U R2 F ..."   # + accuracy vs a known scramble
    .venv/bin/python scripts/scan_diag.py <run> --state <54 colours>   # + accuracy vs a known state
    .venv/bin/python scripts/scan_diag.py <run> --replay       # re-run the saved frames through the
                                                               # current vision + scan code, offline

A run is a directory name under data/diagnostics (a unique prefix is enough), `latest`, or a path.
Truth is compared in all 24 whole-cube orientations, so how the cube was held doesn't matter.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cubevision.cube import FACES, apply  # noqa: E402
from cubevision.solver.cfop import DEFAULT_SCHEME  # noqa: E402

ROOT = Path(__file__).resolve().parents[1] / "data" / "diagnostics"


def runs() -> list[Path]:
    return sorted((p for p in ROOT.iterdir() if p.is_dir()), reverse=True) if ROOT.is_dir() else []


def find(name: str) -> Path:
    if Path(name).is_dir():
        return Path(name)
    rs = runs()
    if not rs:
        sys.exit(f"no runs in {ROOT}")
    if name == "latest":
        return rs[0]
    hit = [p for p in rs if p.name.startswith(name) or name in p.name]
    if not hit:
        sys.exit(f"no run matching {name!r}")
    return hit[0]


def load(run: Path):
    frames = [json.loads(line) for line in (run / "frames.jsonl").read_text().splitlines() if line.strip()] \
        if (run / "frames.jsonl").exists() else []
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines() if line.strip()] \
        if (run / "events.jsonl").exists() else []
    try:
        summary = json.loads((run / "summary.json").read_text())
    except Exception:
        summary = {}
    return frames, events, summary


def orientations(state: str) -> set[str]:
    return {apply(state, a + b) for a in ([], ["x"], ["x2"], ["x'"], ["z"], ["z'"])
            for b in ([], ["y"], ["y2"], ["y'"])}


def rot(g: list[str], k: int) -> list[str]:
    for _ in range(k % 4):
        g = [g[6], g[3], g[0], g[7], g[4], g[1], g[8], g[5], g[2]]
    return g


def face_truth(truth: str) -> dict[str, list[str]]:
    """centre colour -> the 9 stickers of that face."""
    return {truth[i * 9 + 4]: list(truth[i * 9:i * 9 + 9]) for i in range(6)}


def grid_errors(grid, by_centre) -> tuple[int, int, list[tuple[str, str]]] | None:
    """A decoded face against the true face with the same centre, best of 4 rotations.
    -> (wrong, read, [(true, read_as), ...]); None when the centre is unknown."""
    flat = [c for row in grid for c in row]
    if len(flat) != 9 or flat[4] not in by_centre:
        return None
    best = None
    for k in range(4):
        t = rot(by_centre[flat[4]], k)
        pairs = [(t[i], flat[i]) for i in range(9) if flat[i] != "?" and i != 4]
        wrong = [(a, b) for a, b in pairs if a != b]
        if best is None or len(wrong) < best[0]:
            best = (len(wrong), len(pairs), wrong)
    return best


def list_runs():
    for p in runs():
        try:
            s = json.loads((p / "summary.json").read_text())
        except Exception:
            s = {}
        ls = s.get("last_scan") or {}
        print(f"{p.name:44} {s.get('kind', 'scan'):5} {s.get('outcome', '?'):12} {s.get('seconds', '?'):>6} s  "
              f"{s.get('frames_recorded', '?'):>5} frames  seen {''.join(ls.get('seen') or []) or '-':6} "
              f"{'locked after ' + str(s['locked_after_s']) + ' s' if 'locked_after_s' in s else ''}")
    if not runs():
        print(f"no runs yet in {ROOT}")


def timeline(run: Path, truth: str | None):
    frames, events, summary = load(run)
    print(f"run {run}")
    for k in ("started_local", "outcome", "seconds", "frames_recorded", "frames_skipped_disk_busy",
              "frames_with_faces", "locked_after_s", "locked_state_scan_frame", "counts", "phone", "settings", "vision"):
        if k in summary:
            print(f"  {k}: {summary[k]}")
    if not frames:
        print("  no frames recorded")
        return
    truths = orientations(truth) if truth else None
    by_centre = face_truth(truth) if truth else None
    dur = frames[-1]["t"]
    gaps = [b["t"] - a["t"] for a, b in zip(frames, frames[1:])]
    print(f"  processed {len(frames)} frames in {dur:.1f} s ({len(frames) / max(dur, 1e-6):.1f}/s), "
          f"longest gap {max(gaps, default=0):.2f} s")
    for k in ("vision", "wait", "server", "age", "uplink", "phone_encode"):
        v = sorted(f["ms"][k] for f in frames if f["ms"].get(k) is not None)
        if v:
            print(f"  ms {k:13} p50 {v[len(v) // 2]:7.0f}  p90 {v[int(len(v) * .9)]:7.0f}  max {v[-1]:7.0f}")
    no_box = sum(1 for f in frames if not (f.get("vision") or {}).get("box"))
    no_face = sum(1 for f in frames if not f["faces"])
    print(f"  frames with no cube box: {no_box}, with no decoded face: {no_face}")
    sharp = sorted(d["sharpness"] for f in frames for d in (f.get("vision") or {}).get("decoded", [])
                   if d.get("sharpness") is not None)
    if sharp:
        print(f"  face sharpness p10/p50/p90: {sharp[len(sharp) // 10]:.1f} / {sharp[len(sharp) // 2]:.1f} / "
              f"{sharp[int(len(sharp) * .9)]:.1f}")
    if summary.get("kind") == "solve":
        return solve_timeline(frames)
    print("\n  sec  frames faces  centres-seen-this-second   seen  known  margin disagree stable  note")
    last_state, sec = None, 0
    while sec <= int(dur):
        fs = [f for f in frames if sec <= f["t"] < sec + 1]
        if fs:
            centres = Counter(g["grid"][1][1] for f in fs for g in f["faces"] if g.get("grid"))
            sc = fs[-1].get("scan") or {}
            asm = sc.get("assembly") or {}
            notes = []
            st = asm.get("state")
            if st and st != last_state:
                notes.append("best cube changed" + ("" if truths is None else (" -> CORRECT" if st in truths else " -> wrong")))
                last_state = st
            for f in fs:
                for e in f["events"]:
                    if e.get("type") in ("scan_error", "solution", "warning", "lost", "reset"):
                        notes.append(e["type"])
            if asm.get("errors") and not asm.get("ok"):
                notes.append(asm["errors"][0])
            known = sum(ch != "?" for ch in sc.get("partial_state", ""))
            print(f"  {sec:3d}  {len(fs):6d} {sum(len(f['faces']) for f in fs):5d}  "
                  f"{' '.join(f'{c}{n}' for c, n in sorted(centres.items())):24}   "
                  f"{''.join(sc.get('seen') or []):6} {known:5d} {asm.get('margin', 0):7.1f} "
                  f"{asm.get('disagree', 0):8d} {sc.get('stable_n', 0):6d}  {'; '.join(dict.fromkeys(notes))}")
        sec += 1
    if events:
        print("\n  events outside the frame path:")
        for e in events:
            print(f"   {e.get('t', 0):7.1f}s {e.get('type')} "
                  f"{str({k: v for k, v in e.items() if k not in ('t', 'type')} or '')[:160]}")
    last = frames[-1].get("scan") or {}
    print("\n  per face at the end (views kept / with rotation hint / anchored / dropped):")
    for col, f in (last.get("faces") or {}).items():
        print(f"   {col}: {f.get('views')} / {f.get('views_with_rotation_hint')} / {f.get('anchored')} / {f.get('views_dropped')}")
    if truth:
        wrong = read = 0
        conf: Counter = Counter()
        per_face: dict[str, list[int]] = {}
        for f in frames:
            for g in f["faces"]:
                r = grid_errors(g.get("grid") or [], by_centre)
                if r is None:
                    continue
                wrong += r[0]
                read += r[1]
                conf.update(r[2])
                pf = per_face.setdefault(g["grid"][1][1], [0, 0])
                pf[0] += r[0]
                pf[1] += r[1]
        print(f"\n  against the truth: {read} stickers read, {wrong} wrong "
              f"({100 * wrong / max(read, 1):.1f}%); centre misreads show up as high error on that face")
        for col, (w, n) in sorted(per_face.items()):
            print(f"   face {col}: {100 * w / max(n, 1):5.1f}% wrong of {n}")
        print("   most common confusions (true -> read): " +
              ", ".join(f"{a}->{b} x{n}" for (a, b), n in conf.most_common(8)))
        final = (last.get("assembly") or {}).get("state")
        print(f"   final best cube: {'none' if not final else 'CORRECT' if final in truths else 'WRONG'}")
        locked = summary.get("locked_state_scan_frame")
        if locked:
            print(f"   locked cube: {'CORRECT' if locked in truths else 'WRONG'}")


def solve_timeline(frames):
    """A solve run: what the tracker believed and decided, second by second."""
    print("\n  sec  frames faces  pos  undo        next  poor  screen-rej  best alternatives (gain, kind, what)    events")
    dur, sec = frames[-1]["t"], 0
    while sec <= int(dur):
        fs = [f for f in frames if sec <= f["t"] < sec + 1]
        if fs:
            tr = fs[-1].get("track") or {}
            evs = [e["type"] + (" " + "".join(e.get("moves_done") or e.get("detected_moves") or []))
                   for f in fs for e in f["events"] if e.get("type") in ("progress", "off_track", "lost", "solved", "step_done", "solution")]
            rej = sum(1 for f in fs if (f.get("vision") or {}).get("screen_rejected"))
            print(f"  {sec:3d}  {len(fs):6d} {sum(len(f['faces']) for f in fs):5d}  {tr.get('pos', ''):>3}  "
                  f"{' '.join(tr.get('undo') or []):10}  {tr.get('next') or '':4}  {tr.get('poor_frames', ''):>4}  {rej:10d}  "
                  f"{str(tr.get('top') or '')[:60]:60}  {'; '.join(evs)}")
        sec += 1


def replay(run: Path, truth: str | None):
    """The saved JPEGs through today's vision + scan code (no server, no coach)."""
    from cubevision.assemble import FaceObservation
    from cubevision.plugins import load_vision
    from cubevision.tracker import Session
    frames, _, _ = load(run)
    vision = load_vision()
    sess = Session(scheme=dict(DEFAULT_SCHEME))
    truths = orientations(truth) if truth else None
    n_err = 0
    for f in frames:
        jpeg = (run / f["file"]).read_bytes()
        obs = []
        for d in vision.detect(jpeg) or []:
            try:
                obs.append(FaceObservation.from_dict(d))
            except (ValueError, KeyError, TypeError):
                pass
        sess.clock = lambda f=f: f["t"]
        evs = sess.on_frame(obs)
        if sess.phase != "scanning":
            st = getattr(sess, "scanned_state", None)
            verdict = "" if truths is None else (" CORRECT" if st in truths else " WRONG")
            print(f"replay: locked at frame {f['i']} (t={f['t']:.1f} s){verdict}; recorded run: "
                  f"{json.loads((run / 'summary.json').read_text()).get('outcome')}")
            return
        for e in evs:
            if e.get("type") == "scan_error":
                n_err += 1
                if n_err == 1:
                    print(f"replay: first scan_error at t={f['t']:.1f} s: {e.get('errors')}")
    print(f"replay: no lock in {len(frames)} frames ({n_err} scan_error frames)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", nargs="?")
    ap.add_argument("--truth", help="the scramble applied to a solved cube (white up, green front)")
    ap.add_argument("--state", help="the true 54-colour state instead of a scramble")
    ap.add_argument("--replay", action="store_true")
    a = ap.parse_args()
    if not a.run:
        return list_runs()
    truth = a.state.upper() if a.state else None
    if a.truth:
        truth = apply("".join(DEFAULT_SCHEME[f] * 9 for f in FACES), a.truth.split())
    run = find(a.run)
    timeline(run, truth)
    if a.replay:
        replay(run, truth)


if __name__ == "__main__":
    main()
