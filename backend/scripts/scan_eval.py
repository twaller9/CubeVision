"""Scan-accuracy evaluation on the 5-minute "turn the cube around in hand" video.

Replays many segments of the cached per-frame network output (scripts/scan_eval_cache.py)
through the real decode -> contract dict -> FaceObservation -> Session.on_frame path, at
simulated frame rates, and reports how often / how fast the scan locks the CORRECT cube,
how often it locks a WRONG one, and why the rest fail.

    .venv/bin/python scripts/scan_eval.py                       # all variants, 1/2/5 fps
    .venv/bin/python scripts/scan_eval.py --variants crop504 --fps 2 --verbose
    .venv/bin/python scripts/scan_eval.py --truth-search        # rank the 24 orientations of the scramble

Ground truth: the scramble below applied to a solved cube held in TRUTH_ROT (found with
--truth-search: the orientation the vision output agrees with best), expressed in the
scheme's reference orientation (U=white, F=green), which is what ScanBuffer produces.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# CUBEVISION_EVAL_ROOT=<dir containing a cubevision/ package> evaluates another copy of the
# code (e.g. a saved baseline) against the same cache
sys.path.insert(0, os.environ.get("CUBEVISION_EVAL_ROOT", str(ROOT)))

from cubevision.assemble import FaceObservation, rotate  # noqa: E402
from cubevision.cube import FACES, apply, invert, parse  # noqa: E402
from cubevision.solver.cfop import DEFAULT_SCHEME  # noqa: E402
from cubevision.tracker import Session  # noqa: E402
from cubevision.vision.colour import RedOrangeSplit, SessionCalibrator  # noqa: E402
from cubevision.vision.decode import to_contract  # noqa: E402
from cubevision.vision.plugin import VisionConfig, finish_raw  # noqa: E402

# another video: CUBEVISION_EVAL_SCRAMBLE="F' R' ..." (and --data <its extract dir>)
SCRAMBLE = os.environ.get("CUBEVISION_EVAL_SCRAMBLE") or "U R2 B2 U' L2 D2 F2 U2 B2 D L2 F' R2 D F' U' R U L R F2 U'"
TRUTH_ROT = os.environ.get("CUBEVISION_EVAL_ROT", "")   # whole-cube rotation the scramble was done in ("" = white up, green front)
DATA = ROOT.parents[1] / "data" / "eval5min"
CACHE_FPS = 10.0        # the cache holds every 3rd frame of the 30 fps video
VARIANTS = ("crop504", "crop720", "resize504", "resize720")
SOLVED = "".join(DEFAULT_SCHEME[f] * 9 for f in FACES)
COLOUR_NAMES = {"W": "white", "Y": "yellow", "R": "red", "O": "orange", "G": "green", "B": "blue"}


def truth_state(rot: str = TRUTH_ROT) -> str:
    if os.environ.get("CUBEVISION_EVAL_STATE"):          # a known state instead of a scramble
        return os.environ["CUBEVISION_EVAL_STATE"]
    r = parse(rot) if rot else []
    return apply(SOLVED, r + parse(SCRAMBLE) + invert(r))


def all_truths() -> dict[str, str]:
    out = {}
    for a in ("", "x", "x2", "x'", "z", "z'"):
        for b in ("", "y", "y2", "y'"):
            r = " ".join(t for t in (a, b) if t)
            out[r or "id"] = truth_state(r)
    return out


def face_grid(state: str, colour: str):
    for i in range(6):
        if state[i * 9 + 4] == colour:
            return [[state[i * 9 + r * 3 + c] for c in range(3)] for r in range(3)]
    return None


# ------------------------------------------------------------------ cached frames -> observations
def load_cache(variant: str, data: Path = DATA) -> dict[int, object]:
    with open(data / "cache" / f"{variant}.pkl", "rb") as f:
        frames = pickle.load(f)["frames"]
    for raw in frames.values():          # sticker patches are only for colour experiments
        raw.patches = None
    return frames


def vision_cfg(args) -> VisionConfig:
    cfg = VisionConfig(calibrate=args.calibrate)
    return cfg


def frame_dicts(raw, cfg: VisionConfig, calib, ro=None) -> tuple[list[dict], dict]:
    """What CubeVisionPlugin.detect would return for this frame, plus frame-level info."""
    res = finish_raw(raw, cfg, calib, ro)
    info = {"box": res.box is not None, "n_raw": len(res.raw), "n_faces": len(res.faces)}
    return [to_contract(f) for f in res.faces], info


# ------------------------------------------------------------------ per-observation diagnostics
def obs_diag(d: dict, truth: str) -> dict:
    """Compare one contract dict with the truth: identity, rotation and sticker errors."""
    g = [[(c or "?") for c in row] for row in d["grid"]]
    centre = g[1][1]
    tg = face_grid(truth, centre)
    out = {"centre": centre, "inferred": bool(d.get("center_inferred")), "pairs": [], "n_known": 0}

    def errs(k):   # truth net vs observation rotated into the net by k
        rg = rotate(g, k)
        return [(tg[r][c], rg[r][c]) for r in range(3) for c in range(3)
                if (r, c) != (1, 1) and rg[r][c] != "?" and rg[r][c] != tg[r][c]]

    out["n_known"] = sum(ch != "?" for row in g for ch in row) - 1
    per_k = [errs(k) for k in range(4)]
    best_k = min(range(4), key=lambda k: len(per_k[k]))
    # wrong identity: the grid fits another face (under some rotation) clearly better
    other_best = 99
    for col in "WYROGB":
        if col == centre:
            continue
        og = face_grid(truth, col)
        for k in range(4):
            rg = rotate(g, k)
            e = sum(1 for r in range(3) for c in range(3) if (r, c) != (1, 1) and rg[r][c] != "?" and rg[r][c] != og[r][c])
            other_best = min(other_best, e)
    out["identity_wrong"] = other_best + 2 <= len(per_k[best_k]) and out["n_known"] >= 5
    nb = d.get("neighbors")
    k_abs = None
    if nb:
        # same convention as ScanBuffer.add: net = rotate(image grid, k_abs)
        from cubevision.assemble import NEIGHBOURS
        face = {c: f for f, c in DEFAULT_SCHEME.items()}[centre]
        fo = {c: f for f, c in DEFAULT_SCHEME.items()}
        for dd, key in enumerate(("top", "right", "bottom", "left")):
            if nb.get(key) and fo.get(nb[key]) in NEIGHBOURS[face]:
                k_abs = (NEIGHBOURS[face].index(fo[nb[key]]) - dd) % 4
                break
    out["k_abs"] = k_abs
    if k_abs is not None:
        out["rot_wrong"] = len(per_k[k_abs]) > len(per_k[best_k]) + 1
        out["pairs"] = per_k[best_k] if out["rot_wrong"] else per_k[k_abs]
    else:
        out["rot_wrong"] = False
        out["pairs"] = per_k[best_k]
    return out


# ------------------------------------------------------------------ one segment
_FRAMES: dict[str, dict] = {}


class RecSession(Session):
    """Session that remembers the scan-frame states it locked."""

    def __post_init__(self):
        super().__post_init__()
        self.locked: list[str] = []

    def load_state(self, state):
        self.locked.append(state)
        return super().load_state(state)

    def reset(self):
        locked = self.locked
        ev = super().reset()
        self.locked = locked
        return ev


def segment_frames(frames: dict, fps: float, start: float, horizon: float) -> list[int]:
    """Source-frame indices (30 fps video) a stream at `fps` starting at `start` delivers."""
    f0 = int(round(start * 30))
    out = [f0 + int(round(j * 30 / fps)) for j in range(int(horizon * fps))]
    return [fi for fi in out if fi in frames]


def supports(frames: dict, fps: float) -> bool:
    keys = sorted(frames)
    stride = min(b - a for a, b in zip(keys, keys[1:])) if len(keys) > 1 else 3
    return (30 / fps) % stride < 1e-6


def run_segment(job) -> dict:
    variant, fps, start, horizon, truth, cfg_kw = job
    frames = _FRAMES[variant]
    cfg = VisionConfig(**cfg_kw)
    calib = SessionCalibrator() if cfg.calibrate else None
    ro = RedOrangeSplit() if cfg.ro_split else None      # like the plug-in: one per session
    t_now = [0.0]
    sess = RecSession(scheme=dict(DEFAULT_SCHEME), clock=lambda: t_now[0])
    seq = segment_frames(frames, fps, start, horizon)
    stats = Counter()
    pairs = Counter()
    first_lock = None
    lock_ok = None
    n_err_events = 0
    progress = []
    step_ms = []
    for fi in seq:
        t = fi / 30.0 - start
        t_now[0] = t
        dicts, info = frame_dicts(frames[fi], cfg, calib, ro)
        stats["frames"] += 1
        stats["box"] += info["box"]
        stats["raw_faces"] += info["n_raw"]
        stats["faces"] += len(dicts)
        stats["frames_with_faces"] += bool(dicts)
        obs = []
        for d in dicts:
            dg = obs_diag(d, truth)
            stats["obs"] += 1
            stats["obs_known"] += dg["n_known"]
            stats["obs_wrong_stickers"] += len(dg["pairs"])
            stats["obs_perfect"] += not dg["pairs"]
            stats["obs_identity_wrong"] += dg["identity_wrong"]
            stats["obs_with_rot"] += dg["k_abs"] is not None
            stats["obs_rot_wrong"] += dg["rot_wrong"]
            stats["obs_inferred"] += dg["inferred"]
            if not dg["identity_wrong"]:
                for tr, pr in dg["pairs"]:
                    pairs["".join(sorted((tr, pr)))] += 1
            try:
                obs.append(FaceObservation.from_dict(d))
            except (ValueError, KeyError, TypeError):
                stats["obs_rejected"] += 1
        t_c = time.perf_counter()
        ev = sess.on_frame(obs)
        step_ms.append(1000 * (time.perf_counter() - t_c))
        for e in ev:
            if e["type"] == "scan_error":
                n_err_events += 1
            if e["type"] == "solution" and first_lock is None:
                first_lock = t
                lock_ok = sess.locked[-1] == truth if sess.locked else False
        if sess.phase == "scanning":
            snap = sess.snapshot()
            progress.append(snap["stickers_known"])
        if first_lock is not None:
            break
    out = {"variant": variant, "fps": fps, "start": start, "lock_t": first_lock, "lock_ok": lock_ok,
           "stats": dict(stats), "pairs": dict(pairs), "scan_errors": n_err_events,
           "progress_drops": sum(1 for a, b in zip(progress, progress[1:]) if b < a), "step_ms": step_ms}
    if first_lock is None or not lock_ok:
        out["failure"] = classify_failure(sess, truth, stats, lock_ok)
    if lock_ok is False:
        st = sess.locked[-1]
        out["wrong_lock_diff"] = [i for i in range(54) if st[i] != truth[i]]
    return out


def classify_failure(sess, truth, stats, lock_ok) -> dict:
    """Why a segment didn't lock the right cube, from what the session holds at the end."""
    if lock_ok is False:
        return {"kind": "wrong_lock"}
    if stats["frames_with_faces"] < 0.2 * max(stats["frames"], 1):
        return {"kind": "cube_not_seen" if stats["box"] < 0.5 * stats["frames"] else "faces_not_found"}
    snap = sess.snapshot()
    disp = snap["display_state"]
    missing = snap["missing"]
    # colour errors in what the scan currently believes, per face under the best rotation
    col_err, rot_err, unknown = [], 0, 0
    for i, f in enumerate(FACES):
        g = [[disp[i * 9 + r * 3 + c] for c in range(3)] for r in range(3)]
        if g[1][1] == "?":
            continue
        tg = face_grid(truth, g[1][1])
        e_k = []
        for k in range(4):
            rg = rotate(g, k)
            e_k.append([(tg[r][c], rg[r][c]) for r in range(3) for c in range(3) if rg[r][c] not in ("?", tg[r][c])])
        best = min(range(4), key=lambda k: len(e_k[k]))
        col_err += e_k[best]
        unknown += sum(ch == "?" for row in g for ch in row)
        if best != 0 and len(e_k[0]) > len(e_k[best]):
            rot_err += 1
    if missing:
        kind = "faces_missing"
    elif col_err:
        kind = "colour_errors"
    elif unknown:
        kind = "stickers_unread"
    elif rot_err:
        kind = "rotation_unresolved"
    else:
        kind = "not_locked_other"
    return {"kind": kind, "missing": missing, "colour_errors": ["".join(sorted(p)) for p in col_err],
            "unknown": unknown, "rot_err_faces": rot_err}


# ------------------------------------------------------------------ report
def summarise(rows: list[dict], horizon: float) -> dict:
    n = len(rows)
    ok_t = sorted(r["lock_t"] for r in rows if r["lock_ok"])
    s = {"n": n}
    for T in (10, 20, 30, 60):
        if T <= horizon:
            s[f"ok@{T}"] = 100.0 * sum(1 for t in ok_t if t <= T) / max(n, 1)
    all_t = sorted([r["lock_t"] if r["lock_ok"] else float("inf") for r in rows])
    s["median"] = all_t[n // 2] if n else None
    s["p90"] = all_t[min(n - 1, int(np.ceil(0.9 * n)) - 1)] if n else None
    s["wrong"] = sum(1 for r in rows if r["lock_ok"] is False)
    fail = Counter(r["failure"]["kind"] for r in rows if "failure" in r)
    s["fail"] = dict(fail)
    st = Counter()
    pairs = Counter()
    final_pairs = Counter()
    for r in rows:
        st.update(r["stats"])
        pairs.update(r["pairs"])
        if "failure" in r:
            final_pairs.update(r["failure"].get("colour_errors", []))
    s["frames"] = st["frames"]
    s["box%"] = 100.0 * st["box"] / max(st["frames"], 1)
    s["faces/frame"] = st["faces"] / max(st["frames"], 1)
    s["obs_sticker_err%"] = 100.0 * st["obs_wrong_stickers"] / max(st["obs_known"], 1)
    s["obs_perfect%"] = 100.0 * st["obs_perfect"] / max(st["obs"], 1)
    s["obs_identity_wrong%"] = 100.0 * st["obs_identity_wrong"] / max(st["obs"], 1)
    s["obs_rot_wrong%"] = 100.0 * st["obs_rot_wrong"] / max(st["obs_with_rot"], 1)
    s["obs_with_rot%"] = 100.0 * st["obs_with_rot"] / max(st["obs"], 1)
    s["pairs"] = dict(pairs.most_common(8))
    s["final_err_pairs"] = dict(final_pairs.most_common(8))
    s["scan_errors/seg"] = sum(r["scan_errors"] for r in rows) / max(n, 1)
    s["progress_drops/seg"] = sum(r["progress_drops"] for r in rows) / max(n, 1)
    ms = [m for r in rows for m in r["step_ms"]]
    s["step_ms_med"], s["step_ms_p90"] = (float(np.median(ms)), float(np.percentile(ms, 90))) if ms else (0, 0)
    return s


def fmt_t(t):
    return ">H" if t is None or t == float("inf") else f"{t:.1f}"


def print_table(summ: dict, horizon: float):
    hdr = (f"{'variant':10} {'fps':>3} {'n':>3} {'@10s':>5} {'@20s':>5} {'@30s':>5} {'@60s':>5} {'med':>5} {'p90':>5} "
           f"{'WRONG':>5}  {'box%':>5} {'f/fr':>4} {'stk_err%':>8} {'id_err%':>7} {'rot_err%':>8}  failures")
    print(hdr)
    print("-" * len(hdr))
    for (v, fps), s in summ.items():
        cells = " ".join(f"{s.get(f'ok@{T}', float('nan')):5.0f}" for T in (10, 20, 30, 60))
        fails = ", ".join(f"{k} {c}" for k, c in sorted(s["fail"].items(), key=lambda x: -x[1]))
        print(f"{v:10} {fps:3g} {s['n']:3d} {cells} {fmt_t(s['median']):>5} {fmt_t(s['p90']):>5} {s['wrong']:5d}  "
              f"{s['box%']:5.0f} {s['faces/frame']:4.2f} {s['obs_sticker_err%']:8.2f} {s['obs_identity_wrong%']:7.2f} "
              f"{s['obs_rot_wrong%']:8.2f}  {fails}")
    print()
    for (v, fps), s in summ.items():
        print(f"{v} {fps:g}fps  per-frame sticker confusions {s['pairs']}  |  in failed scans {s['final_err_pairs']}  "
              f"| scan_error/seg {s['scan_errors/seg']:.1f}, progress drops/seg {s['progress_drops/seg']:.1f} "
              f"| Session.on_frame {s['step_ms_med']:.0f} ms median, {s['step_ms_p90']:.0f} ms p90")


def truth_search(variant: str, data: Path):
    frames = load_cache(variant, data)
    cfg = VisionConfig()
    dicts = []
    for fi in sorted(frames):
        d, _ = frame_dicts(frames[fi], cfg, None)
        dicts += d
    rows = []
    for name, st in all_truths().items():
        agree = total = rot_agree = rot_total = 0
        for d in dicts:
            dg = obs_diag(d, st)
            total += dg["n_known"]
            agree += dg["n_known"] - len(dg["pairs"])
            if dg["k_abs"] is not None:
                rot_total += 1
                rot_agree += not dg["rot_wrong"]
        rows.append((agree / max(total, 1), rot_agree / max(rot_total, 1), name))
    rows.sort(reverse=True)
    print(f"{len(dicts)} face observations ({variant}); agreement with each orientation of the scramble:")
    for a, r, name in rows:
        print(f"  {name:6}  stickers {100 * a:5.1f}%   rotation hints {100 * r:5.1f}%")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--fps", default="1,2,5")
    ap.add_argument("--horizon", type=float, default=60.0)
    ap.add_argument("--start-step", type=float, default=3.7, help="seconds between segment starts")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--no-ro-split", action="store_true", help="CNN alone for red vs orange")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--json", type=Path, default=None, help="write per-segment rows + summary here")
    ap.add_argument("--truth-search", action="store_true")
    ap.add_argument("--scan", default="", help="ScanConfig overrides, e.g. margin_soft=15,stable_soft=4")
    ap.add_argument("--cache-suffix", default="", help="use cache/<variant>@<suffix>.pkl (re-probed colour model)")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    if a.truth_search:
        truth_search(a.variants.split(",")[0], a.data)
        return
    if a.scan:
        import cubevision.assemble as asm
        for kv in a.scan.split(","):
            k, v = kv.split("=")
            setattr(asm.DEFAULT_SCAN_CONFIG, k, type(getattr(asm.DEFAULT_SCAN_CONFIG, k))(float(v)))
    truth = truth_state()
    fpss = [float(x) for x in a.fps.split(",")]
    summ, all_rows = {}, []
    t0 = time.time()
    for v in a.variants.split(","):
        cname = f"{v}@{a.cache_suffix}" if a.cache_suffix else v
        if not (a.data / "cache" / f"{cname}.pkl").exists():
            print(f"(no cache {cname}, skipped)")
            continue
        frames = load_cache(cname, a.data)
        dur = max(frames) / 30.0
        keys = sorted(frames)
        stride = min(b - a for a, b in zip(keys, keys[1:]))
        # segment starts snapped to cached frames (different phases of the subsampling)
        starts = sorted({(int(round(s * 30)) // stride) * stride / 30
                         for s in np.arange(0, max(dur - a.horizon, 0) + 1e-6, a.start_step)})
        fps_ok = [f for f in fpss if supports(frames, f)]
        if len(fps_ok) < len(fpss):
            print(f"({v}: cache stride {stride} frames, skipping fps {sorted(set(fpss) - set(fps_ok))})")
        jobs = [(v, fps, s, a.horizon, truth, {"calibrate": a.calibrate, "ro_split": not a.no_ro_split}) for fps in fps_ok for s in starts]
        _FRAMES.clear()
        _FRAMES[v] = frames          # inherited by the forked workers
        with mp.get_context("fork").Pool(a.workers) as pool:
            rows = pool.map(run_segment, jobs, chunksize=1)
        for fps in fps_ok:
            rs = [r for r in rows if r["fps"] == fps]
            summ[(v, fps)] = summarise(rs, a.horizon)
            if a.verbose:
                for r in rs:
                    f = r.get("failure", {})
                    print(f"  {v} {fps:g}fps start {r['start']:6.1f}: lock {fmt_t(r['lock_t'])} ok={r['lock_ok']} "
                          f"{f.get('kind', '')} {f.get('missing', '') or ''} {f.get('colour_errors', '') or ''}")
        all_rows += rows
    print(f"\ntruth = scramble in orientation {TRUTH_ROT or 'id'}; horizon {a.horizon:g}s; "
          f"segments every {a.start_step}s ({time.time() - t0:.0f}s)\n")
    print_table(summ, a.horizon)
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        json.dump({"summary": {f"{v}@{fps:g}": s for (v, fps), s in summ.items()}, "rows": all_rows},
                  open(a.json, "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
