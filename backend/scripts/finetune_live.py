"""Fine-tune the sticker colour CNN on scans recorded by the server (data/diagnostics/<run>).

The 5-minute video the colour model was tuned on was filmed in warm light. A live scan in
cool office light read far worse (greens came out unreadable), although the six colours are
trivially separable by hue there. So for a recorded run whose cube state is known, every
sticker patch is labelled by matching the face's hue-based reading to the (face, rotation)
of the true cube that explains it, and the CNN is fine-tuned on those patches together with
the video patches and the synthetic set.

    # truth of a run, from hue votes + the legal-cube fit (prints the 54-colour state)
    .venv/bin/python scripts/finetune_live.py truth <run>
    # train on part of the run, validate on the rest
    .venv/bin/python scripts/finetune_live.py train --run <run>=<state> --val-from 70 --out /tmp/c.pt
    # final
    .venv/bin/python scripts/finetune_live.py train --run <run>=<state> --out models/cpu/colour.pt

`--until` cuts a run (seconds) e.g. when the camera wandered off the cube. Caches of the
network outputs go to ../../data/live_cache/.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

DIAG = ROOT / "data" / "diagnostics"
CACHE = ROOT.parents[1] / "data" / "live_cache"
COLS = "WYROGB"


def run_dir(name: str) -> Path:
    p = Path(name)
    if p.is_dir():
        return p
    hit = sorted(d for d in DIAG.iterdir() if d.is_dir() and name in d.name)
    if not hit:
        sys.exit(f"no run matching {name!r} in {DIAG}")
    return hit[-1]


def hue_class(bgr: np.ndarray) -> np.ndarray:
    """(N, 3) median BGR -> class index 0..5 (WYROGB) or 6 = can't tell. Cool/neutral light only."""
    hsv = cv2.cvtColor(bgr.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    out = np.full(len(hsv), 6)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    col = s >= 75
    out[~col & (v > 110)] = 0
    out[col & ((h >= 165) | (h < 4))] = 2
    out[col & (h >= 4) & (h < 18)] = 3
    out[col & (h >= 24) & (h < 44)] = 1
    out[col & (h >= 48) & (h < 75)] = 4
    out[col & (h >= 92) & (h < 116)] = 5
    return out


def hue_clf(patches: np.ndarray) -> np.ndarray:
    """Patches (9, 32, 32, 3) -> pseudo-probabilities (9, 7) for finetune_colour.label_faces."""
    med = np.median(patches[:, 10:22, 10:22].reshape(len(patches), -1, 3), axis=1)
    k = hue_class(med)
    p = np.full((len(patches), 7), 1e-4, np.float32)
    p[np.arange(len(k)), k] = 1.0
    return p


def cache_run(run: Path, until: float | None, threads: int = 6) -> dict:
    """infer_raw (with patches) for every recorded frame -> {frame key: RawFrame}; key/30 = seconds."""
    CACHE.mkdir(parents=True, exist_ok=True)
    cp = CACHE / f"{run.name}.pkl"
    if cp.exists():
        return pickle.load(open(cp, "rb"))
    import torch
    from cubevision.vision.plugin import CubeVisionPlugin, VisionConfig
    torch.set_num_threads(threads)
    plugin = CubeVisionPlugin(config=VisionConfig(det_conf=0.1, pose_conf=0.1, track_box=False))
    plugin.keep_patches = True
    frames = {}
    lines = [json.loads(x) for x in (run / "frames.jsonl").read_text().splitlines() if x.strip()]
    t0 = time.time()
    for n, f in enumerate(lines):
        img = cv2.imread(str(run / f["file"]))
        if img is None:
            continue
        frames[int(round(f["t"] * 30))] = plugin.infer_raw(img)
        if n % 300 == 0:
            print(f"  cached {n}/{len(lines)} ({time.time() - t0:.0f}s)", flush=True)
    pickle.dump(frames, open(cp, "wb"))
    return frames


def cut(frames: dict, until: float | None) -> dict:
    return {k: v for k, v in frames.items() if until is None or k / 30 < until}


def truth(run: Path, until: float | None):
    """Hue votes per face (aligned over the four rotations), then the most likely legal cube."""
    from cubevision.assemble import FaceObservation, ScanBuffer
    from cubevision.pieces import validate
    from cubevision.solver.cfop import DEFAULT_SCHEME
    frames = cut(cache_run(run, until), until)
    grids = []
    for raw in frames.values():
        if raw.patches is None:
            continue
        for j, d in enumerate(raw.faces):
            if d.score < 0.5:
                continue
            k = hue_clf(raw.patches[9 * j:9 * j + 9]).argmax(1)
            if k[4] < 6:
                grids.append(k)
    rots = [np.rot90(np.arange(9).reshape(3, 3), -r).reshape(-1) for r in range(4)]
    buf = ScanBuffer(dict(DEFAULT_SCHEME))
    for c in range(6):
        gs = [g for g in grids if g[4] == c]
        if not gs:
            sys.exit(f"never saw the {COLS[c]} face")
        ref = gs[0]
        for _ in range(3):
            votes = np.zeros((9, 7))
            for g in gs:
                best = max((g[r] for r in rots), key=lambda a: int(((a == ref) & (a < 6)).sum()))
                votes[np.arange(9), best] += 1
            ref = votes[:, :6].argmax(1)
        agree = votes[np.arange(9), ref] / np.maximum(votes[:, :6].sum(1), 1)
        g = "".join(COLS[i] for i in ref)
        print(f"  {COLS[c]}: {g[:3]} {g[3:6]} {g[6:]}  views {len(gs):4d}  weakest sticker agreement {agree.min():.2f}")
        for _ in range(3):
            buf.add(FaceObservation.from_dict({"grid": [list(g[0:3]), list(g[3:6]), list(g[6:9])],
                                               "confidence": [[0.99] * 3] * 3}))
    res = buf.assemble()
    ok = bool(res.state) and validate(res.state).ok
    print(f"  legal cube: {res.ok}, margin {res.margin:.1f}, stickers overruled {res.disagree}, valid {ok}")
    print(res.state)
    return res.state if res.ok and ok else None


def train(a):
    import torch
    import torch.nn.functional as F
    from cubevision.vision.colour import ColourClassifier, ColourNet, _augment, fit_temperature, predict_logits, to_tensor
    import finetune_colour as fc
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    base_clf = ColourClassifier(a.base)
    dev = a.device if a.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"training on {dev}", flush=True)

    def acc(x, y):
        """Accuracy on stickers that are a colour (not the occluded class)."""
        if not len(y):
            return float("nan")
        pred = predict_logits(net, x, device=dev).argmax(1).numpy()
        vis = y < 6
        return float((pred[vis] == y[vis]).mean())
    parts = []          # (name, x, y, is_train mask)
    for spec in a.run:
        name, state = spec.split("=")
        run = run_dir(name)
        frames = cut(cache_run(run, a.until), a.until)
        x, y, fi, st = fc.label_faces(frames, state.upper(), a.margin, None, hue_clf)
        # where the hue reading disagrees with the true colour the sticker is blurred, lit oddly or
        # under a finger: not a clean example of either class, leave it out
        hue = hue_class(np.median(x[:, 10:22, 10:22].reshape(len(x), -1, 3), axis=1))
        keep = hue == y
        print(f"{run.name}: {st[1]}/{st[0]} faces labelled, {len(y)} patches, {keep.sum()} kept, "
              f"classes {np.bincount(y[keep], minlength=7)}", flush=True)
        x, y, fi = x[keep], y[keep], fi[keep]
        tr = fi / 30 < a.val_from if a.val_from else (fi // 30) % 10 != 7
        parts.append((run.name, x, y, tr))
    if a.video:
        x, y, fi = fc.load_real(a.video.split(","), None, fc.DATA, 4.0, base_clf)
        parts.append(("video", x, y, (fi // 30) % 10 != 7))
    sx, sy = np.zeros((0, 32, 32, 3), np.uint8), np.zeros(0, int)
    if a.synth:
        z = np.load(fc.DATA.parent / "vision" / "patches" / "train" / "shard_0000.npz")
        idx = rng.choice(len(z["y"]), min(a.synth, len(z["y"])), replace=False)
        sx, sy = z["x"][idx], z["y"][idx].astype(int)
    ck = torch.load(a.base, map_location="cpu", weights_only=False)
    net = ColourNet(ck.get("width", 32))
    net.load_state_dict(ck["state_dict"])
    net.to(dev)

    def report(tag):
        for name, x, y, tr in parts:
            va = acc(x[~tr], y[~tr])
            trn = acc(x[tr][:20000], y[tr][:20000])
            print(f"  {tag} {name:32} val acc {va:.3f} (n={int((~tr).sum())})  train acc {trn:.3f}", flush=True)
    report("base ")
    # live patches are few next to the video's: repeat them so each domain weighs about the same
    xs, ys = [sx], [sy]
    n_video = max((int(tr.sum()) for name, _, _, tr in parts if name == "video"), default=0)
    for name, x, y, tr in parts:
        rep = 1 if name == "video" else max(1, min(a.max_repeat, round(n_video / max(1, int(tr.sum())) / max(1, len(a.run)))))
        xs += [x[tr]] * rep
        ys += [y[tr]] * rep
        print(f"  {name}: {int(tr.sum())} train patches x{rep}")
    X, Y = np.concatenate(xs), np.concatenate(ys)
    xt, yt = to_tensor(X), torch.from_numpy(Y)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    batch = 256
    steps = a.epochs * math.ceil(len(Y) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    t0 = time.time()
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(Y))
        tot = 0.0
        for i in range(0, len(Y), batch):
            b = perm[i:i + batch]
            # the augmentation draws its random numbers on the CPU, so augment first, then move
            loss = F.cross_entropy(net(_augment(xt[b]).to(dev)), yt[b].to(dev), label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        net.eval()
        print(f"epoch {ep + 1}/{a.epochs}: loss {tot / len(Y):.3f} ({time.time() - t0:.0f}s)", flush=True)
        report(f"ep{ep + 1}  ")
    net.eval()
    xv = np.concatenate([x[~tr] for _, x, _, tr in parts])
    yv = np.concatenate([y[~tr] for _, _, y, tr in parts])
    T = fit_temperature(predict_logits(net, xv, device=dev), torch.from_numpy(yv)) if len(yv) else 1.0
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}, "temperature": T,
                "width": ck.get("width", 32), "classes": COLS + "?",
                "finetuned_on": [p[0] for p in parts], "val_from": a.val_from}, a.out)
    print(f"saved {a.out} (T={T:.2f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("truth")
    t.add_argument("run")
    t.add_argument("--until", type=float, default=None)
    r = sub.add_parser("train")
    r.add_argument("--run", action="append", required=True, help="<run>=<54-colour state>; repeatable")
    r.add_argument("--until", type=float, default=None)
    r.add_argument("--val-from", type=float, default=None, help="seconds: train before, validate after")
    r.add_argument("--video", default="crop504", help="5-min video variants to keep training on ('' = none)")
    r.add_argument("--base", type=Path, default=ROOT / "models" / "cpu" / "colour.pt")
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--synth", type=int, default=30000)
    r.add_argument("--epochs", type=int, default=4)
    r.add_argument("--lr", type=float, default=1e-3)
    r.add_argument("--threads", type=int, default=6)
    r.add_argument("--margin", type=float, default=4.0)
    r.add_argument("--max-repeat", type=int, default=8)
    r.add_argument("--device", default="auto", help="auto | cpu | cuda")
    a = ap.parse_args()
    if a.cmd == "truth":
        truth(run_dir(a.run), a.until)
    else:
        train(a)


if __name__ == "__main__":
    main()
