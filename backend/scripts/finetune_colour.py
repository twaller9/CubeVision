"""Fine-tune the sticker colour CNN on real patches from a video with a KNOWN cube state.

The 5-minute scan video (scripts/scan_eval.py) shows one scrambled cube whose state we know,
so every sticker patch the pipeline cut out of it (cached by scan_eval_cache.py with its
patches) can be labelled: each detected face is matched to the (face, rotation) of the true
cube that explains its CNN probabilities best, and only clear matches are used. Patches the
current model calls "occluded" keep that label (fingers, background).

    # 2-fold check (train on one half of the video, measure on the other)
    .venv/bin/python scripts/finetune_colour.py --variants crop504,crop720 --train-range 0:150 --out /tmp/c_a.pt
    # final model on everything
    .venv/bin/python scripts/finetune_colour.py --variants crop504,crop720 --out models/cpu/colour.pt

Synthetic training patches (../data/vision/patches/train) are mixed in so the model keeps
working on other cubes.
"""
from __future__ import annotations

import argparse
import math
import pickle
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from cubevision.cube import FACES  # noqa: E402
from cubevision.vision.colour import ColourNet, _augment, fit_temperature, predict_logits, to_tensor  # noqa: E402
from scan_eval import DATA, truth_state  # noqa: E402

COLS = "WYROGB"


def _rot_perm(k):
    idx = np.arange(9).reshape(3, 3)
    for _ in range(k):
        idx = np.array([[idx[2 - c][r] for c in range(3)] for r in range(3)])
    return idx.reshape(-1)


ROTS = [_rot_perm(k) for k in range(4)]


def label_faces(frames: dict, truth: str, margin: float = 4.0, t_range=None, clf=None):
    """-> patches (N,32,32,3), labels (N,), frame idx (N,), stats"""
    truth_lbl = np.array([COLS.index(c) for c in truth]).reshape(6, 9)
    hyps = np.stack([truth_lbl[f][ROTS[k]] for f in range(6) for k in range(4)])        # (24, 9)
    X, Y, FI = [], [], []
    n_faces = n_used = 0
    for fi, raw in sorted(frames.items()):
        if t_range and not (t_range[0] <= fi / 30 < t_range[1]):
            continue
        if raw.patches is None:
            continue
        for j, d in enumerate(raw.faces):
            if d.score < 0.35:
                continue
            n_faces += 1
            p = d.probs if clf is None else clf(raw.patches[9 * j:9 * j + 9])   # (9, 7) lattice order
            vis = p[:, 6] < 0.5
            if vis.sum() < 5:
                continue
            lp = np.log(p[:, :6] + 1e-3)
            sc = (lp[np.arange(9)[None], hyps] * vis[None]).sum(1)                     # (24,)
            o = np.argsort(sc)[::-1]
            if sc[o[0]] - sc[o[1]] < margin:
                continue
            n_used += 1
            lbl = np.where(vis, hyps[o[0]], 6)
            X.append(raw.patches[9 * j:9 * j + 9])
            Y.append(lbl)
            FI += [fi] * 9
    if not X:
        return np.zeros((0, 32, 32, 3), np.uint8), np.zeros(0, int), np.zeros(0, int), (n_faces, 0)
    return np.concatenate(X), np.concatenate(Y), np.array(FI), (n_faces, n_used)


def load_real(variants, t_range, data: Path, margin: float, clf=None):
    truth = truth_state()
    xs, ys, fis = [], [], []
    for v in variants:
        with open(data / "cache" / f"{v}.pkl", "rb") as f:
            frames = pickle.load(f)["frames"]
        x, y, fi, st = label_faces(frames, truth, margin, t_range, clf)
        print(f"{v}: {st[1]}/{st[0]} faces labelled, {len(y)} patches, classes {np.bincount(y, minlength=7)}",
              flush=True)
        xs.append(x)
        ys.append(y)
        fis.append(fi)
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(fis)


def accuracy(net, x, y, T=1.0):
    if not len(y):
        return float("nan"), float("nan")
    lg = predict_logits(net, x) / T
    pred = lg.argmax(1).numpy()
    vis = y < 6
    return float((pred[vis] == y[vis]).mean()), float((pred == y).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="crop504")
    ap.add_argument("--data", type=Path, default=DATA)
    ap.add_argument("--base", type=Path, default=ROOT / "models" / "cpu" / "colour.pt")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--train-range", default=None, help="seconds a:b of the video to train on (rest = validation)")
    ap.add_argument("--synth", type=int, default=30000, help="synthetic patches mixed in")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--margin", type=float, default=4.0)
    ap.add_argument("--label-model", type=Path, default=None,
                    help="colour model whose probabilities pick the face matches (default: the cached ones)")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    variants = a.variants.split(",")
    clf = None
    if a.label_model:
        from cubevision.vision.colour import ColourClassifier
        clf = ColourClassifier(a.label_model)
    x, y, fi = load_real(variants, None, a.data, a.margin, clf)
    if a.train_range:
        t0, t1 = (float(v) for v in a.train_range.split(":"))
        tr = (fi / 30 >= t0) & (fi / 30 < t1)
    else:
        tr = np.ones(len(y), bool)
        # hold out every 10th second for the temperature / sanity numbers
        tr = (fi // 30) % 10 != 7
    xtr, ytr, xva, yva = x[tr], y[tr], x[~tr], y[~tr]
    sx, sy = np.zeros((0, 32, 32, 3), np.uint8), np.zeros(0, int)
    if a.synth:
        z = np.load(a.data.parent / "vision" / "patches" / "train" / "shard_0000.npz")
        idx = rng.choice(len(z["y"]), min(a.synth, len(z["y"])), replace=False)
        sx, sy = z["x"][idx], z["y"][idx].astype(int)
    ck = torch.load(a.base, map_location="cpu", weights_only=False)
    net = ColourNet(ck.get("width", 32))
    net.load_state_dict(ck["state_dict"])
    print(f"real train {len(ytr)} val {len(yva)}; synth {len(sy)}", flush=True)
    print(f"base model: val acc (visible) {accuracy(net, xva, yva)[0]:.3f}  train-part {accuracy(net, xtr, ytr)[0]:.3f}",
          flush=True)
    X = np.concatenate([xtr, sx])
    Y = np.concatenate([ytr, sy])
    xt, yt = to_tensor(X), torch.from_numpy(Y)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    batch = 256
    steps = a.epochs * math.ceil(len(Y) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.1)
    t_start = time.time()
    for ep in range(a.epochs):
        net.train()
        perm = torch.randperm(len(Y))
        tot = 0.0
        for i in range(0, len(Y), batch):
            b = perm[i:i + batch]
            loss = F.cross_entropy(net(_augment(xt[b])), yt[b], label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        va = accuracy(net, xva, yva)
        print(f"epoch {ep + 1}/{a.epochs}: loss {tot / len(Y):.3f}  val acc visible {va[0]:.3f} all {va[1]:.3f} "
              f"({time.time() - t_start:.0f}s)", flush=True)
    net.eval()
    T = 1.0
    if len(yva):
        T = fit_temperature(predict_logits(net, xva), torch.from_numpy(yva))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": {k: v.detach().clone() for k, v in net.state_dict().items()}, "temperature": T,
                "width": ck.get("width", 32), "classes": COLOURS_CLASSES, "finetuned_on": variants,
                "train_range": a.train_range}, a.out)
    print(f"saved {a.out} (T={T:.2f})")


COLOURS_CLASSES = COLS + "?"

if __name__ == "__main__":
    main()
