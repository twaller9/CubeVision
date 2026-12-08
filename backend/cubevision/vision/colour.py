"""Sticker colour classifier (W Y R O G B + occluded) on 32x32 unwarped patches,
plus optional per-session colour calibration from the face centres."""
from __future__ import annotations

import math
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import COLOURS, N_CLASSES, OCCLUDED, PATCH


class ColourNet(nn.Module):
    """~60k params. Input: (N, 3, 32, 32) RGB in [0, 1]."""

    def __init__(self, width: int = 32):
        super().__init__()
        w = width

        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))

        self.features = nn.Sequential(
            block(3, w), block(w, w), nn.MaxPool2d(2),            # 16
            block(w, 2 * w), block(2 * w, 2 * w), nn.MaxPool2d(2),  # 8
            block(2 * w, 2 * w), nn.AdaptiveAvgPool2d(1))
        # global colour statistics of the central region help with glare / lighting
        self.head = nn.Sequential(nn.Linear(2 * w + 6, 64), nn.ReLU(inplace=True), nn.Dropout(0.1),
                                  nn.Linear(64, N_CLASSES))

    def forward(self, x):
        c = x[:, :, 8:24, 8:24]
        stats = torch.cat([c.mean((2, 3)), c.std((2, 3))], 1)
        return self.head(torch.cat([self.features(x).flatten(1), stats], 1))


def to_tensor(patches_bgr: np.ndarray) -> torch.Tensor:
    """(N, 32, 32, 3) BGR uint8 -> (N, 3, 32, 32) RGB float."""
    x = torch.from_numpy(np.ascontiguousarray(patches_bgr[..., ::-1])).float().div_(255)
    return x.permute(0, 3, 1, 2).contiguous()


class ColourClassifier:
    def __init__(self, path: str | Path, device: str = "cpu"):
        ck = torch.load(path, map_location=device, weights_only=False)
        self.net = ColourNet(ck.get("width", 32)).to(device).eval()
        self.net.load_state_dict(ck["state_dict"])
        self.T = float(ck.get("temperature", 1.0))
        self.device = device

    @torch.no_grad()
    def __call__(self, patches_bgr: np.ndarray) -> np.ndarray:
        if not len(patches_bgr):
            return np.zeros((0, N_CLASSES), np.float32)
        logits = self.net(to_tensor(patches_bgr).to(self.device)) / self.T
        return logits.softmax(1).cpu().numpy()


# ----------------------------------------------------------------------------- calibration
def patch_lab(patches_bgr: np.ndarray) -> np.ndarray:
    """Median Lab of the central 12x12 of each patch -> (N, 3) float."""
    c = patches_bgr[:, 10:22, 10:22]
    lab = cv2.cvtColor(c.reshape(-1, 12, 3), cv2.COLOR_BGR2LAB).reshape(c.shape).astype(np.float32)
    return np.median(lab.reshape(len(c), -1, 3), axis=1)


class SessionCalibrator:
    """Keeps an EMA prototype (Lab) per colour from confidently identified face centres
    and nudges sticker probabilities toward the prototype that matches best. Corrects
    a consistent lighting cast (e.g. warm light making red look orange) across frames."""

    def __init__(self, weight: float = 0.5, sigma: float = 14.0, ema: float = 0.2, min_obs: int = 3):
        self.weight, self.sigma, self.ema, self.min_obs = weight, sigma, ema, min_obs
        self.reset()

    def reset(self):
        self.proto = np.zeros((6, 3), np.float32)
        self.count = np.zeros(6, int)

    def update(self, colour_idx: int, lab: np.ndarray):
        if self.count[colour_idx] == 0:
            self.proto[colour_idx] = lab
        else:
            self.proto[colour_idx] += self.ema * (lab - self.proto[colour_idx])
        self.count[colour_idx] += 1

    def apply(self, probs: np.ndarray, lab: np.ndarray) -> np.ndarray:
        ready = self.count >= self.min_obs
        if self.weight <= 0 or ready.sum() < 2:
            return probs
        d2 = ((lab[:, None, :] - self.proto[None]) ** 2).sum(-1)        # (N, 6)
        loglik = -d2 / (2 * self.sigma ** 2)
        loglik[:, ~ready] = loglik[:, ready].max(1, keepdims=True) if ready.any() else 0  # neutral for unknown
        loglik -= loglik.max(1, keepdims=True)
        out = probs.copy()
        col = out[:, :6] * np.exp(self.weight * loglik)
        s = col.sum(1, keepdims=True)
        out[:, :6] = col / np.maximum(s, 1e-9) * out[:, :6].sum(1, keepdims=True)
        return out


class RedOrangeSplit:
    """Tells red from orange *relative to each other* within a session.

    From a single 32x32 patch red and orange are only an absolute hue apart, and that hue moves
    with the light and the camera's white balance: the orange of one room is the red of
    another (measured: orange at OpenCV hue 6 in one office scan, red at hue 5-15 in the warm
    video). Within one session, though, the two always sit in two tight clusters about 11 hue
    units apart. So: collect the Lab hue angle of every sticker the CNN calls red or orange;
    once those angles clearly form two clusters, the split between them decides red vs orange
    (the CNN's combined red+orange probability is kept, only its division changes). Until both
    colours have been seen, the CNN's own answer stands.
    """

    def __init__(self, keep: int = 3000, min_each: int = 45, min_frac: float = 0.08, min_sep: float = 12.0,
                 min_ratio: float = 3.0, tau: float = 2.5, chroma_min: float = 38.0, refit_every: int = 45):
        self.keep, self.min_each, self.min_frac = keep, min_each, min_frac
        self.min_sep, self.min_ratio, self.tau, self.chroma_min = min_sep, min_ratio, tau, chroma_min
        self.refit_every = refit_every
        self.reset()

    def reset(self):
        self.angles: deque[float] = deque(maxlen=self.keep)
        self.split: float | None = None        # Lab hue angle (degrees) between the red and the orange cluster
        self.centres: tuple[float, float] | None = None
        self._since = 0

    @staticmethod
    def hue(lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(N, 3) OpenCV 8-bit Lab -> hue angle in degrees (red ~ 30-45, orange ~ 50-70, yellow > 80), chroma."""
        a, b = lab[:, 1] - 128.0, lab[:, 2] - 128.0
        return np.degrees(np.arctan2(b, a)), np.hypot(a, b)

    def _candidates(self, probs: np.ndarray, lab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ang, chroma = self.hue(lab)
        ro = probs[:, COLOURS.index("R")] + probs[:, COLOURS.index("O")]
        return ang, (ro >= 0.6) & (chroma >= self.chroma_min) & (ang > -20) & (ang < 80)

    def update(self, probs: np.ndarray, lab: np.ndarray) -> None:
        """probs: the CNN's own (N, 7), before `apply`."""
        ang, m = self._candidates(probs, lab)
        if not m.any():
            return
        self.angles.extend(float(v) for v in ang[m])
        self._since += int(m.sum())
        if self._since >= self.refit_every:
            self._since = 0
            self._fit()

    def _fit(self) -> None:
        x = np.fromiter(self.angles, float)
        if len(x) < 2 * self.min_each:
            return
        lo, hi = np.percentile(x, [15, 85])
        for _ in range(12):                                   # 1-D 2-means
            cut = (lo + hi) / 2
            a, b = x[x < cut], x[x >= cut]
            if not len(a) or not len(b):
                break
            lo, hi = float(a.mean()), float(b.mean())
        else:
            n_min = min(len(a), len(b))
            spread = math.sqrt((a.var() * len(a) + b.var() * len(b)) / len(x))
            if (n_min >= self.min_each and n_min >= self.min_frac * len(x) and hi - lo >= self.min_sep
                    and (hi - lo) / max(spread, 1e-6) >= self.min_ratio):
                # put the split in the gap, weighted by how tight each cluster is
                sa, sb = max(float(a.std()), 0.5), max(float(b.std()), 0.5)
                self.split = lo + (hi - lo) * sa / (sa + sb)
                self.centres = (lo, hi)
                return
        # (a split found earlier stays: the user may simply be looking at one of the two colours)

    def apply(self, probs: np.ndarray, lab: np.ndarray) -> np.ndarray:
        if self.split is None:
            return probs
        ang, chroma = self.hue(lab)
        r, o = COLOURS.index("R"), COLOURS.index("O")
        mass = probs[:, r] + probs[:, o]
        m = (mass >= 0.3) & (chroma >= self.chroma_min) & (ang > -20) & (ang < 80)
        if not m.any():
            return probs
        w = 1.0 / (1.0 + np.exp(-(ang[m] - self.split) / self.tau))        # P(orange | red or orange)
        out = probs.copy()
        out[m, o] = mass[m] * w
        out[m, r] = mass[m] * (1 - w)
        return out


# ----------------------------------------------------------------------------- training
def load_shards(d: Path, max_n: int | None = None, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    xs, ys = [], []
    for f in sorted(Path(d).glob("shard_*.npz")):
        z = np.load(f)
        xs.append(z["x"])
        ys.append(z["y"])
    x, y = np.concatenate(xs), np.concatenate(ys).astype(np.int64)
    if max_n and len(x) > max_n:
        idx = np.random.default_rng(seed).choice(len(x), max_n, replace=False)
        x, y = x[idx], y[idx]
    return x, y


def _augment(x: torch.Tensor) -> torch.Tensor:
    """x: (B, 3, 32, 32) RGB in [0,1]. Geometric + photometric (no hue shifts: hue is the label)."""
    k = int(torch.randint(4, (1,)))
    x = torch.rot90(x, k, (2, 3))
    if torch.rand(1) < 0.5:
        x = x.flip(3)
    B = x.shape[0]
    gain = 1 + 0.25 * (torch.rand(B, 1, 1, 1) - 0.5)            # exposure
    wb = 1 + 0.08 * (torch.rand(B, 3, 1, 1) - 0.5)              # white balance
    gamma = torch.exp(0.25 * (torch.rand(B, 1, 1, 1) - 0.5))
    x = (x.clamp(1e-4, 1) ** gamma) * gain * wb
    # random shift up to 3 px (keypoint error)
    dx, dy = (int(v) for v in torch.randint(-3, 4, (2,)))
    x = torch.roll(x, (dy, dx), (2, 3))
    x = x + 0.02 * torch.randn_like(x)
    return x.clamp(0, 1)


def fit_temperature(logits: torch.Tensor, y: torch.Tensor) -> float:
    best_T, best = 1.0, math.inf
    for T in np.linspace(0.5, 3.0, 26):
        nll = F.cross_entropy(logits / T, y).item()
        if nll < best:
            best, best_T = nll, float(T)
    return best_T


@torch.no_grad()
def predict_logits(net: nn.Module, x: np.ndarray, bs: int = 4096, device: str = "cpu") -> torch.Tensor:
    net.eval()
    out = [net(to_tensor(x[i:i + bs]).to(device)).cpu() for i in range(0, len(x), bs)]
    return torch.cat(out) if out else torch.zeros(0, N_CLASSES)


def train_colour(data_dir: Path, out_path: Path, epochs: int = 6, max_train: int | None = None,
                 batch: int = 512, lr: float = 3e-3, width: int = 32, device: str | None = None,
                 time_budget_s: float | None = None) -> dict:
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    xtr, ytr = load_shards(Path(data_dir) / "train", max_train)
    xva, yva = load_shards(Path(data_dir) / "val", 60000)
    print(f"colour: train {len(xtr)} patches {np.bincount(ytr, minlength=N_CLASSES)}, val {len(xva)}", flush=True)
    net = ColourNet(width).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    steps = epochs * math.ceil(len(xtr) / batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, lr, total_steps=steps, pct_start=0.15)
    xt = to_tensor(xtr)
    yt = torch.from_numpy(ytr)
    best_acc, best_state = -1.0, None
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(xt))
        tot = 0.0
        for i in range(0, len(xt), batch):
            b = perm[i:i + batch]
            xb = _augment(xt[b]).to(device)
            loss = F.cross_entropy(net(xb), yt[b].to(device), label_smoothing=0.05)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item() * len(b)
        lv = predict_logits(net, xva, device=device)
        acc = (lv.argmax(1).numpy() == yva).mean()
        print(f"colour epoch {ep + 1}/{epochs}: loss {tot / len(xt):.4f}  val acc {acc:.4f}  "
              f"({time.time() - t0:.0f}s)", flush=True)
        if acc > best_acc:
            best_acc, best_state = acc, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if time_budget_s and time.time() - t0 > time_budget_s:
            print("colour: time budget reached", flush=True)
            break
    net.load_state_dict(best_state)
    lv = predict_logits(net, xva, device=device)
    T = fit_temperature(lv, torch.from_numpy(yva))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": best_state, "temperature": T, "width": width, "classes": COLOURS + "?",
                "val_acc": float(best_acc)}, out_path)
    print(f"colour: saved {out_path} (val acc {best_acc:.4f}, T={T:.2f})", flush=True)
    return {"val_acc": float(best_acc), "temperature": T, "n_train": int(len(xtr))}
