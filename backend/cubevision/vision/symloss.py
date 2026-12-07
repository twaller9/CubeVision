"""Rotation-invariant keypoint loss for the face lattice.

A cube face looks the same after a quarter turn, so which lattice corner is "index 0" is
arbitrary. The labels use an image-space rule (row 0 = upper edge), which jumps when a
face is rotated ~45 deg. Here the keypoint loss of every face instance is the minimum
over the 4 cyclic re-indexings of its ground-truth lattice, so the model may predict
any of them and is never punished at the rule's discontinuity.
"""
from __future__ import annotations

import torch
from ultralytics.models.yolo.pose import PoseTrainer
from ultralytics.nn.tasks import PoseModel
from ultralytics.utils import RANK
from ultralytics.utils.loss import v8PoseLoss
from ultralytics.utils.ops import xyxy2xywh

from .common import LATTICE_ROTS


class SymPoseLoss(v8PoseLoss):
    def __init__(self, model, *a, **kw):
        super().__init__(model, *a, **kw)
        self.rots = torch.as_tensor(LATTICE_ROTS, dtype=torch.long, device=self.device)

    def calculate_keypoints_loss(self, masks, target_gt_idx, keypoints, stride_tensor, target_bboxes, pred_kpts):
        kpts_loss = torch.zeros((), device=self.device)
        kpts_obj_loss = torch.zeros((), device=self.device)
        if not masks.any():
            return kpts_loss, kpts_obj_loss
        target_bboxes /= stride_tensor
        gt_kpt = keypoints[masks.nonzero(as_tuple=True)[0], target_gt_idx[masks]]
        gt_kpt[..., :2] /= stride_tensor.view(1, -1).expand(masks.shape[0], -1)[masks][:, None, None]
        area = xyxy2xywh(target_bboxes[masks])[:, 2:].prod(1, keepdim=True)          # (n, 1)
        pred_kpt = pred_kpts[masks]                                                  # (n, 16, 3)
        sig = self.keypoint_loss.sigmas                                              # (16,)

        per_rot, masks_rot = [], []
        for perm in self.rots:
            g = gt_kpt[:, perm]
            m = g[..., 2] != 0
            d = (pred_kpt[..., 0] - g[..., 0]).pow(2) + (pred_kpt[..., 1] - g[..., 1]).pow(2)
            e = d / ((2 * sig).pow(2) * (area + 1e-9) * 2)
            factor = m.shape[1] / (m.sum(1) + 1e-9)
            per_rot.append(factor * ((1 - torch.exp(-e)) * m).mean(1))                # (n,)
            masks_rot.append(m)
        per_rot = torch.stack(per_rot, 1)                                            # (n, 4)
        best = per_rot.argmin(1)
        kpts_loss = per_rot.gather(1, best[:, None]).mean()
        if pred_kpt.shape[-1] == 3:
            m_best = torch.stack(masks_rot, 1)[torch.arange(len(best), device=best.device), best]
            kpts_obj_loss = self.bce_pose(pred_kpt[..., 2], m_best.float())
        return kpts_loss, kpts_obj_loss


class SymPoseModel(PoseModel):
    def init_criterion(self):
        return SymPoseLoss(self)


class SymPoseTrainer(PoseTrainer):
    def get_model(self, cfg=None, weights=None, verbose=True):
        model = self.set_model_names_for_load(
            SymPoseModel(cfg, nc=self.data["nc"], ch=self.data["channels"], data_kpt_shape=self.data["kpt_shape"],
                         verbose=verbose and RANK == -1))
        if weights:
            model.load(weights)
        return model


def to_plain_checkpoint(path) -> None:
    """Rewrite a checkpoint so it unpickles as a stock PoseModel (no import of this module needed)."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    for k in ("model", "ema"):
        m = ckpt.get(k)
        if m is not None and isinstance(m, SymPoseModel):
            m.__class__ = PoseModel
            if hasattr(m, "criterion"):
                m.criterion = None
    torch.save(ckpt, path)
