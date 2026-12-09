"""Loss per heatmap: MSE mascherata e MSE con Online Hard Keypoint Mining (OHKM)."""
from __future__ import annotations

import torch
import torch.nn as nn


class JointsMSELoss(nn.Module):
    """0.5 * MSE per keypoint, pesata con target_weight (0 per keypoint non annotati).

    joint_weights (opzionale, K): peso fisso per articolazione (es. polsi/caviglie > 1).
    """

    def __init__(self, joint_weights: list[float] | None = None):
        super().__init__()
        jw = torch.tensor(joint_weights, dtype=torch.float32) if joint_weights is not None else None
        self.register_buffer("joint_weights", jw, persistent=False)

    def per_joint(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor):
        """Loss (B, K) media sui pixel, gia' moltiplicata per i pesi."""
        b, k = pred.shape[:2]
        pred = pred.float().reshape(b, k, -1)
        target = target.float().reshape(b, k, -1)
        w = weight.float().reshape(b, k)
        if self.joint_weights is not None:
            w = w * self.joint_weights.to(w.device)[None]
        return 0.5 * ((pred - target) ** 2).mean(dim=2) * w

    def forward(self, pred, target, weight):
        return self.per_joint(pred, target, weight).mean()


class JointsOHKMMSELoss(JointsMSELoss):
    """OHKM: per ogni istanza si mediano solo i `topk` keypoint con loss piu' alta."""

    def __init__(self, topk: int = 8, joint_weights: list[float] | None = None):
        super().__init__(joint_weights)
        self.topk = topk

    def forward(self, pred, target, weight):
        lj = self.per_joint(pred, target, weight)  # (B, K)
        topk_vals, _ = torch.topk(lj, k=min(self.topk, lj.shape[1]), dim=1)
        return topk_vals.mean()


class CombinedLoss(nn.Module):
    """MSE + lambda * OHKM (variante 'ibrida' opzionale)."""

    def __init__(self, topk: int = 8, ohkm_weight: float = 1.0, joint_weights=None):
        super().__init__()
        self.mse = JointsMSELoss(joint_weights)
        self.ohkm = JointsOHKMMSELoss(topk, joint_weights)
        self.ohkm_weight = ohkm_weight

    def forward(self, pred, target, weight):
        return self.mse(pred, target, weight) + self.ohkm_weight * self.ohkm(pred, target, weight)


def build_loss(cfg: dict) -> nn.Module:
    name = cfg.get("name", "mse").lower()
    jw = cfg.get("joint_weights")
    if name == "mse":
        return JointsMSELoss(jw)
    if name == "ohkm":
        return JointsOHKMMSELoss(cfg.get("topk", 8), jw)
    if name == "mse+ohkm":
        return CombinedLoss(cfg.get("topk", 8), cfg.get("ohkm_weight", 1.0), jw)
    raise ValueError(f"loss sconosciuta: {name}")
