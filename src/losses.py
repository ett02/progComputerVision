"""Loss per heatmap: MSE mascherata sulla visibilita', con OHKM opzionale (parametro `topk`)."""
from __future__ import annotations

import torch
import torch.nn as nn


class JointsMSELoss(nn.Module):
    """0.5 * MSE per keypoint, pesata con `target_weight` (0 per keypoint non annotati).

    topk=None -> MSE standard: media su tutti i keypoint.
    topk=K    -> OHKM (Online Hard Keypoints Mining): per ogni persona si mediano solo i K
                 keypoint con loss piu' alta (concentra il gradiente sui giunti difficili).
    """

    def __init__(self, topk: int | None = None):
        super().__init__()
        self.topk = topk

    def forward(self, pred: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        b, k = pred.shape[:2]
        sq = (pred.float().reshape(b, k, -1) - target.float().reshape(b, k, -1)) ** 2
        per_joint = 0.5 * sq.mean(dim=2) * weight.float().reshape(b, k)  # (B, K)
        if self.topk is not None:
            per_joint = torch.topk(per_joint, k=min(self.topk, k), dim=1).values
        return per_joint.mean()
