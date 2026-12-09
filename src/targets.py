"""Generazione dei target: heatmap gaussiane sub-pixel (encoding unbiased/DARK) e pesi."""
from __future__ import annotations

import numpy as np


def generate_heatmaps(joints_hm: np.ndarray, weights: np.ndarray, heatmap_size, sigma: float):
    """joints_hm: (K, 2) in coordinate heatmap (float, NON arrotondate).

    weights: (K,) peso iniziale per keypoint (0 per non annotati).
    Restituisce heatmap (K, H, W) float32 e target_weight (K,) float32.
    I keypoint che cadono fuori dalla heatmap ricevono peso 0.
    """
    w_hm, h_hm = int(heatmap_size[0]), int(heatmap_size[1])
    k = joints_hm.shape[0]
    target = np.zeros((k, h_hm, w_hm), dtype=np.float32)
    tw = weights.astype(np.float32).copy()
    xs = np.arange(w_hm, dtype=np.float32)[None, :]
    ys = np.arange(h_hm, dtype=np.float32)[:, None]
    for j in range(k):
        if tw[j] <= 0:
            continue
        mx, my = joints_hm[j]
        if not np.isfinite(mx) or not np.isfinite(my):
            tw[j] = 0.0
            continue
        if mx < 0 or my < 0 or mx > w_hm - 1 or my > h_hm - 1:
            tw[j] = 0.0
            continue
        target[j] = np.exp(-((xs - mx) ** 2 + (ys - my) ** 2) / (2.0 * sigma ** 2))
    return target, tw
