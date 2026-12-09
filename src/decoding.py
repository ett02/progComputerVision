"""Decoding delle heatmap: argmax, DARK (Distribution-Aware), flip-test, riproiezione.

DARK (Zhang et al., CVPR 2020):
  1. modulazione: blur gaussiano della heatmap (rende la distribuzione piu' gaussiana)
  2. passaggio al logaritmo: per una gaussiana log(G) e' quadratica
  3. espansione di Taylor al 2o ordine nel massimo:  mu = m - H^{-1} * grad
Su una gaussiana perfetta il risultato e' esatto (errore sub-pixel ~ 0).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from .constants import flip_index
from .transforms import affine_points


def get_max_preds(heatmaps: np.ndarray):
    """heatmaps (N, K, H, W) -> coords (N, K, 2) interi (x, y) e maxvals (N, K)."""
    n, k, h, w = heatmaps.shape
    flat = heatmaps.reshape(n, k, -1)
    idx = flat.argmax(axis=2)
    maxvals = flat.max(axis=2)
    coords = np.stack([idx % w, idx // w], axis=-1).astype(np.float32)
    coords[maxvals <= 0] = 0.0
    return coords, maxvals


def gaussian_modulation(heatmaps: np.ndarray, kernel: int = 11) -> np.ndarray:
    """Blur gaussiano per canale preservando il massimo originale (passo 1 di DARK)."""
    out = heatmaps.copy()
    border = (kernel - 1) // 2
    n, k, h, w = heatmaps.shape
    for i in range(n):
        for j in range(k):
            orig_max = heatmaps[i, j].max()
            dr = np.zeros((h + 2 * border, w + 2 * border), dtype=np.float32)
            dr[border:-border, border:-border] = heatmaps[i, j]
            dr = cv2.GaussianBlur(dr, (kernel, kernel), 0)
            hm = dr[border:-border, border:-border]
            m = hm.max()
            if m > 0:
                hm = hm * (orig_max / m)
            out[i, j] = hm
    return out


def _taylor(log_hm: np.ndarray, coord: np.ndarray) -> np.ndarray:
    """Raffinamento di Taylor del 2o ordine su una singola heatmap logaritmica."""
    h, w = log_hm.shape
    px, py = int(coord[0]), int(coord[1])
    # differenze centrali a passo 1: esatte per una forma quadratica, servono solo i
    # vicini immediati (cosi' si raffinano anche i picchi a 1 pixel dal bordo)
    if 0 < px < w - 1 and 0 < py < h - 1:
        L = log_hm
        dx = 0.5 * (L[py, px + 1] - L[py, px - 1])
        dy = 0.5 * (L[py + 1, px] - L[py - 1, px])
        dxx = L[py, px + 1] - 2 * L[py, px] + L[py, px - 1]
        dyy = L[py + 1, px] - 2 * L[py, px] + L[py - 1, px]
        dxy = 0.25 * (L[py + 1, px + 1] - L[py - 1, px + 1] - L[py + 1, px - 1] + L[py - 1, px - 1])
        det = dxx * dyy - dxy ** 2
        if det != 0:
            hess_inv = np.array([[dyy, -dxy], [-dxy, dxx]]) / det
            offset = -hess_inv @ np.array([dx, dy])
            if np.all(np.abs(offset) < 1.5):  # protezione da derivate degeneri
                return coord + offset.astype(np.float32)
    return coord


def decode_heatmaps(heatmaps: np.ndarray, method: str = "dark", blur_kernel: int = 11):
    """heatmaps (N, K, H, W) -> coords (N, K, 2) sub-pixel in coordinate heatmap, maxvals.

    method: 'argmax' | 'quarter' (argmax + 0.25 verso il vicino maggiore) | 'dark'.
    """
    heatmaps = np.asarray(heatmaps, dtype=np.float32)
    coords, maxvals = get_max_preds(heatmaps)
    n, k, h, w = heatmaps.shape
    if method == "argmax":
        return coords, maxvals
    if method == "quarter":
        for i in range(n):
            for j in range(k):
                hm = heatmaps[i, j]
                px, py = int(coords[i, j, 0]), int(coords[i, j, 1])
                if 0 < px < w - 1 and 0 < py < h - 1:
                    diff = np.array([hm[py, px + 1] - hm[py, px - 1], hm[py + 1, px] - hm[py - 1, px]])
                    coords[i, j] += np.sign(diff) * 0.25
        return coords, maxvals
    if method == "dark":
        hms = gaussian_modulation(heatmaps, blur_kernel) if blur_kernel and blur_kernel > 1 else heatmaps
        log_hms = np.log(np.maximum(hms, 1e-10))
        for i in range(n):
            for j in range(k):
                coords[i, j] = _taylor(log_hms[i, j], coords[i, j])
        return coords, maxvals
    raise ValueError(f"metodo di decoding sconosciuto: {method}")


def hm_to_original(coords_hm: np.ndarray, inv_mats: np.ndarray) -> np.ndarray:
    """Riproietta (N, K, 2) coordinate heatmap -> immagine originale con le inverse (N, 2, 3)."""
    out = np.zeros_like(coords_hm, dtype=np.float32)
    for i in range(coords_hm.shape[0]):
        out[i] = affine_points(coords_hm[i], inv_mats[i])
    return out


@torch.no_grad()
def predict_heatmaps(model, images: torch.Tensor, flip_test: bool = True,
                     amp_dtype: torch.dtype | None = torch.bfloat16) -> torch.Tensor:
    """Forward con flip-test opzionale.

    Grazie alla trasformazione unbiased (UDP) il flip del crop corrisponde esattamente al
    flip della heatmap: non serve lo shift di 1 pixel usato nelle implementazioni classiche.
    """
    device_type = images.device.type
    use_amp = amp_dtype is not None and device_type == "cuda"
    with torch.autocast(device_type=device_type, dtype=amp_dtype or torch.float32, enabled=use_amp):
        hm = model(images).float()
        if flip_test:
            hm_f = model(torch.flip(images, dims=[3])).float()
            hm_f = torch.flip(hm_f, dims=[3])[:, flip_index()]
            hm = 0.5 * (hm + hm_f)
    return hm
