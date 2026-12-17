"""Decoding delle heatmap: argmax, DARK (Distribution-Aware), Flip-Test e riproiezione.

DARK (Zhang et al., CVPR 2020):
  1. modulazione: blur gaussiano della heatmap (rende la distribuzione piu' liscia/gaussiana);
  2. logaritmo: per una gaussiana, log(G) e' una parabola quadratica;
  3. sviluppo di Taylor al 2o ordine nel massimo: mu = m - H^{-1} * grad.
Su una gaussiana perfetta l'errore sub-pixel e' ~0.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch

from .constants import flip_index
from .transforms import affine_points


def get_max_preds(heatmaps: np.ndarray):
    """heatmaps (N, K, H, W) -> coordinate intere (N, K, 2) e valori di picco (N, K)."""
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
    """Raffinamento sub-pixel di Taylor del 2o ordine su una heatmap logaritmica."""
    h, w = log_hm.shape
    px, py = int(coord[0]), int(coord[1])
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
            if np.all(np.abs(offset) < 1.5):  # guardia contro derivate rumorose
                return coord + offset.astype(np.float32)
    return coord


def decode_heatmaps(heatmaps: np.ndarray, method: str = "dark", blur_kernel: int = 11):
    """heatmaps (N, K, H, W) -> coordinate sub-pixel (N, K, 2) in spazio heatmap e maxvals."""
    heatmaps = np.asarray(heatmaps, dtype=np.float32)
    coords, maxvals = get_max_preds(heatmaps)
    if method == "argmax":
        return coords, maxvals
    if method == "dark":
        hms = gaussian_modulation(heatmaps, blur_kernel) if blur_kernel and blur_kernel > 1 else heatmaps
        log_hms = np.log(np.maximum(hms, 1e-10))
        for i in range(heatmaps.shape[0]):
            for j in range(heatmaps.shape[1]):
                coords[i, j] = _taylor(log_hms[i, j], coords[i, j])
        return coords, maxvals
    raise ValueError(f"metodo di decoding sconosciuto: {method}")


def hm_to_original(coords_hm: np.ndarray, inv_mats: np.ndarray) -> np.ndarray:
    """Riproietta (N, K, 2) da spazio heatmap a immagine originale tramite le inverse (N, 2, 3)."""
    out = np.zeros_like(coords_hm, dtype=np.float32)
    for i in range(coords_hm.shape[0]):
        out[i] = affine_points(coords_hm[i], inv_mats[i])
    return out


@torch.no_grad()
def predict_heatmaps(model, images: torch.Tensor, flip_test: bool = True,
                     amp_dtype: torch.dtype | None = torch.bfloat16) -> torch.Tensor:
    """Forward di `VitPoseForPoseEstimation` con Flip-Test (TTA) opzionale.

    Grazie a UDP il flip del crop coincide esattamente con il flip della heatmap (nessuno shift).
    """
    device_type = images.device.type
    use_amp = amp_dtype is not None and device_type == "cuda"
    with torch.autocast(device_type=device_type, dtype=amp_dtype or torch.float32, enabled=use_amp):
        hm = model(images).heatmaps.float()
        if flip_test:
            hm_f = model(torch.flip(images, dims=[3])).heatmaps.float()
            hm_f = torch.flip(hm_f, dims=[3])[:, flip_index()]
            hm = 0.5 * (hm + hm_f)
    return hm
