"""Ponte Stadio 1 -> Stadio 2: ritaglio affine (UDP), heatmap gaussiane e augmentation geometriche.

Convenzione coordinate: 0-based, il centro del pixel (i, j) ha coordinate (x=j, y=i), la stessa
di `cv2.warpAffine`. La matrice affine usa `W-1` e `H-1` (Unbiased Data Processing, UDP):
    M = T(out_center) . S((out-1)/scale) . R(rot) . T(-center)
Cosi' pixel di input e pixel di heatmap sono allineati senza bias di mezzo pixel, e il flip
orizzontale coincide con l'esatta riflessione x -> (W-1) - x (niente shift di 1 pixel nel flip-test).
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .constants import FLIP_PAIRS, LOWER_BODY_IDS, UPPER_BODY_IDS


def bbox_to_center_scale(bbox, aspect_ratio: float = 0.75, padding: float = 1.25):
    """bbox [x1, y1, x2, y2] -> (center, scale) con aspect ratio fisso e +25% di contesto."""
    x1, y1, x2, y2 = [float(v) for v in bbox]
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    else:
        w = h * aspect_ratio
    return center, np.array([w * padding, h * padding], dtype=np.float32)


def get_affine_transform(center, scale, rot: float, output_size, flip: bool = False,
                         inv: bool = False) -> np.ndarray:
    """Matrice affine 2x3 da (center, scale, rot) a output_size = (W, H) (o inversa se inv=True)."""
    out_w, out_h = float(output_size[0]), float(output_size[1])
    cx, cy = float(center[0]), float(center[1])
    sw, sh = float(scale[0]), float(scale[1])

    t_src = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    r = math.radians(rot)
    c, s = math.cos(r), math.sin(r)
    rot_m = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=np.float64)
    scl = np.array([[(out_w - 1.0) / sw, 0, 0], [0, (out_h - 1.0) / sh, 0], [0, 0, 1]], dtype=np.float64)
    t_dst = np.array([[1, 0, (out_w - 1.0) * 0.5], [0, 1, (out_h - 1.0) * 0.5], [0, 0, 1]], dtype=np.float64)
    m = t_dst @ scl @ rot_m @ t_src
    if flip:
        m = np.array([[-1, 0, out_w - 1.0], [0, 1, 0], [0, 0, 1]], dtype=np.float64) @ m
    if inv:
        m = np.linalg.inv(m)
    return m[:2].astype(np.float32)


def affine_points(points: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Applica la matrice 2x3 `m` a punti (N, 2). I NaN restano NaN."""
    pts = np.asarray(points, dtype=np.float64)
    return (pts @ m[:, :2].T.astype(np.float64) + m[:, 2].astype(np.float64)).astype(np.float32)


def warp_crop(image: np.ndarray, m: np.ndarray, output_size) -> np.ndarray:
    """Ritaglio affine con padding nero automatico se la regione esce dai bordi."""
    return cv2.warpAffine(image, m, (int(output_size[0]), int(output_size[1])),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


def crop_person(img_rgb: np.ndarray, center, scale, input_size, heatmap_size,
                rot: float = 0.0, flip: bool = False):
    """Helper condiviso tra training e inferenza: ritaglia la persona e restituisce (crop, m_hm, inv_hm).

    `input_size` e `heatmap_size` sono in formato (H, W).
    """
    in_h, in_w = input_size
    hm_h, hm_w = heatmap_size
    m_in = get_affine_transform(center, scale, rot, (in_w, in_h), flip=flip)
    m_hm = get_affine_transform(center, scale, rot, (hm_w, hm_h), flip=flip)
    inv_hm = get_affine_transform(center, scale, rot, (hm_w, hm_h), flip=flip, inv=True)
    return warp_crop(img_rgb, m_in, (in_w, in_h)), m_hm, inv_hm


def flip_joints_order(joints: np.ndarray, vis: np.ndarray):
    """Scambia gli indici sinistra/destra secondo FLIP_PAIRS (dopo un flip orizzontale)."""
    joints, vis = joints.copy(), vis.copy()
    for a, b in FLIP_PAIRS:
        joints[[a, b]] = joints[[b, a]]
        vis[[a, b]] = vis[[b, a]]
    return joints, vis


def generate_heatmaps(joints_hm: np.ndarray, weights: np.ndarray, heatmap_size, sigma: float):
    """Genera 16 heatmap gaussiane sub-pixel centrate su `joints_hm` (float NON arrotondati).

    `heatmap_size` e' (W, H). I keypoint NaN o fuori dalla heatmap ricevono peso 0.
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
        if not np.isfinite(mx) or not np.isfinite(my) or mx < 0 or my < 0 or mx > w_hm - 1 or my > h_hm - 1:
            tw[j] = 0.0
            continue
        target[j] = np.exp(-((xs - mx) ** 2 + (ys - my) ** 2) / (2.0 * sigma ** 2))
    return target, tw


def half_body_transform(joints: np.ndarray, vis: np.ndarray, aspect_ratio: float,
                        padding: float = 1.5, rng: np.random.Generator | None = None):
    """Half-Body augmentation: ricentra il crop sulla sola meta' superiore o inferiore."""
    rng = rng or np.random.default_rng()
    upper = [j for j in UPPER_BODY_IDS if vis[j] > 0]
    lower = [j for j in LOWER_BODY_IDS if vis[j] > 0]
    sel = upper if (rng.random() < 0.5 and len(upper) > 2) else (lower if len(lower) > 2 else upper)
    if len(sel) < 2:
        return None
    pts = joints[sel]
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    return bbox_to_center_scale([x1, y1, x2, y2], aspect_ratio, padding)


def sample_augmentation(rng: np.random.Generator, scale_factor: float = 0.30,
                        rot_factor: float = 35.0, rot_prob: float = 0.6, flip_prob: float = 0.5):
    """Campiona (scala, rotazione in gradi, flip orizzontale)."""
    s = float(np.clip(rng.normal() * scale_factor + 1.0, 1.0 - scale_factor, 1.0 + scale_factor))
    r = float(np.clip(rng.normal() * rot_factor / 2.0, -rot_factor, rot_factor)) if rng.random() < rot_prob else 0.0
    return s, r, bool(rng.random() < flip_prob)
