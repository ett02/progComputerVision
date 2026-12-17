"""Ponte Stadio 1 -> Stadio 2: ritaglio affine (unbiased / UDP) e augmentation geometriche.

Convenzione coordinate: 0-based, il centro del pixel (i, j) ha coordinate (x=j, y=i).
E' la stessa convenzione usata da cv2.warpAffine, quindi il round-trip e' esatto.

La matrice affine e' costruita come composizione esplicita (facile da spiegare all'orale):
    M = T(out_center) . S(out/box) . R(rot) . T(-box_center)
con out_center = ((W-1)/2, (H-1)/2) e fattore di scala (W-1)/box_w  (Unbiased Data Processing).
In questo modo pixel di input e pixel di heatmap sono allineati senza bias di mezzo pixel,
e il flip orizzontale nel crop e' l'esatta riflessione x -> (W-1) - x.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

from .constants import FLIP_PAIRS, LOWER_BODY_IDS, UPPER_BODY_IDS


# --------------------------------------------------------------------------------------
# bbox <-> (center, scale)
# --------------------------------------------------------------------------------------
def bbox_to_center_scale(bbox, aspect_ratio: float = 0.75, padding: float = 1.25):
    """bbox [x1, y1, x2, y2] -> center (cx, cy) e scale (w, h) in pixel.

    La scala viene corretta per avere aspect ratio w/h = aspect_ratio (quello del crop) e poi
    espansa del fattore `padding` (1.25 = +25%) per includere un po' di contesto.
    """
    x1, y1, x2, y2 = [float(v) for v in bbox]
    w, h = max(x2 - x1, 1.0), max(y2 - y1, 1.0)
    center = np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=np.float32)
    if w > aspect_ratio * h:
        h = w / aspect_ratio
    else:
        w = h * aspect_ratio
    scale = np.array([w * padding, h * padding], dtype=np.float32)
    return center, scale


def get_affine_transform(center, scale, rot: float, output_size, flip: bool = False,
                         inv: bool = False) -> np.ndarray:
    """Matrice 2x3 che mappa la regione (center, scale, rot) dell'immagine originale
    in un'immagine di dimensione output_size = (W, H).

    rot in gradi (positivo = rotazione antioraria dell'immagine vista nel crop).
    flip=True aggiunge un flip orizzontale nel sistema del crop.
    inv=True restituisce la trasformazione inversa (crop -> immagine originale).
    """
    out_w, out_h = float(output_size[0]), float(output_size[1])
    cx, cy = float(center[0]), float(center[1])
    sw, sh = float(scale[0]), float(scale[1])

    t_src = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], dtype=np.float64)
    r = math.radians(rot)
    c, s = math.cos(r), math.sin(r)
    rot_m = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]], dtype=np.float64)
    scl = np.array([[(out_w - 1.0) / sw, 0, 0], [0, (out_h - 1.0) / sh, 0], [0, 0, 1]],
                   dtype=np.float64)
    t_dst = np.array([[1, 0, (out_w - 1.0) * 0.5], [0, 1, (out_h - 1.0) * 0.5], [0, 0, 1]],
                     dtype=np.float64)
    m = t_dst @ scl @ rot_m @ t_src
    if flip:
        f = np.array([[-1, 0, out_w - 1.0], [0, 1, 0], [0, 0, 1]], dtype=np.float64)
        m = f @ m
    if inv:
        m = np.linalg.inv(m)
    return m[:2].astype(np.float32)


def affine_points(points: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Applica la matrice 2x3 `m` a punti (N, 2). I NaN restano NaN."""
    pts = np.asarray(points, dtype=np.float64)
    out = pts @ m[:, :2].T.astype(np.float64) + m[:, 2].astype(np.float64)
    return out.astype(np.float32)


def warp_crop(image: np.ndarray, m: np.ndarray, output_size) -> np.ndarray:
    """Ritaglio con padding automatico (zeri) se la regione esce dall'immagine."""
    return cv2.warpAffine(image, m, (int(output_size[0]), int(output_size[1])),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                          borderValue=(0, 0, 0))


def flip_joints_order(joints: np.ndarray, vis: np.ndarray):
    """Scambia gli indici sinistra/destra secondo FLIP_PAIRS (dopo un flip orizzontale)."""
    joints = joints.copy()
    vis = vis.copy()
    for a, b in FLIP_PAIRS:
        joints[[a, b]] = joints[[b, a]]
        vis[[a, b]] = vis[[b, a]]
    return joints, vis


# --------------------------------------------------------------------------------------
# Heatmap target (encoding gaussiano sub-pixel, unbiased)
# --------------------------------------------------------------------------------------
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
        if not np.isfinite(mx) or not np.isfinite(my) or mx < 0 or my < 0 or mx > w_hm - 1 or my > h_hm - 1:
            tw[j] = 0.0
            continue
        target[j] = np.exp(-((xs - mx) ** 2 + (ys - my) ** 2) / (2.0 * sigma ** 2))
    return target, tw


# --------------------------------------------------------------------------------------
# Augmentation geometriche (solo training)
# --------------------------------------------------------------------------------------
def half_body_transform(joints: np.ndarray, vis: np.ndarray, aspect_ratio: float,
                        padding: float = 1.5, rng: np.random.Generator | None = None):
    """Half-Body augmentation: ricentra il crop sulla sola parte superiore o inferiore.

    Restituisce (center, scale) oppure None se non ci sono abbastanza keypoint.
    """
    rng = rng or np.random.default_rng()
    upper = [j for j in UPPER_BODY_IDS if vis[j] > 0]
    lower = [j for j in LOWER_BODY_IDS if vis[j] > 0]
    if rng.random() < 0.5 and len(upper) > 2:
        sel = upper
    else:
        sel = lower if len(lower) > 2 else upper
    if len(sel) < 2:
        return None
    pts = joints[sel]
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    center, scale = bbox_to_center_scale([x1, y1, x2, y2], aspect_ratio, padding)
    return center, scale


def sample_augmentation(rng: np.random.Generator, scale_factor: float = 0.30,
                        rot_factor: float = 35.0, rot_prob: float = 0.6, flip_prob: float = 0.5):
    """Campiona (fattore di scala, rotazione in gradi, flip)."""
    s = float(np.clip(rng.normal() * scale_factor + 1.0, 1.0 - scale_factor, 1.0 + scale_factor))
    r = 0.0
    if rng.random() < rot_prob:
        r = float(np.clip(rng.normal() * rot_factor / 2.0, -rot_factor, rot_factor))
    f = bool(rng.random() < flip_prob)
    return s, r, f
