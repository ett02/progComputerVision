"""Sanity check obbligatorio: GT -> crop affine -> heatmap -> picchi (DARK) -> riproiezione.

L'errore medio di ricostruzione sull'immagine originale deve essere ~0 pixel.
"""
import numpy as np
import pytest

from src.dataset import load_annotations
from src.decoding import decode_heatmaps, hm_to_original
from src.targets import generate_heatmaps
from src.transforms import (affine_points, bbox_to_center_scale, flip_joints_order,
                            get_affine_transform)

IN_W, IN_H = 192, 256


@pytest.fixture(scope="module")
def df():
    return load_annotations().sample(300, random_state=0).reset_index(drop=True)


@pytest.mark.parametrize("hm_size,sigma", [((48, 64), 2.0), ((72, 96), 3.0)])
@pytest.mark.parametrize("augment", [False, True])
def test_heatmap_roundtrip(df, hm_size, sigma, augment):
    rng = np.random.default_rng(0)
    errs = []
    for r in df.itertuples():
        center, scale = bbox_to_center_scale(r.bbox, IN_W / IN_H, 1.25)
        rot, flip = 0.0, False
        if augment:
            scale = scale * rng.uniform(0.7, 1.3)
            rot = rng.uniform(-35, 35)
            flip = rng.random() < 0.5
        m_hm = get_affine_transform(center, scale, rot, hm_size, flip=flip)
        j_hm = affine_points(r.keypoints, m_hm)
        vis = r.visibility.copy()
        if flip:
            j_hm, vis = flip_joints_order(j_hm, vis)
        w = (vis >= 0).astype(np.float32)
        hm, tw = generate_heatmaps(j_hm, w, hm_size, sigma)
        coords, _ = decode_heatmaps(hm[None], method="dark", blur_kernel=0)
        inv = get_affine_transform(center, scale, rot, hm_size, flip=flip, inv=True)
        pred = hm_to_original(coords, inv[None])[0]
        gt = r.keypoints.copy()
        if flip:  # le predizioni sono nell'ordine "flippato": riporto l'ordine originale
            pred, _ = flip_joints_order(pred, vis)
            tw, _ = flip_joints_order(tw[:, None].repeat(2, 1), vis)
            tw = tw[:, 0]
        ok = tw > 0
        errs.append(np.linalg.norm(pred[ok] - gt[ok], axis=1))
    errs = np.concatenate(errs)
    print(f"hm={hm_size} aug={augment}: mean err {errs.mean():.4f}px  max {errs.max():.4f}px")
    # i rari keypoint con picco esattamente sul bordo della heatmap non sono raffinabili
    assert errs.mean() < 0.05
    assert np.percentile(errs, 99) < 0.1


def test_dark_with_modulation_is_subpixel(df):
    """Con la modulazione gaussiana (come in inferenza) l'errore resta sub-pixel."""
    hm_size = (48, 64)
    errs = []
    for r in df.head(100).itertuples():
        center, scale = bbox_to_center_scale(r.bbox, IN_W / IN_H, 1.25)
        m = get_affine_transform(center, scale, 0.0, hm_size)
        j = affine_points(r.keypoints, m)
        hm, tw = generate_heatmaps(j, (r.visibility >= 0).astype(np.float32), hm_size, 2.0)
        c_dark, _ = decode_heatmaps(hm[None], "dark", 11)
        c_arg, _ = decode_heatmaps(hm[None], "argmax")
        ok = tw > 0
        errs.append((np.linalg.norm(c_dark[0][ok] - j[ok], axis=1).mean(),
                     np.linalg.norm(c_arg[0][ok] - j[ok], axis=1).mean()))
    e = np.array(errs).mean(0)
    print(f"heatmap-px error: DARK {e[0]:.4f} vs argmax {e[1]:.4f}")
    assert e[0] < 0.1 and e[0] < e[1] / 3


def test_affine_inverse_exact():
    c, s = np.array([400.0, 300.0]), np.array([150.0, 200.0])
    pts = np.random.default_rng(1).uniform(0, 800, (50, 2)).astype(np.float32)
    for flip in (False, True):
        m = get_affine_transform(c, s, 23.0, (IN_W, IN_H), flip=flip)
        mi = get_affine_transform(c, s, 23.0, (IN_W, IN_H), flip=flip, inv=True)
        back = affine_points(affine_points(pts, m), mi)
        assert np.abs(back - pts).max() < 1e-3
