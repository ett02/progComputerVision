import numpy as np
import torch

from src.constants import FLIP_PAIRS, flip_index
from src.dataset import get_split, load_annotations
from src.metrics import box_iou, evaluate, match_boxes
from src.transforms import affine_points, bbox_to_center_scale, get_affine_transform


def test_iou_and_matching():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [100, 100, 110, 110]])
    iou = box_iou(a, b)[0]
    assert np.isclose(iou[0], 1.0) and np.isclose(iou[1], 50 / 150) and iou[2] == 0
    assert match_boxes(a, b, 0.5) == [(0, 0, 1.0)]


def _gt():
    kp = np.stack([np.arange(16), np.arange(16)], 1).astype(np.float32) * 10
    vis = np.ones(16, dtype=int)
    vis[15] = -1
    return kp, vis


def test_pckh_perfect_and_shifted():
    kp, vis = _gt()
    head = np.array([0, 0, 30, 40.0])  # diag 50 -> soglia 0.1 * 0.6 * 50 = 3 px
    gt = {"a.jpg": [{"bbox": [0, 0, 200, 200], "keypoints": kp, "visibility": vis, "head_bbox": head}]}
    pred = {"a.jpg": {"0": {"bbox": [0, 0, 200, 200], "scores": 0.9, "keypoints": kp.tolist()}}}
    r = evaluate(gt, pred)
    assert r["recall@0.5"] == 1.0 and r["pckh@0.1"] == 1.0

    # 2 px < 3 px -> ancora corretto; 4 px > 3 px -> sbagliato
    pred["a.jpg"]["0"]["keypoints"] = (kp + np.array([2.0, 0.0])).tolist()
    assert evaluate(gt, pred)["pckh@0.1"] == 1.0
    pred["a.jpg"]["0"]["keypoints"] = (kp + np.array([4.0, 0.0])).tolist()
    assert evaluate(gt, pred)["pckh@0.1"] == 0.0

    # nessuna predizione: recall 0, pckh strict 0
    r = evaluate(gt, {})
    assert r["recall@0.5"] == 0.0 and r["pckh@0.1"] == 0.0


def test_flip_index_involution():
    fi = flip_index()
    assert [fi[i] for i in fi] == list(range(16))
    for a, b in FLIP_PAIRS:
        assert fi[a] == b and fi[b] == a


def test_flip_crop_consistency():
    """Flip nel crop == riflessione x -> W-1-x (base del flip-test senza shift)."""
    c, s = bbox_to_center_scale([100, 50, 300, 450], 0.75, 1.25)
    pts = np.array([[150.0, 200.0], [260.0, 90.0]], dtype=np.float32)
    p0 = affine_points(pts, get_affine_transform(c, s, 0, (48, 64)))
    p1 = affine_points(pts, get_affine_transform(c, s, 0, (48, 64), flip=True))
    assert np.allclose(p1[:, 0], 47 - p0[:, 0], atol=1e-4) and np.allclose(p1[:, 1], p0[:, 1], atol=1e-4)
    hm = torch.zeros(1, 1, 64, 48)
    hm[0, 0, 10, 5] = 1
    assert torch.flip(hm, dims=[3])[0, 0, 10, 42] == 1


def test_split_no_leakage():
    df = load_annotations()
    tr, va, split = get_split(df)
    assert not set(tr.vidx) & set(va.vidx)
    assert not set(tr.image_name) & set(va.image_name)
    assert 0.10 < len(va) / len(df) < 0.20
