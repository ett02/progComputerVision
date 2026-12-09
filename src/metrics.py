"""Metriche ufficiali: Recall@0.5 (detection) e PCKh@alpha (pose).

Matching predizione <-> GT: greedy one-to-one per IoU decrescente (IoU >= soglia).
PCKh per istanza (formula della traccia):
    PCKh@a = 1/N * sum_i  1[ ||k_hat_i - k_i||_2 / d_head < a ]
con N = keypoint annotati (vis != -1) e d_head = head_factor * diagonale del box testa.
Standard MPII: head_factor = 0.6. Le GT non matchate contano 0 (modalita' 'strict').
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .constants import KEYPOINT_NAMES, NUM_KEYPOINTS


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU tra box (N,4) e (M,4) in formato [x1,y1,x2,y2] -> (N, M)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def match_boxes(gt_boxes, pred_boxes, iou_thr: float = 0.5):
    """Matching greedy one-to-one. Restituisce lista di (gt_idx, pred_idx, iou)."""
    iou = box_iou(gt_boxes, pred_boxes)
    matches = []
    if iou.size == 0:
        return matches
    pairs = np.argwhere(iou >= iou_thr)
    order = np.argsort(-iou[pairs[:, 0], pairs[:, 1]])
    used_g, used_p = set(), set()
    for gi, pi in pairs[order]:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(int(gi))
        used_p.add(int(pi))
        matches.append((int(gi), int(pi), float(iou[gi, pi])))
    return matches


def head_size(head_bbox, head_factor: float = 0.6) -> float:
    x1, y1, x2, y2 = [float(v) for v in head_bbox]
    return head_factor * float(np.hypot(x2 - x1, y2 - y1))


def evaluate(gt: dict, preds: dict, iou_thr: float = 0.5, alpha: float = 0.1,
             head_factors=(0.6, 1.0)) -> dict:
    """Valutazione completa.

    gt:    {image_name: [ {bbox, keypoints (16,2) 0-based, visibility (16,), head_bbox}, ...]}
    preds: {image_name: {"0": {bbox, scores, keypoints}, ...}}  (stesso schema del JSON)
    """
    n_gt, n_matched, n_pred = 0, 0, 0
    res = {}
    per_inst = {hf: [] for hf in head_factors}           # strict (non matchate = 0)
    per_inst_matched = {hf: [] for hf in head_factors}   # solo GT matchate
    joint_hits = {hf: np.zeros(NUM_KEYPOINTS) for hf in head_factors}
    joint_tot = np.zeros(NUM_KEYPOINTS)
    errors_norm = []  # errore normalizzato per analisi
    for img_name, gts in gt.items():
        p = preds.get(img_name, {}) or {}
        plist = list(p.values()) if isinstance(p, dict) else list(p)
        n_pred += len(plist)
        gt_boxes = np.array([g["bbox"] for g in gts], dtype=np.float64).reshape(-1, 4)
        pr_boxes = np.array([q["bbox"] for q in plist], dtype=np.float64).reshape(-1, 4)
        matches = match_boxes(gt_boxes, pr_boxes, iou_thr)
        mdict = {gi: pi for gi, pi, _ in matches}
        n_gt += len(gts)
        n_matched += len(matches)
        for gi, g in enumerate(gts):
            vis = np.asarray(g["visibility"])
            ann = vis != -1
            if ann.sum() == 0:
                continue
            joint_tot += ann
            gk = np.asarray(g["keypoints"], dtype=np.float64)
            if gi in mdict:
                pk = np.asarray(plist[mdict[gi]]["keypoints"], dtype=np.float64)
                dist = np.linalg.norm(pk - gk, axis=1)
            else:
                dist = np.full(NUM_KEYPOINTS, np.inf)
            for hf in head_factors:
                hs = max(head_size(g["head_bbox"], hf), 1e-6)
                hit = (dist / hs < alpha) & ann
                joint_hits[hf] += hit
                score = hit.sum() / ann.sum()
                per_inst[hf].append(score)
                if gi in mdict:
                    per_inst_matched[hf].append(score)
            if gi in mdict:
                hs = max(head_size(g["head_bbox"], head_factors[0]), 1e-6)
                errors_norm.append(np.where(ann, dist / hs, np.nan))
    res["n_gt"] = n_gt
    res["n_pred"] = n_pred
    res["recall@0.5"] = n_matched / max(n_gt, 1)
    res["precision@0.5"] = n_matched / max(n_pred, 1)
    for hf in head_factors:
        tag = f"hf{hf:g}"
        res[f"pckh@{alpha:g}_{tag}"] = float(np.mean(per_inst[hf])) if per_inst[hf] else 0.0
        res[f"pckh@{alpha:g}_{tag}_matched"] = (
            float(np.mean(per_inst_matched[hf])) if per_inst_matched[hf] else 0.0)
        res[f"pckh@{alpha:g}_{tag}_jointlevel"] = float(joint_hits[hf].sum() / max(joint_tot.sum(), 1))
        res[f"per_joint_{tag}"] = {
            KEYPOINT_NAMES[j]: float(joint_hits[hf][j] / max(joint_tot[j], 1)) for j in range(NUM_KEYPOINTS)
        }
    res["errors_norm"] = np.array(errors_norm) if errors_norm else np.zeros((0, NUM_KEYPOINTS))
    return res


def detection_recall(gt_boxes_by_img: dict, pred_boxes_by_img: dict, iou_thr: float = 0.5):
    """Recall@iou con matching one-to-one. pred_boxes_by_img: {img: (M,4)}."""
    tot, hit, npred = 0, 0, 0
    for img, gb in gt_boxes_by_img.items():
        pb = pred_boxes_by_img.get(img, np.zeros((0, 4)))
        npred += len(pb)
        tot += len(gb)
        hit += len(match_boxes(gb, pb, iou_thr))
    return {"recall": hit / max(tot, 1), "precision": hit / max(npred, 1),
            "boxes_per_img": npred / max(len(gt_boxes_by_img), 1)}


def summarize(res: dict, alpha: float = 0.1) -> str:
    keys = [k for k in res if k.startswith(("recall", "precision", "pckh"))]
    return " | ".join(f"{k}={res[k]:.4f}" for k in keys)
