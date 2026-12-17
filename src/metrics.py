"""Metriche ufficiali: Recall@0.5 (detection) e PCKh@0.1 (pose, standard MPII 0.6 * diag testa).

Matching predizione <-> GT: greedy one-to-one per IoU decrescente (IoU >= 0.5).
Formula PCKh@0.1 per istanza:
    PCKh@0.1 = 1/N * sum_i  1[ ||k_hat_i - k_i||_2 / (0.6 * diag(head_bbox)) < 0.1 ]
con N = keypoint annotati (vis != -1). Una persona GT non trovata dal detector conta 0 (strict).
"""
from __future__ import annotations

import numpy as np

from .constants import KEYPOINT_NAMES, NUM_KEYPOINTS


def box_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU tra box (N, 4) e (M, 4) in formato [x1, y1, x2, y2] -> matrice (N, M)."""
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
    """Matching greedy one-to-one. Restituisce lista di `(gt_idx, pred_idx, iou)`."""
    iou = box_iou(gt_boxes, pred_boxes)
    if iou.size == 0:
        return []
    pairs = np.argwhere(iou >= iou_thr)
    order = np.argsort(-iou[pairs[:, 0], pairs[:, 1]])
    matches, used_g, used_p = [], set(), set()
    for gi, pi in pairs[order]:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(int(gi))
        used_p.add(int(pi))
        matches.append((int(gi), int(pi), float(iou[gi, pi])))
    return matches


def head_size(head_bbox, head_factor: float = 0.6) -> float:
    """Dimensione normalizzata della testa (standard MPII: `0.6 * diagonale`)."""
    x1, y1, x2, y2 = [float(v) for v in head_bbox]
    return head_factor * float(np.hypot(x2 - x1, y2 - y1))


def evaluate(gt: dict, preds: dict, iou_thr: float = 0.5, alpha: float = 0.1) -> dict:
    """Valutazione completa (Recall@0.5, Precision@0.5, PCKh@0.1 e accuratezza per articolazione)."""
    n_gt = n_pred = n_matched = 0
    inst_scores = []
    joint_hits = np.zeros(NUM_KEYPOINTS)
    joint_tot = np.zeros(NUM_KEYPOINTS)

    for img_name, gts in gt.items():
        plist = list((preds.get(img_name, {}) or {}).values())
        n_pred += len(plist)
        n_gt += len(gts)
        gt_boxes = np.array([g["bbox"] for g in gts], dtype=np.float64).reshape(-1, 4)
        pr_boxes = np.array([q["bbox"] for q in plist], dtype=np.float64).reshape(-1, 4)
        matches = match_boxes(gt_boxes, pr_boxes, iou_thr)
        n_matched += len(matches)
        mdict = {gi: pi for gi, pi, _ in matches}

        for gi, g in enumerate(gts):
            ann = np.asarray(g["visibility"]) != -1
            if ann.sum() == 0:
                continue
            joint_tot += ann
            if gi in mdict:
                pk = np.asarray(plist[mdict[gi]]["keypoints"], dtype=np.float64)
                dist = np.linalg.norm(pk - np.asarray(g["keypoints"], dtype=np.float64), axis=1)
            else:
                dist = np.full(NUM_KEYPOINTS, np.inf)
            hit = (dist / max(head_size(g["head_bbox"], 0.6), 1e-6) < alpha) & ann
            inst_scores.append(hit.sum() / ann.sum())
            joint_hits += hit

    return {
        "n_gt": n_gt, "n_pred": n_pred,
        "recall@0.5": n_matched / max(n_gt, 1),
        "precision@0.5": n_matched / max(n_pred, 1),
        "pckh@0.1": float(np.mean(inst_scores)) if inst_scores else 0.0,
        "per_joint": {KEYPOINT_NAMES[j]: float(joint_hits[j] / max(joint_tot[j], 1))
                      for j in range(NUM_KEYPOINTS)},
    }


def detection_recall(gt_boxes_by_img: dict, pred_boxes_by_img: dict, iou_thr: float = 0.5):
    """Recall@0.5, Precision@0.5 e box medi per immagine del solo detector."""
    tot = hit = npred = 0
    for img, gb in gt_boxes_by_img.items():
        pb = pred_boxes_by_img.get(img, np.zeros((0, 4)))
        npred += len(pb)
        tot += len(gb)
        hit += len(match_boxes(gb, pb, iou_thr))
    return {"recall": hit / max(tot, 1), "precision": hit / max(npred, 1),
            "boxes_per_img": npred / max(len(gt_boxes_by_img), 1)}


def summarize(res: dict) -> str:
    keys = [k for k in ("recall@0.5", "precision@0.5", "pckh@0.1") if k in res]
    return " | ".join(f"{k}={res[k]:.4f}" for k in keys)
