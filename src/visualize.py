"""Visualizzazione: scheletri MPII, confronti GT vs predizioni, curve di training e grafici."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .constants import KEYPOINT_NAMES, SKELETON

# Colori RGB per lato: destra = blu/azzurro, sinistra = arancio/rosso, centro = verde
_RIGHT = {0, 1, 2, 10, 11, 12}
_LEFT = {3, 4, 5, 13, 14, 15}


def _limb_color(a: int, b: int) -> tuple[int, int, int]:
    if a in _RIGHT and b in _RIGHT:
        return (50, 150, 255)
    if a in _LEFT and b in _LEFT:
        return (255, 110, 50)
    return (60, 210, 90)


def draw_pose(
    img_rgb: np.ndarray,
    keypoints: np.ndarray,
    bbox: np.ndarray | list | None = None,
    visibility: np.ndarray | None = None,
    score: float | None = None,
    bbox_color: tuple[int, int, int] = (255, 220, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Disegna bbox e scheletro MPII su una copia di `img_rgb`."""
    vis_img = img_rgb.copy()
    kps = np.asarray(keypoints, dtype=np.float32)

    if bbox is not None:
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), bbox_color, thickness)
        if score is not None:
            cv2.putText(
                vis_img, f"{score:.2f}", (x1, max(y1 - 6, 12)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, bbox_color, 2, cv2.LINE_AA,
            )

    def _valid(j: int) -> bool:
        if visibility is not None and visibility[j] == -1:
            return False
        return bool(np.isfinite(kps[j]).all())

    for a, b in SKELETON:
        if _valid(a) and _valid(b):
            pa = (int(round(kps[a, 0])), int(round(kps[a, 1])))
            pb = (int(round(kps[b, 0])), int(round(kps[b, 1])))
            cv2.line(vis_img, pa, pb, _limb_color(a, b), thickness, cv2.LINE_AA)

    for j in range(len(kps)):
        if not _valid(j):
            continue
        p = (int(round(kps[j, 0])), int(round(kps[j, 1])))
        occluded = visibility is not None and visibility[j] == 0
        color = (220, 220, 220) if occluded else _limb_color(j, j)
        cv2.circle(vis_img, p, thickness + 2, color, -1 if not occluded else 2, cv2.LINE_AA)
    return vis_img


def plot_gt_vs_pred(
    img_rgb: np.ndarray,
    gt_instances: list[dict],
    pred_dict: dict,
    title: str = "",
    save_path: str | Path | None = None,
):
    """Affianca Ground Truth e Predizioni sulla stessa immagine."""
    left = img_rgb.copy()
    for g in gt_instances:
        left = draw_pose(left, g["keypoints"], g["bbox"], g["visibility"], bbox_color=(0, 230, 120))
    right = img_rgb.copy()
    plist = list(pred_dict.values()) if isinstance(pred_dict, dict) else list(pred_dict)
    for p in plist:
        right = draw_pose(right, p["keypoints"], p["bbox"], score=p.get("scores"), bbox_color=(255, 200, 0))

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    axes[0].imshow(left)
    axes[0].set_title(f"Ground Truth ({len(gt_instances)} persone)")
    axes[1].imshow(right)
    axes[1].set_title(f"Predizioni ({len(plist)} persone)")
    for ax in axes:
        ax.axis("off")
    if title:
        fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_training_curves(exp_dirs: dict[str, Path], save_path: str | Path | None = None):
    """Confronta loss di training e PCKh@0.1 (hf=0.6) di piu' esperimenti dai loro history.csv."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for label, d in exp_dirs.items():
        csv_path = Path(d) / "history.csv"
        if not csv_path.exists():
            continue
        h = pd.read_csv(csv_path)
        axes[0].plot(h["epoch"], h["train_loss"], label=label)
        val = h.dropna(subset=["pckh@0.1_hf0.6"])
        if len(val):
            axes[1].plot(val["epoch"], val["pckh@0.1_hf0.6"], marker="o", ms=3, label=label)

    axes[0].set_title("Training Loss")
    axes[0].set_xlabel("Epoca")
    axes[0].set_ylabel("Loss")
    axes[0].grid(alpha=0.3)
    axes[0].legend()

    axes[1].set_title("Validation PCKh@0.1 (0.6·diag)")
    axes[1].set_xlabel("Epoca")
    axes[1].set_ylabel("PCKh@0.1")
    axes[1].axhline(0.34, color="gray", ls="--", lw=1, label="Baseline-1 (0.34)")
    axes[1].axhline(0.38, color="green", ls="--", lw=1, label="Baseline-2 (0.38)")
    axes[1].grid(alpha=0.3)
    axes[1].legend()

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig


def plot_per_joint_pckh(per_joint: dict[str, float], title: str = "PCKh@0.1 per articolazione",
                        save_path: str | Path | None = None):
    names = list(KEYPOINT_NAMES)
    vals = [per_joint.get(n, 0.0) for n in names]
    fig, ax = plt.subplots(figsize=(11, 4.5))
    bars = ax.bar(range(len(names)), vals, color="#3b82f6")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=40, ha="right")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("PCKh@0.1")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=8)
    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
    return fig
