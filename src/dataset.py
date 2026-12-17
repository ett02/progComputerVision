"""Caricamento annotazioni, split anti-leakage per video (`vidx`) e Dataset PyTorch per lo Stadio 2."""
from __future__ import annotations

import json
from pathlib import Path

import albumentations as A
import cv2
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import Dataset

from .constants import (IMAGENET_MEAN, IMAGENET_STD, NUM_KEYPOINTS, SPLIT_DIR, TEST_PKL,
                        TRAIN_IMG_DIR, TRAIN_PKL)
from .transforms import (affine_points, bbox_to_center_scale, crop_person, flip_joints_order,
                         generate_heatmaps, half_body_transform, sample_augmentation)


def load_annotations(pkl_path: str | Path = TRAIN_PKL) -> pd.DataFrame:
    """Carica il .pkl e normalizza le coordinate.

    - keypoint: 1-based (Matlab) -> 0-based (sottraggo 1.0). NaN => vis = -1.
    - bbox: gia' 0-based -> invariato.
    """
    df = pd.read_pickle(pkl_path).reset_index(drop=True)
    df["keypoints"] = [np.asarray(k, dtype=np.float32).reshape(NUM_KEYPOINTS, 2) - 1.0 for k in df["keypoints"]]
    df["visibility"] = [np.asarray(v, dtype=np.int64).reshape(NUM_KEYPOINTS) for v in df["visibility"]]
    df["bbox"] = [np.asarray(b, dtype=np.float32).reshape(4) for b in df["bbox"]]
    df["head_bbox"] = [np.asarray(b, dtype=np.float32).reshape(4) for b in df["head_bbox"]]
    for k, v in zip(df["keypoints"], df["visibility"]):
        v[np.isnan(k).any(axis=1)] = -1
    return df


def get_split(df: pd.DataFrame, split_file: str | Path | None = None, seed: int = 42, val_size: float = 0.15):
    """Carica (o crea e salva) lo split 85/15 raggruppato per `vidx` (nessun video condiviso)."""
    split_file = Path(split_file) if split_file else SPLIT_DIR / f"split_seed{seed}.json"
    if not split_file.is_absolute():
        split_file = Path(__file__).resolve().parents[1] / split_file

    if split_file.exists():
        split = json.loads(split_file.read_text(encoding="utf-8"))
    else:
        gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
        tr_idx, va_idx = next(gss.split(df, groups=df["vidx"]))
        train_vidx = sorted(set(df.iloc[tr_idx]["vidx"].tolist()))
        val_vidx = sorted(set(df.iloc[va_idx]["vidx"].tolist()))
        assert not set(train_vidx) & set(val_vidx), "leakage: vidx in train e val"
        split = {
            "seed": seed, "val_size": val_size,
            "train_vidx": [int(v) for v in train_vidx], "val_vidx": [int(v) for v in val_vidx],
            "train_images": sorted(df.iloc[tr_idx]["image_name"].unique().tolist()),
            "val_images": sorted(df.iloc[va_idx]["image_name"].unique().tolist()),
        }
        split_file.parent.mkdir(parents=True, exist_ok=True)
        split_file.write_text(json.dumps(split, indent=1), encoding="utf-8")

    is_val = df["vidx"].isin(set(split["val_vidx"]))
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True), split


def gt_by_image(df: pd.DataFrame) -> dict:
    """Raggruppa il DataFrame in `{image_name: [{bbox, keypoints, visibility, head_bbox}, ...]}`."""
    out: dict = {}
    for r in df.itertuples(index=False):
        out.setdefault(r.image_name, []).append({
            "bbox": r.bbox, "keypoints": r.keypoints, "visibility": r.visibility, "head_bbox": r.head_bbox,
        })
    return out


def normalize_image(img_rgb: np.ndarray) -> torch.Tensor:
    """Converte un crop RGB uint8 (H, W, 3) in tensore float32 (3, H, W) normalizzato ImageNet."""
    x = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


def read_rgb(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def load_test_annotations_names() -> list[str]:
    """Solo i nomi delle immagini di test (per l'inferenza finale, nessuna label usata)."""
    return sorted(pd.read_pickle(TEST_PKL)["image_name"].unique().tolist())


class PoseDataset(Dataset):
    """Un campione = una persona: crop affine UDP + 16 heatmap target + pesi di visibilita'.

    In training applica:
      - augmentation geometriche (half-body, scala, rotazione, flip) fuse nella matrice affine;
      - augmentation fotometriche (ColorJitter + CoarseDropout/cutout) sul solo crop.
    """

    def __init__(self, df: pd.DataFrame, img_dir: str | Path = TRAIN_IMG_DIR, train: bool = True,
                 input_size=(256, 192), heatmap_size=(64, 48), sigma: float = 2.0,
                 bbox_padding: float = 1.25, scale_factor: float = 0.30, rot_factor: float = 35.0,
                 rot_prob: float = 0.6, flip_prob: float = 0.5, half_body_prob: float = 0.3,
                 half_body_min_joints: int = 8, color_jitter_prob: float = 0.5,
                 erasing_prob: float = 0.3):
        assert "test" not in str(img_dir) or not train, "il test set non puo' essere usato in training"
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.train = train
        self.input_size = tuple(input_size)
        self.heatmap_size = tuple(heatmap_size)
        self.aspect = self.input_size[1] / self.input_size[0]
        self.sigma = sigma
        self.padding = bbox_padding
        self.scale_factor, self.rot_factor, self.rot_prob, self.flip_prob = (
            scale_factor, rot_factor, rot_prob, flip_prob)
        self.half_body_prob, self.half_body_min_joints = half_body_prob, half_body_min_joints
        self.rng = np.random.default_rng()
        self.photometric = A.Compose([
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.0, p=color_jitter_prob),
            A.CoarseDropout(num_holes_range=(1, 2), hole_height_range=(0.1, 0.3),
                            hole_width_range=(0.1, 0.3), fill="random_uniform", p=erasing_prob),
        ]) if train else None

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        img = read_rgb(self.img_dir / r["image_name"])
        joints = r["keypoints"].copy()
        vis = r["visibility"].copy()
        center, scale = bbox_to_center_scale(r["bbox"], self.aspect, self.padding)
        rot, flip = 0.0, False

        if self.train:
            if self.rng.random() < self.half_body_prob and (vis > 0).sum() >= self.half_body_min_joints:
                hb = half_body_transform(joints, vis, self.aspect, rng=self.rng)
                if hb is not None:
                    center, scale = hb
            s, rot, flip = sample_augmentation(
                self.rng, self.scale_factor, self.rot_factor, self.rot_prob, self.flip_prob)
            scale = scale * s

        crop, m_hm, inv_hm = crop_person(img, center, scale, self.input_size, self.heatmap_size, rot, flip)
        joints_hm = affine_points(joints, m_hm)
        if flip:
            joints_hm, vis = flip_joints_order(joints_hm, vis)
        if self.photometric is not None:
            crop = self.photometric(image=crop)["image"]

        # peso 1.0 per visibili (1) e occlusi annotati (0); 0.0 per non annotati (-1)
        weights = (vis >= 0).astype(np.float32)
        hm_h, hm_w = self.heatmap_size
        target, tw = generate_heatmaps(joints_hm, weights, (hm_w, hm_h), self.sigma)
        return {
            "image": normalize_image(crop),
            "target": torch.from_numpy(target),
            "target_weight": torch.from_numpy(tw),
            "inv_hm": torch.from_numpy(inv_hm),
            "index": idx,
        }
