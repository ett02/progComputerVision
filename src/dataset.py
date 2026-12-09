"""Caricamento annotazioni, split per video (vidx) e Dataset PyTorch per lo Stadio 2."""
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
from .targets import generate_heatmaps
from .transforms import (affine_points, bbox_to_center_scale, flip_joints_order,
                         get_affine_transform, half_body_transform, sample_augmentation, warp_crop)


# --------------------------------------------------------------------------------------
# Annotazioni
# --------------------------------------------------------------------------------------
def load_annotations(pkl_path: str | Path = TRAIN_PKL) -> pd.DataFrame:
    """Carica il .pkl e normalizza le coordinate.

    - keypoint: 1-based (Matlab) -> 0-based (sottraggo 1.0). NaN = non annotato (vis = -1).
    - bbox: gia' 0-based -> nessuna modifica.
    - head_bbox: usato solo per la *dimensione* della testa (invariante a traslazioni).
    """
    df = pd.read_pickle(pkl_path).reset_index(drop=True)
    df["keypoints"] = [np.asarray(k, dtype=np.float32).reshape(NUM_KEYPOINTS, 2) - 1.0 for k in df["keypoints"]]
    df["visibility"] = [np.asarray(v, dtype=np.int64).reshape(NUM_KEYPOINTS) for v in df["visibility"]]
    df["bbox"] = [np.asarray(b, dtype=np.float32).reshape(4) for b in df["bbox"]]
    df["head_bbox"] = [np.asarray(b, dtype=np.float32).reshape(4) for b in df["head_bbox"]]
    # coerenza: NaN <-> vis == -1
    for k, v in zip(df["keypoints"], df["visibility"]):
        nan = np.isnan(k).any(axis=1)
        v[nan] = -1
    return df


def make_split(df: pd.DataFrame, val_size: float = 0.15, seed: int = 42) -> dict:
    """Split train/val raggruppato per vidx: nessun video in entrambi gli insiemi."""
    gss = GroupShuffleSplit(n_splits=1, test_size=val_size, random_state=seed)
    tr_idx, va_idx = next(gss.split(df, groups=df["vidx"]))
    train_vidx = sorted(set(df.iloc[tr_idx]["vidx"].tolist()))
    val_vidx = sorted(set(df.iloc[va_idx]["vidx"].tolist()))
    assert not set(train_vidx) & set(val_vidx), "leakage: vidx in train e val"
    return {
        "seed": seed, "val_size": val_size,
        "train_vidx": [int(v) for v in train_vidx], "val_vidx": [int(v) for v in val_vidx],
        "train_images": sorted(df.iloc[tr_idx]["image_name"].unique().tolist()),
        "val_images": sorted(df.iloc[va_idx]["image_name"].unique().tolist()),
    }


def get_split(df: pd.DataFrame, split_file: str | Path | None = None, seed: int = 42,
              val_size: float = 0.15):
    """Carica (o crea e salva) lo split; restituisce (df_train, df_val, split_dict)."""
    split_file = Path(split_file) if split_file else SPLIT_DIR / f"split_seed{seed}.json"
    if not split_file.is_absolute():
        split_file = Path(__file__).resolve().parents[1] / split_file
    if split_file.exists():
        split = json.loads(split_file.read_text())
    else:
        split = make_split(df, val_size, seed)
        split_file.parent.mkdir(parents=True, exist_ok=True)
        split_file.write_text(json.dumps(split, indent=1))
    val_vidx = set(split["val_vidx"])
    is_val = df["vidx"].isin(val_vidx)
    return df[~is_val].reset_index(drop=True), df[is_val].reset_index(drop=True), split


def gt_by_image(df: pd.DataFrame) -> dict:
    """{image_name: [ {bbox, keypoints, visibility, head_bbox}, ... ]} per metrics.evaluate."""
    out: dict = {}
    for r in df.itertuples(index=False):
        out.setdefault(r.image_name, []).append({
            "bbox": r.bbox, "keypoints": r.keypoints, "visibility": r.visibility,
            "head_bbox": r.head_bbox,
        })
    return out


# --------------------------------------------------------------------------------------
# Dataset
# --------------------------------------------------------------------------------------
def normalize_image(img_rgb: np.ndarray) -> torch.Tensor:
    x = torch.from_numpy(img_rgb).permute(2, 0, 1).float() / 255.0
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (x - mean) / std


def read_rgb(path: str | Path) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(path)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


class PoseDataset(Dataset):
    """Un campione = una persona: crop affine + heatmap target + pesi.

    Le augmentation geometriche (scala, rotazione, flip, half-body) sono tutte integrate
    nell'unica matrice affine, quindi immagine e keypoint restano sempre coerenti.
    Le augmentation fotometriche (albumentations) agiscono solo sul crop.
    """

    def __init__(self, df: pd.DataFrame, img_dir: str | Path = TRAIN_IMG_DIR, train: bool = True,
                 input_size=(256, 192), heatmap_size=(64, 48), sigma: float = 2.0,
                 bbox_padding: float = 1.25, vis0_weight: float = 1.0, aug: dict | None = None,
                 boxes: list | None = None):
        assert "test" not in str(img_dir) or not train, "il test set non puo' essere usato in training"
        self.df = df.reset_index(drop=True)
        self.img_dir = Path(img_dir)
        self.train = train
        self.in_h, self.in_w = input_size
        self.hm_h, self.hm_w = heatmap_size
        self.aspect = self.in_w / self.in_h
        self.sigma = sigma
        self.padding = bbox_padding
        self.vis0_weight = vis0_weight
        self.aug = aug or {}
        self.boxes = boxes  # box alternativi (es. predetti da YOLO) per la valutazione
        self.rng = np.random.default_rng()
        self.photometric = A.Compose([
            A.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.0,
                          p=self.aug.get("color_jitter_prob", 0.5)),
            A.CoarseDropout(num_holes_range=(1, 2), hole_height_range=(0.1, 0.3),
                            hole_width_range=(0.1, 0.3), fill="random_uniform",
                            p=self.aug.get("erasing_prob", 0.3)),
        ]) if train else None

    def __len__(self):
        return len(self.df)

    def _weights(self, vis: np.ndarray) -> np.ndarray:
        w = np.zeros(NUM_KEYPOINTS, dtype=np.float32)
        w[vis == 1] = 1.0
        w[vis == 0] = self.vis0_weight
        return w

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        img = read_rgb(self.img_dir / r["image_name"])
        joints = r["keypoints"].copy()
        vis = r["visibility"].copy()
        bbox = self.boxes[idx] if self.boxes is not None else r["bbox"]
        center, scale = bbox_to_center_scale(bbox, self.aspect, self.padding)
        rot, flip = 0.0, False

        if self.train:
            a = self.aug
            if (self.rng.random() < a.get("half_body_prob", 0.3)
                    and (vis > 0).sum() >= a.get("half_body_min_joints", 8)):
                hb = half_body_transform(joints, vis, self.aspect, rng=self.rng)
                if hb is not None:
                    center, scale = hb
            s, rot, flip = sample_augmentation(self.rng, a.get("scale_factor", 0.3),
                                               a.get("rot_factor", 35.0), a.get("rot_prob", 0.6),
                                               a.get("flip_prob", 0.5))
            scale = scale * s

        m_in = get_affine_transform(center, scale, rot, (self.in_w, self.in_h), flip=flip)
        m_hm = get_affine_transform(center, scale, rot, (self.hm_w, self.hm_h), flip=flip)
        crop = warp_crop(img, m_in, (self.in_w, self.in_h))
        joints_hm = affine_points(joints, m_hm)
        if flip:
            joints_hm, vis = flip_joints_order(joints_hm, vis)
        if self.train and self.photometric is not None:
            crop = self.photometric(image=crop)["image"]

        target, tw = generate_heatmaps(joints_hm, self._weights(vis), (self.hm_w, self.hm_h), self.sigma)
        inv_hm = get_affine_transform(center, scale, rot, (self.hm_w, self.hm_h), flip=flip, inv=True)
        return {
            "image": normalize_image(crop),
            "target": torch.from_numpy(target),
            "target_weight": torch.from_numpy(tw),
            "inv_hm": torch.from_numpy(inv_hm),
            "index": idx,
        }


def load_test_annotations_names() -> list[str]:
    """Solo i nomi delle immagini di test (per l'inferenza finale, niente label usate)."""
    return sorted(pd.read_pickle(TEST_PKL)["image_name"].unique().tolist())
