"""Pipeline Top-Down 2-Stage: YOLO26 -> ritaglio affine -> ViTPose (+ Flip-Test + DARK) -> JSON.

Formato esatto di `281116_280867.json` (coordinate 0-based sull'immagine originale):
{
  "018340451.jpg": {
    "0": {"bbox": [x1, y1, x2, y2], "scores": 0.9989, "keypoints": [[x0, y0], ..., [x15, y15]]},
    "1": {...}
  }
}
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .constants import NUM_KEYPOINTS, SUBMISSION_PATH, TEST_IMG_DIR
from .dataset import load_test_annotations_names, normalize_image, read_rgb
from .decoding import decode_heatmaps, hm_to_original, predict_heatmaps
from .detector import PersonDetector
from .models import ViTPose, build_model
from .transforms import bbox_to_center_scale, get_affine_transform, warp_crop


def load_pose_checkpoint(ckpt_path: str | Path, device: torch.device | None = None):
    """Carica un checkpoint salvato da `train_pose.py` -> (model in eval, cfg)."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    model = build_model(cfg["input_size"], pretrained=False)
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval(), cfg


class TopDownPipeline:
    """Stadio 1 (PersonDetector) + ponte affine + Stadio 2 (ViTPose) + decoding + riproiezione."""

    def __init__(self, detector: PersonDetector, pose_model: ViTPose, input_size=(256, 192),
                 heatmap_size=(64, 48), bbox_padding: float = 1.25, flip_test: bool = True,
                 decode_method: str = "dark", blur_kernel: int = 11, pose_batch_size: int = 32,
                 device: torch.device | None = None):
        self.detector = detector
        self.pose_model = pose_model.eval()
        self.in_h, self.in_w = input_size
        self.hm_h, self.hm_w = heatmap_size
        self.bbox_padding = bbox_padding
        self.flip_test = flip_test
        self.decode_method = decode_method
        self.blur_kernel = blur_kernel
        self.pose_batch_size = pose_batch_size
        self.device = device or next(pose_model.parameters()).device
        self.amp_dtype = torch.bfloat16 if self.device.type == "cuda" else None

    @classmethod
    def from_checkpoints(cls, det_weights, pose_ckpt, det_imgsz: int = 960, det_conf: float = 0.15,
                         det_iou: float = 0.70, flip_test: bool = True, decode_method: str = "dark",
                         device: torch.device | None = None) -> "TopDownPipeline":
        device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        detector = PersonDetector(det_weights, det_imgsz, det_conf, det_iou, use_nms=True,
                                  device=0 if device.type == "cuda" else "cpu")
        model, cfg = load_pose_checkpoint(pose_ckpt, device)
        return cls(detector, model, cfg["input_size"], cfg["heatmap_size"], cfg["bbox_padding"],
                   flip_test, decode_method, cfg["blur_kernel"], device=device)

    @torch.no_grad()
    def predict_poses(self, img_rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Stadio 2 su M box della stessa immagine -> keypoints (M, 16, 2), 0-based, immagine originale."""
        if len(boxes) == 0:
            return np.zeros((0, NUM_KEYPOINTS, 2), dtype=np.float32)

        crops, inv_mats = [], []
        for b in boxes:
            center, scale = bbox_to_center_scale(b, self.in_w / self.in_h, self.bbox_padding)
            m_in = get_affine_transform(center, scale, 0.0, (self.in_w, self.in_h))
            crops.append(normalize_image(warp_crop(img_rgb, m_in, (self.in_w, self.in_h))))
            inv_mats.append(get_affine_transform(center, scale, 0.0, (self.hm_w, self.hm_h), inv=True))

        out = []
        for i in range(0, len(crops), self.pose_batch_size):
            batch = torch.stack(crops[i:i + self.pose_batch_size]).to(self.device, non_blocking=True)
            hm = predict_heatmaps(self.pose_model, batch, self.flip_test, self.amp_dtype).cpu().numpy()
            coords_hm, _ = decode_heatmaps(hm, self.decode_method, self.blur_kernel)
            out.append(hm_to_original(coords_hm, np.stack(inv_mats[i:i + self.pose_batch_size])))
        kps = np.concatenate(out, axis=0)

        h, w = img_rgb.shape[:2]
        kps[..., 0] = np.clip(kps[..., 0], 0.0, w - 1)
        kps[..., 1] = np.clip(kps[..., 1], 0.0, h - 1)
        return kps

    def predict_dataset(self, image_names: list[str], img_dir: str | Path = TEST_IMG_DIR,
                        det_batch_size: int = 16, desc: str = "End-to-End") -> dict[str, dict]:
        """Immagini -> {image_name: {"0": {bbox, scores, keypoints}, ...}} (dict vuoto se nessuna persona)."""
        img_dir = Path(img_dir)
        dets = self.detector.predict_images([img_dir / n for n in image_names], det_batch_size,
                                            desc=f"{desc} [Stadio 1]")
        results: dict[str, dict] = {}
        for name in tqdm(image_names, desc=f"{desc} [Stadio 2]"):
            boxes, scores = dets[name]
            if len(boxes) == 0:
                results[name] = {}
                continue
            img_rgb = read_rgb(img_dir / name)
            h, w = img_rgb.shape[:2]
            boxes = boxes.copy()
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, w - 1)
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, h - 1)
            kps = self.predict_poses(img_rgb, boxes)
            results[name] = {
                str(i): {"bbox": [float(v) for v in b], "scores": float(s),
                         "keypoints": [[float(x), float(y)] for x, y in kp]}
                for i, (b, s, kp) in enumerate(zip(boxes, scores, kps))
            }
        return results


def export_submission(pipeline: TopDownPipeline, output_path: str | Path = SUBMISSION_PATH,
                      img_dir: str | Path = TEST_IMG_DIR, det_batch_size: int = 16) -> Path:
    """Genera `outputs/281116_280867.json` su tutte le 4.464 immagini di test."""
    preds = pipeline.predict_dataset(load_test_annotations_names(), img_dir, det_batch_size, "Test export")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(preds), encoding="utf-8")
    return output_path


def _finite(vals) -> bool:
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals)


def validate_predictions(preds: dict, expected_images: list[str] | None = None) -> list[str]:
    """Controlla lo schema del JSON di consegna. Restituisce la lista degli errori (vuota = valido)."""
    if not isinstance(preds, dict):
        return ["La radice del JSON deve essere un oggetto (dict)."]
    errors: list[str] = []
    if expected_images is not None:
        missing, extra = set(expected_images) - set(preds), set(preds) - set(expected_images)
        if missing:
            errors.append(f"Mancano {len(missing)} immagini (es. {sorted(missing)[:3]})")
        if extra:
            errors.append(f"Ci sono {len(extra)} immagini inattese (es. {sorted(extra)[:3]})")

    for name, insts in preds.items():
        if not isinstance(insts, dict):
            errors.append(f"{name}: il valore deve essere un dict")
            continue
        for k, obj in insts.items():
            tag = f"{name}[{k}]"
            if not str(k).isdigit() or not isinstance(obj, dict) or not {"bbox", "scores", "keypoints"} <= set(obj):
                errors.append(f"{tag}: istanza non valida (servono bbox, scores, keypoints)")
                continue
            bb, kps = obj["bbox"], obj["keypoints"]
            if not (isinstance(bb, list) and len(bb) == 4 and _finite(bb)) or bb[2] < bb[0] or bb[3] < bb[1]:
                errors.append(f"{tag}: bbox non valido {bb}")
            if not _finite([obj["scores"]]):
                errors.append(f"{tag}: scores non valido")
            if not (isinstance(kps, list) and len(kps) == NUM_KEYPOINTS
                    and all(isinstance(p, list) and len(p) == 2 and _finite(p) for p in kps)):
                errors.append(f"{tag}: keypoints non validi (servono {NUM_KEYPOINTS} coppie [x, y] finite)")
        if len(errors) > 25:
            break
    return errors
