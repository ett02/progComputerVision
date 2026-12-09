"""Pipeline Top-Down 2-Stage (YOLO26 -> Ritaglio Affine -> ViTPose + Flip-Test + DARK -> JSON).

Produce il formato esatto richiesto per `281116_280867.json`:
{
  "018340451.jpg": {
    "0": {
      "bbox": [x1, y1, x2, y2],
      "scores": 0.9989,
      "keypoints": [[x0, y0], ..., [x15, y15]]
    },
    ...
  }
}
Tutte le coordinate sono 0-based e riferite all'immagine originale.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from .config import get_device
from .constants import SUBMISSION_PATH, TEST_IMG_DIR, TRAIN_IMG_DIR
from .dataset import load_test_annotations_names, normalize_image, read_rgb
from .decoding import decode_heatmaps, hm_to_original, predict_heatmaps
from .detector import PersonDetector, apply_box_calibration
from .models import ViTPose
from .transforms import bbox_to_center_scale, get_affine_transform, warp_crop


def load_pose_checkpoint(ckpt_path: str | Path, device: torch.device | None = None):
    """Carica un checkpoint salvato da `train_pose.py` -> (model, cfg)."""
    device = device or get_device()
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt["config"]
    mcfg = cfg["model"]
    model = ViTPose(
        img_size=tuple(mcfg["input_size"]),
        num_joints=16,
        drop_path_rate=0.0,
        patch_padding=mcfg.get("patch_padding", 2),
    )
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    return model, cfg


class TopDownPipeline:
    """Combina Stadio 1 (PersonDetector) e Stadio 2 (ViTPose) in inferenza."""

    def __init__(
        self,
        detector: PersonDetector,
        pose_model: torch.nn.Module,
        input_size=(256, 192),
        heatmap_size=(64, 48),
        bbox_padding: float = 1.25,
        flip_test: bool = True,
        decode_method: str = "dark",
        blur_kernel: int = 11,
        pose_batch_size: int = 32,
        box_calibration: dict | None = None,
        clip_coords: bool = True,
        device: torch.device | None = None,
        amp_dtype: torch.dtype | None = torch.bfloat16,
    ):
        self.detector = detector
        self.pose_model = pose_model
        self.in_h, self.in_w = input_size
        self.hm_h, self.hm_w = heatmap_size
        self.aspect = self.in_w / self.in_h
        self.bbox_padding = bbox_padding
        self.flip_test = flip_test
        self.decode_method = decode_method
        self.blur_kernel = blur_kernel
        self.pose_batch_size = pose_batch_size
        self.box_calibration = box_calibration
        self.clip_coords = clip_coords
        self.device = device or next(pose_model.parameters()).device
        self.amp_dtype = amp_dtype if self.device.type == "cuda" else None
        self.pose_model.eval()

    @classmethod
    def from_checkpoints(
        cls,
        det_weights: str | Path,
        pose_ckpt: str | Path,
        det_imgsz: int = 960,
        det_conf: float = 0.15,
        det_iou: float = 0.70,
        use_nms: bool = True,
        flip_test: bool = True,
        decode_method: str = "dark",
        box_calibration: dict | None = None,
        device: torch.device | None = None,
    ) -> "TopDownPipeline":
        device = device or get_device()
        det_dev = 0 if device.type == "cuda" else "cpu"
        detector = PersonDetector(
            weights=det_weights, imgsz=det_imgsz, conf=det_conf, iou=det_iou,
            use_nms=use_nms, device=det_dev,
        )
        pose_model, cfg = load_pose_checkpoint(pose_ckpt, device=device)
        mcfg, dcfg = cfg["model"], cfg["data"]
        ecfg = cfg.get("eval", {})
        return cls(
            detector=detector,
            pose_model=pose_model,
            input_size=tuple(mcfg["input_size"]),
            heatmap_size=tuple(mcfg["heatmap_size"]),
            bbox_padding=dcfg.get("bbox_padding", 1.25),
            flip_test=flip_test,
            decode_method=decode_method,
            blur_kernel=ecfg.get("blur_kernel", 11),
            box_calibration=box_calibration,
            device=device,
        )

    @torch.no_grad()
    def predict_pose_for_boxes(self, img_rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Stadio 2 su un insieme di box (M, 4) nella stessa immagine -> keypoints (M, 16, 2)."""
        if len(boxes) == 0:
            return np.zeros((0, 16, 2), dtype=np.float32)

        crops, inv_mats = [], []
        for b in boxes:
            c, s = bbox_to_center_scale(b, self.aspect, self.bbox_padding)
            m_in = get_affine_transform(c, s, 0.0, (self.in_w, self.in_h))
            inv_hm = get_affine_transform(c, s, 0.0, (self.hm_w, self.hm_h), inv=True)
            crop = warp_crop(img_rgb, m_in, (self.in_w, self.in_h))
            crops.append(normalize_image(crop))
            inv_mats.append(inv_hm)

        all_kps = []
        for i in range(0, len(crops), self.pose_batch_size):
            batch = torch.stack(crops[i : i + self.pose_batch_size]).to(self.device, non_blocking=True)
            inv_b = np.stack(inv_mats[i : i + self.pose_batch_size])
            hm = predict_heatmaps(
                self.pose_model, batch, flip_test=self.flip_test, amp_dtype=self.amp_dtype
            ).cpu().numpy()
            coords_hm, _ = decode_heatmaps(hm, method=self.decode_method, blur_kernel=self.blur_kernel)
            all_kps.append(hm_to_original(coords_hm, inv_b))

        kps = np.concatenate(all_kps, axis=0)
        if self.clip_coords:
            h, w = img_rgb.shape[:2]
            kps[..., 0] = np.clip(kps[..., 0], 0.0, float(w - 1))
            kps[..., 1] = np.clip(kps[..., 1], 0.0, float(h - 1))
        return kps

    def predict_image(self, image_path: str | Path) -> dict[str, dict]:
        """Esegue Stadio 1 + Stadio 2 su una singola immagine -> dizionario {"0": {...}, ...}."""
        img_rgb = read_rgb(image_path)
        h, w = img_rgb.shape[:2]
        # ultralytics accetta path o BGR; passiamo BGR per evitare una seconda lettura da disco
        boxes, scores = self.detector.predict_image(img_rgb[:, :, ::-1])
        if self.box_calibration is not None and len(boxes) > 0:
            boxes = apply_box_calibration(boxes, self.box_calibration, (h, w))
        if self.clip_coords and len(boxes) > 0:
            boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(w - 1))
            boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(h - 1))

        kps = self.predict_pose_for_boxes(img_rgb, boxes)
        out: dict[str, dict] = {}
        for i, (b, sc, kp) in enumerate(zip(boxes, scores, kps)):
            out[str(i)] = {
                "bbox": [float(v) for v in b],
                "scores": float(sc),
                "keypoints": [[float(x), float(y)] for x, y in kp],
            }
        return out

    def predict_dataset(
        self,
        image_names: list[str],
        img_dir: str | Path = TEST_IMG_DIR,
        det_batch_size: int = 16,
        desc: str = "End-to-End",
    ) -> dict[str, dict]:
        """Inferenza completa su una lista di immagini (detector a batch -> pose per immagine)."""
        img_dir = Path(img_dir)
        paths = [img_dir / name for name in image_names]
        dets = self.detector.predict_images(paths, batch_size=det_batch_size, desc=f"{desc} [Stadio 1]")

        results: dict[str, dict] = {}
        for name in tqdm(image_names, desc=f"{desc} [Stadio 2]"):
            boxes, scores = dets[name]
            if len(boxes) == 0:
                results[name] = {}
                continue
            img_rgb = read_rgb(img_dir / name)
            h, w = img_rgb.shape[:2]
            if self.box_calibration is not None:
                boxes = apply_box_calibration(boxes, self.box_calibration, (h, w))
            if self.clip_coords:
                boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(w - 1))
                boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(h - 1))

            kps = self.predict_pose_for_boxes(img_rgb, boxes)
            results[name] = {
                str(i): {
                    "bbox": [float(v) for v in b],
                    "scores": float(sc),
                    "keypoints": [[float(x), float(y)] for x, y in kp],
                }
                for i, (b, sc, kp) in enumerate(zip(boxes, scores, kps))
            }
        return results


def export_submission(
    pipeline: TopDownPipeline,
    output_path: str | Path = SUBMISSION_PATH,
    img_dir: str | Path = TEST_IMG_DIR,
    det_batch_size: int = 16,
) -> Path:
    """Genera `outputs/281116_280867.json` su tutte le 4.464 immagini di test."""
    test_names = load_test_annotations_names()
    preds = pipeline.predict_dataset(test_names, img_dir=img_dir, det_batch_size=det_batch_size, desc="Test export")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(preds), encoding="utf-8")
    return output_path
