"""Stadio 1: Person Detector basato su YOLO26 (ultralytics).

Note architetturali:
- YOLO26 di default usa la testa one-to-one (end2end, senza NMS), che in scene affollate puo'
  ridurre la Recall. Come richiesto, usiamo `nms=True` (che in ultralytics imposta
  `end2end = (nms is False)` -> testa one-to-many + NMS classica).
- Supporta:
  1. inferenza zero-shot (COCO classe 0 = person) o con pesi fine-tuned;
  2. preparazione dataset YOLO dal SOLO split train/val (mai test.pkl) con symlink;
  3. fine-tuning leggero sui bbox person MPII (con freeze opzionale della backbone);
  4. sweep su (conf, iou) per massimizzare Recall@0.5 su validation;
  5. calibrazione lineare opzionale (scala w/h) dei box verso lo stile MPII.
"""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from .constants import TRAIN_IMG_DIR
from .metrics import detection_recall, match_boxes


class PersonDetector:
    """Wrapper per YOLO26 limitato alla classe `person` (id 0)."""

    def __init__(
        self,
        weights: str | Path = "yolo26m.pt",
        imgsz: int = 960,
        conf: float = 0.15,
        iou: float = 0.70,
        use_nms: bool = True,
        device: str | int | None = None,
        max_det: int = 50,
    ):
        from ultralytics import YOLO

        self.weights = str(weights)
        self.model = YOLO(self.weights)
        self.imgsz = imgsz
        self.conf = conf
        self.iou = iou
        self.use_nms = use_nms
        self.device = device
        self.max_det = max_det

    def _predict_kwargs(self, conf: float | None = None, iou: float | None = None) -> dict:
        kw = {
            "classes": [0],
            "imgsz": self.imgsz,
            "conf": self.conf if conf is None else conf,
            "iou": self.iou if iou is None else iou,
            "nms": self.use_nms,  # True -> testa one-to-many + NMS classica (no end2end)
            "max_det": self.max_det,
            "verbose": False,
        }
        if self.device is not None:
            kw["device"] = self.device
        return kw

    def predict_image(
        self, image, conf: float | None = None, iou: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Accetta un path o un array numpy (BGR o RGB) -> (boxes [M,4] xyxy, scores [M])."""
        res = self.model.predict(image, **self._predict_kwargs(conf=conf, iou=iou))[0]
        if res.boxes is None or len(res.boxes) == 0:
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
        boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
        scores = res.boxes.conf.cpu().numpy().astype(np.float32)
        order = np.argsort(-scores)
        return boxes[order], scores[order]

    def predict_images(
        self,
        image_paths: list[Path],
        batch_size: int = 16,
        conf: float | None = None,
        iou: float | None = None,
        desc: str = "YOLO26 detect",
    ) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """Inferenza a batch su una lista di immagini -> {image_name: (boxes, scores)}."""
        out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        kw = self._predict_kwargs(conf=conf, iou=iou)
        for i in tqdm(range(0, len(image_paths), batch_size), desc=desc):
            chunk = [str(p) for p in image_paths[i : i + batch_size]]
            results = self.model.predict(chunk, **kw)
            for p, res in zip(image_paths[i : i + batch_size], results):
                if res.boxes is None or len(res.boxes) == 0:
                    out[p.name] = (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32))
                else:
                    boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
                    scores = res.boxes.conf.cpu().numpy().astype(np.float32)
                    order = np.argsort(-scores)
                    out[p.name] = (boxes[order], scores[order])
        return out


# --------------------------------------------------------------------------------------
# Preparazione dataset YOLO (solo train/val, mai test) e fine-tuning
# --------------------------------------------------------------------------------------
def prepare_yolo_dataset(
    df_train: pd.DataFrame,
    df_val: pd.DataFrame,
    out_dir: str | Path,
    img_dir: str | Path = TRAIN_IMG_DIR,
    pseudo_preds: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    pseudo_conf: float = 0.65,
    pseudo_iou_max: float = 0.30,
) -> Path:
    """Crea la directory YOLO (images/{train,val} con symlink + labels/{train,val}) e data.yaml.

    Opzionale: `pseudo_preds` (ottenute SOLO sul train da YOLO COCO) integra persone non annotate
    nel train MPII per evitare che il fine-tuning le tratti come background.
    """
    from .metrics import box_iou

    out_dir = Path(out_dir).resolve()
    img_dir = Path(img_dir).resolve()
    assert "test" not in str(img_dir), "il test set non puo' essere usato per preparare YOLO"

    for split_name, df in [("train", df_train), ("val", df_val)]:
        im_out = out_dir / "images" / split_name
        lb_out = out_dir / "labels" / split_name
        im_out.mkdir(parents=True, exist_ok=True)
        lb_out.mkdir(parents=True, exist_ok=True)

        grouped = df.groupby("image_name")["bbox"].apply(list)
        for img_name, boxes in tqdm(grouped.items(), total=len(grouped), desc=f"YOLO prep {split_name}"):
            src = img_dir / img_name
            dst = im_out / img_name
            if not dst.exists():
                os.symlink(src, dst)
            img = cv2.imread(str(src))
            if img is None:
                raise FileNotFoundError(src)
            h, w = img.shape[:2]

            all_boxes = [np.asarray(b, dtype=np.float32) for b in boxes]
            # Pseudo-label SOLO su train per persone non annotate in MPII
            if split_name == "train" and pseudo_preds and img_name in pseudo_preds:
                p_boxes, p_scores = pseudo_preds[img_name]
                keep = p_scores >= pseudo_conf
                p_boxes = p_boxes[keep]
                if len(p_boxes) > 0:
                    ious = box_iou(np.stack(all_boxes), p_boxes)
                    max_iou = ious.max(axis=0)
                    for pb, mi in zip(p_boxes, max_iou):
                        if mi < pseudo_iou_max:
                            all_boxes.append(pb)

            lines = []
            for x1, y1, x2, y2 in all_boxes:
                x1, x2 = float(np.clip(x1, 0, w)), float(np.clip(x2, 0, w))
                y1, y2 = float(np.clip(y1, 0, h)), float(np.clip(y2, 0, h))
                bw, bh = x2 - x1, y2 - y1
                if bw < 2.0 or bh < 2.0:
                    continue
                cx = (x1 + x2) * 0.5 / w
                cy = (y1 + y2) * 0.5 / h
                lines.append(f"0 {cx:.6f} {cy:.6f} {bw / w:.6f} {bh / h:.6f}")

            (lb_out / f"{Path(img_name).stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    yaml_path = out_dir / "data.yaml"
    data_yaml = {
        "path": str(out_dir),
        "train": "images/train",
        "val": "images/val",
        "names": {0: "person"},
    }
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    return yaml_path


def finetune_yolo(
    data_yaml: str | Path,
    weights: str = "yolo26m.pt",
    project: str | Path = "runs/detector",
    name: str = "yolo26m_mpii",
    epochs: int = 25,
    imgsz: int = 960,
    batch: int = 16,
    lr0: float = 1e-3,
    freeze: int = 10,
    workers: int = 6,
    device: str | int | None = None,
    seed: int = 42,
):
    """Fine-tuning leggero di YOLO26 sui bbox `person` dello split train MPII."""
    from ultralytics import YOLO

    model = YOLO(weights)
    kw = dict(
        data=str(data_yaml),
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        lr0=lr0,
        lrf=0.05,
        freeze=freeze,
        workers=workers,
        project=str(project),
        name=name,
        seed=seed,
        cos_lr=True,
        patience=10,
        exist_ok=True,
    )
    if device is not None:
        kw["device"] = device
    return model.train(**kw)


# --------------------------------------------------------------------------------------
# Sweep conf/iou e calibrazione opzionale dei box verso lo stile MPII
# --------------------------------------------------------------------------------------
def sweep_conf_iou(
    detector: PersonDetector,
    df_val: pd.DataFrame,
    img_dir: str | Path = TRAIN_IMG_DIR,
    conf_grid=(0.05, 0.10, 0.15, 0.20, 0.25, 0.30),
    iou_grid=(0.55, 0.65, 0.75),
    batch_size: int = 16,
) -> pd.DataFrame:
    """Valuta la griglia (conf, iou) sulla validation per scegliere il punto di lavoro.

    Per ogni valore di `iou`, esegue YOLO una sola volta a `min(conf_grid)` e poi filtra
    per confidenza: molto piu' veloce che rilanciare l'inferenza per ogni conf.
    """
    img_dir = Path(img_dir)
    gt_boxes = {
        img: np.stack(g["bbox"].values).astype(np.float64)
        for img, g in df_val.groupby("image_name")
    }
    img_paths = [img_dir / name for name in sorted(gt_boxes.keys())]
    min_conf = min(conf_grid)

    rows = []
    for iou_nms in iou_grid:
        raw = detector.predict_images(
            img_paths, batch_size=batch_size, conf=min_conf, iou=iou_nms,
            desc=f"Sweep iou={iou_nms:.2f}",
        )
        for conf_thr in conf_grid:
            filtered = {
                name: boxes[scores >= conf_thr]
                for name, (boxes, scores) in raw.items()
            }
            m = detection_recall(gt_boxes, filtered, iou_thr=0.5)
            rows.append({
                "iou_nms": iou_nms,
                "conf": conf_thr,
                "recall@0.5": m["recall"],
                "precision@0.5": m["precision"],
                "boxes_per_img": m["boxes_per_img"],
            })
    return pd.DataFrame(rows).sort_values(["recall@0.5", "precision@0.5"], ascending=[False, False]).reset_index(drop=True)


def fit_box_calibration(gt_boxes_by_img: dict, pred_boxes_by_img: dict, iou_thr: float = 0.5) -> dict:
    """Stima uno scaling lineare mediano di (w, h) e shift (dx, dy) tra box YOLO e box MPII."""
    ratios_w, ratios_h, dxs, dys = [], [], [], []
    for img, gb in gt_boxes_by_img.items():
        pb = pred_boxes_by_img.get(img, np.zeros((0, 4)))
        for gi, pi, _ in match_boxes(gb, pb, iou_thr):
            gx1, gy1, gx2, gy2 = gb[gi]
            px1, py1, px2, py2 = pb[pi]
            gw, gh = gx2 - gx1, gy2 - gy1
            pw, ph = max(px2 - px1, 1.0), max(py2 - py1, 1.0)
            ratios_w.append(gw / pw)
            ratios_h.append(gh / ph)
            dxs.append(((gx1 + gx2) - (px1 + px2)) * 0.5 / pw)
            dys.append(((gy1 + gy2) - (py1 + py2)) * 0.5 / ph)
    if not ratios_w:
        return {"scale_w": 1.0, "scale_h": 1.0, "shift_x": 0.0, "shift_y": 0.0}
    return {
        "scale_w": float(np.median(ratios_w)),
        "scale_h": float(np.median(ratios_h)),
        "shift_x": float(np.median(dxs)),
        "shift_y": float(np.median(dys)),
    }


def apply_box_calibration(boxes: np.ndarray, calib: dict, img_shape: tuple[int, int] | None = None) -> np.ndarray:
    """Applica la calibrazione {scale_w, scale_h, shift_x, shift_y} a boxes (M, 4)."""
    if len(boxes) == 0:
        return boxes
    b = boxes.astype(np.float32).copy()
    w = b[:, 2] - b[:, 0]
    h = b[:, 3] - b[:, 1]
    cx = (b[:, 0] + b[:, 2]) * 0.5 + calib.get("shift_x", 0.0) * w
    cy = (b[:, 1] + b[:, 3]) * 0.5 + calib.get("shift_y", 0.0) * h
    nw = w * calib.get("scale_w", 1.0)
    nh = h * calib.get("scale_h", 1.0)
    out = np.stack([cx - nw * 0.5, cy - nh * 0.5, cx + nw * 0.5, cy + nh * 0.5], axis=1)
    if img_shape is not None:
        ih, iw = img_shape[:2]
        out[:, [0, 2]] = np.clip(out[:, [0, 2]], 0, iw - 1)
        out[:, [1, 3]] = np.clip(out[:, [1, 3]], 0, ih - 1)
    return out
