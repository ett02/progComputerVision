"""Stadio 1: Person Detector basato su YOLO26 (ultralytics).

- YOLO26 di default usa la testa end-to-end (one-to-one, senza NMS) che puo' ridurre la Recall
  nelle scene affollate. Usiamo sempre `nms=True` (testa one-to-many + NMS classica).
- Contiene: wrapper `PersonDetector`, preparazione dataset YOLO dal solo split train/val,
  fine-tuning leggero, sweep `(conf, iou)` e funzione `run_detector_stage()` (usabile sia dai
  notebook che da terminale con `python -m src.detector --mode all`).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from .constants import CHECKPOINT_DIR, OUTPUT_DIR, TRAIN_IMG_DIR, TRAIN_PKL
from .dataset import get_split, load_annotations
from .metrics import detection_recall

# Configurazione Stadio 1
SPLIT_FILE = "data/splits/split_seed42.json"
YOLO_DATA_DIR = "data/yolo_mpii"
ZEROSHOT_WEIGHTS = ["yolo26m.pt", "yolo26l.pt"]
BASE_WEIGHTS = "yolo26m.pt"
IMGSZ, CONF, IOU, BATCH = 960, 0.15, 0.70, 16
FINETUNE = dict(epochs=25, batch=16, lr0=1e-3, freeze=10, workers=6)
SWEEP = dict(conf_grid=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30], iou_grid=[0.55, 0.65, 0.75])


class PersonDetector:
    """Wrapper per YOLO26 ristretto alla sola classe `person` (id 0) con NMS classica."""

    def __init__(self, weights: str | Path = "yolo26m.pt", imgsz: int = 960, conf: float = 0.05,
                 iou: float = 0.65, use_nms: bool = True, device: str | int | None = None,
                 max_det: int = 50):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.kwargs = dict(classes=[0], imgsz=imgsz, conf=conf, iou=iou, nms=use_nms,
                           max_det=max_det, verbose=False)
        if device is not None:
            self.kwargs["device"] = device

    def _run(self, sources: list, **override) -> list[tuple[np.ndarray, np.ndarray]]:
        """Lista di path/array -> lista di `(boxes [M, 4] xyxy, scores [M])` ordinati per score."""
        out = []
        for res in self.model.predict(sources, **{**self.kwargs, **override}):
            if res.boxes is None or len(res.boxes) == 0:
                out.append((np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)))
                continue
            boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
            scores = res.boxes.conf.cpu().numpy().astype(np.float32)
            order = np.argsort(-scores)
            out.append((boxes[order], scores[order]))
        return out

    def predict_images(self, image_paths: list[Path], batch_size: int = 16, conf: float | None = None,
                       iou: float | None = None, desc: str = "YOLO26 detect"):
        """Inferenza a batch -> `{image_name: (boxes, scores)}`."""
        override = {k: v for k, v in dict(conf=conf, iou=iou).items() if v is not None}
        out = {}
        for i in tqdm(range(0, len(image_paths), batch_size), desc=desc):
            chunk = image_paths[i:i + batch_size]
            for p, res in zip(chunk, self._run([str(p) for p in chunk], **override)):
                out[Path(p).name] = res
        return out


def prepare_yolo_dataset(df_train: pd.DataFrame, df_val: pd.DataFrame, out_dir: str | Path,
                         img_dir: str | Path = TRAIN_IMG_DIR) -> Path:
    """Crea images/{train,val} (symlink) + labels/{train,val} (`0 cx cy w h` normalizzati) + data.yaml."""
    out_dir, img_dir = Path(out_dir).resolve(), Path(img_dir).resolve()
    assert "test" not in str(img_dir), "il test set non puo' essere usato per preparare YOLO"

    for split_name, df in [("train", df_train), ("val", df_val)]:
        im_out, lb_out = out_dir / "images" / split_name, out_dir / "labels" / split_name
        im_out.mkdir(parents=True, exist_ok=True)
        lb_out.mkdir(parents=True, exist_ok=True)
        grouped = df.groupby("image_name")["bbox"].apply(list)
        for img_name, boxes in tqdm(grouped.items(), total=len(grouped), desc=f"YOLO prep {split_name}"):
            dst = im_out / img_name
            if not dst.exists():
                os.symlink(img_dir / img_name, dst)
            h, w = cv2.imread(str(img_dir / img_name)).shape[:2]
            lines = []
            for x1, y1, x2, y2 in boxes:
                x1, x2 = float(np.clip(x1, 0, w)), float(np.clip(x2, 0, w))
                y1, y2 = float(np.clip(y1, 0, h)), float(np.clip(y2, 0, h))
                if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
                    lines.append(f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} "
                                 f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}")
            (lb_out / f"{Path(img_name).stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(f"path: {out_dir}\ntrain: images/train\nval: images/val\nnames:\n  0: person\n",
                         encoding="utf-8")
    return yaml_path


def finetune_yolo(data_yaml: str | Path, weights: str = BASE_WEIGHTS, project: str | Path = "runs/detector",
                  name: str = "yolo26m_mpii", epochs: int = 25, imgsz: int = 960, batch: int = 16,
                  lr0: float = 1e-3, freeze: int = 10, workers: int = 6, device: str | int | None = None,
                  seed: int = 42):
    """Fine-tuning leggero di YOLO26 sui bbox `person` dello split train MPII."""
    from ultralytics import YOLO

    kw = dict(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch, lr0=lr0, lrf=0.05,
              freeze=freeze, workers=workers, project=str(project), name=name, seed=seed,
              cos_lr=True, patience=10, exist_ok=True)
    if device is not None:
        kw["device"] = device
    return YOLO(weights).train(**kw)


def sweep_conf_iou(detector: PersonDetector, df_val: pd.DataFrame, img_dir: str | Path = TRAIN_IMG_DIR,
                   conf_grid=(0.05, 0.10, 0.15, 0.20, 0.25, 0.30), iou_grid=(0.55, 0.65, 0.75),
                   batch_size: int = 16) -> pd.DataFrame:
    """Valuta la griglia (conf, iou) su validation (esegue YOLO 1 volta per iou e filtra in RAM)."""
    img_dir = Path(img_dir)
    gt_boxes = {img: np.stack(g["bbox"].values).astype(np.float64) for img, g in df_val.groupby("image_name")}
    img_paths = [img_dir / name for name in sorted(gt_boxes)]

    rows = []
    for iou_nms in iou_grid:
        raw = detector.predict_images(img_paths, batch_size=batch_size, conf=min(conf_grid), iou=iou_nms,
                                      desc=f"Sweep iou={iou_nms:.2f}")
        for conf_thr in conf_grid:
            filtered = {name: boxes[scores >= conf_thr] for name, (boxes, scores) in raw.items()}
            m = detection_recall(gt_boxes, filtered, iou_thr=0.5)
            rows.append({"iou_nms": iou_nms, "conf": conf_thr, "recall@0.5": m["recall"],
                         "precision@0.5": m["precision"], "boxes_per_img": m["boxes_per_img"]})
    return (pd.DataFrame(rows).sort_values(["recall@0.5", "precision@0.5"], ascending=False)
            .reset_index(drop=True))


def run_detector_stage(mode: str = "all", weights: str | None = None) -> None:
    """Esegue lo Stadio 1 (mode: 'zeroshot' | 'finetune' | 'sweep' | 'all') e salva i risultati."""
    device = 0 if torch.cuda.is_available() else "cpu"
    out_dir = OUTPUT_DIR / "detector"
    out_dir.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    df_train, df_val, _ = get_split(load_annotations(TRAIN_PKL), split_file=SPLIT_FILE)
    gt_val = {img: np.stack(g["bbox"].values).astype(np.float64) for img, g in df_val.groupby("image_name")}
    val_paths = [TRAIN_IMG_DIR / name for name in sorted(gt_val)]
    best_weights = weights or BASE_WEIGHTS

    if mode in ("zeroshot", "all"):
        summary = []
        for w in ZEROSHOT_WEIGHTS:
            for use_nms in (True, False):
                det = PersonDetector(w, IMGSZ, CONF, IOU, use_nms=use_nms, device=device)
                preds = det.predict_images(val_paths, BATCH, desc=f"Zero-shot {w} nms={use_nms}")
                m = detection_recall(gt_val, {k: v[0] for k, v in preds.items()}, 0.5)
                summary.append({"weights": w, "use_nms": use_nms, **m})
                print(f"[Zero-shot] {w} nms={use_nms}: Recall@0.5={m['recall']:.4f} "
                      f"| Prec={m['precision']:.4f} | boxes/img={m['boxes_per_img']:.2f}")
        (out_dir / "zeroshot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if mode in ("finetune", "all"):
        yaml_path = prepare_yolo_dataset(df_train, df_val, YOLO_DATA_DIR, TRAIN_IMG_DIR)
        run_name = f"{Path(BASE_WEIGHTS).stem}_mpii"
        res = finetune_yolo(yaml_path, BASE_WEIGHTS, "runs/detector", run_name, imgsz=IMGSZ,
                            device=device, **FINETUNE)
        candidates = [Path(res.save_dir) / "weights" / "best.pt"] if getattr(res, "save_dir", None) else []
        candidates += [Path("runs/detector") / run_name / "weights" / "best.pt",
                       Path("runs/detect/runs/detector") / run_name / "weights" / "best.pt"]
        ft_best = next((c for c in candidates if c.exists()), None)
        if ft_best is None:
            print(f"ATTENZIONE: best.pt non trovato in: {candidates}")
        else:
            best_weights = str(CHECKPOINT_DIR / "best_det.pt")
            shutil.copy2(ft_best, best_weights)
            print(f"Detector fine-tuned copiato in: {best_weights}")

    if mode in ("sweep", "all"):
        det = PersonDetector(best_weights, IMGSZ, min(SWEEP["conf_grid"]), IOU, use_nms=True, device=device)
        df_sweep = sweep_conf_iou(det, df_val, TRAIN_IMG_DIR, batch_size=BATCH, **SWEEP)
        df_sweep.to_csv(out_dir / "sweep_conf_iou.csv", index=False)
        print("\nTop 5 configurazioni (conf, iou):")
        print(df_sweep.head(5).to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Stadio 1: YOLO26 Person Detector")
    p.add_argument("--mode", choices=["zeroshot", "finetune", "sweep", "all"], default="all")
    p.add_argument("--weights", type=str, default=None, help="Pesi da usare in modalita' sweep")
    args = p.parse_args()
    run_detector_stage(mode=args.mode, weights=args.weights)
