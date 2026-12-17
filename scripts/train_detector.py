"""Stadio 1 (YOLO26): benchmark zero-shot, fine-tuning su MPII train e sweep conf/iou.

Uso:
  python scripts/train_detector.py --mode zeroshot
  python scripts/train_detector.py --mode finetune
  python scripts/train_detector.py --mode sweep [--weights checkpoints/best_det.pt]
  python scripts/train_detector.py --mode all
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import CHECKPOINT_DIR, OUTPUT_DIR, TRAIN_IMG_DIR, TRAIN_PKL
from src.dataset import get_split, load_annotations
from src.detector import PersonDetector, finetune_yolo, prepare_yolo_dataset, sweep_conf_iou
from src.metrics import detection_recall

# --- configurazione ---
SPLIT_FILE = "data/splits/split_seed42.json"
YOLO_DATA_DIR = "data/yolo_mpii"
ZEROSHOT_WEIGHTS = ["yolo26m.pt", "yolo26l.pt"]
BASE_WEIGHTS = "yolo26m.pt"
IMGSZ, CONF, IOU, BATCH = 960, 0.15, 0.70, 16
FINETUNE = dict(epochs=25, batch=16, lr0=1e-3, freeze=10, workers=6)
SWEEP = dict(conf_grid=[0.05, 0.10, 0.15, 0.20, 0.25, 0.30], iou_grid=[0.55, 0.65, 0.75])


def main():
    p = argparse.ArgumentParser(description="Stadio 1: YOLO26 Person Detector")
    p.add_argument("--mode", choices=["zeroshot", "finetune", "sweep", "all"], default="all")
    p.add_argument("--weights", type=str, default=None, help="Pesi da usare in modalita' sweep")
    args = p.parse_args()

    device = 0 if torch.cuda.is_available() else "cpu"
    out_dir = OUTPUT_DIR / "detector"
    out_dir.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    df_train, df_val, _ = get_split(load_annotations(TRAIN_PKL), split_file=SPLIT_FILE)
    gt_val = {img: np.stack(g["bbox"].values).astype(np.float64) for img, g in df_val.groupby("image_name")}
    val_paths = [TRAIN_IMG_DIR / name for name in sorted(gt_val)]
    best_weights = args.weights or BASE_WEIGHTS

    if args.mode in ("zeroshot", "all"):  # confronto modelli e nms=True vs nms=False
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

    if args.mode in ("finetune", "all"):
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

    if args.mode in ("sweep", "all"):
        det = PersonDetector(best_weights, IMGSZ, min(SWEEP["conf_grid"]), IOU, use_nms=True, device=device)
        df_sweep = sweep_conf_iou(det, df_val, TRAIN_IMG_DIR, batch_size=BATCH, **SWEEP)
        df_sweep.to_csv(out_dir / "sweep_conf_iou.csv", index=False)
        print("\nTop 5 configurazioni (conf, iou):")
        print(df_sweep.head(5).to_string(index=False))


if __name__ == "__main__":
    main()
