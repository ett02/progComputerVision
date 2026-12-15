"""Stadio 1 (YOLO26): benchmark zero-shot, fine-tuning su MPII train, sweep conf/iou e calibrazione.

Esempi d'uso:
  python scripts/train_detector.py --mode zeroshot
  python scripts/train_detector.py --mode finetune
  python scripts/train_detector.py --mode sweep --weights checkpoints/best_det.pt
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from src.config import get_device, load_config
from src.constants import CHECKPOINT_DIR, OUTPUT_DIR, TRAIN_IMG_DIR, TRAIN_PKL
from src.dataset import get_split, load_annotations
from src.detector import (PersonDetector, apply_box_calibration, finetune_yolo,
                          fit_box_calibration, prepare_yolo_dataset, sweep_conf_iou)
from src.metrics import detection_recall


def main():
    p = argparse.ArgumentParser(description="Stadio 1: YOLO26 Person Detector")
    p.add_argument("--config", type=str, default="configs/det_yolo26.yaml")
    p.add_argument("--mode", choices=["zeroshot", "finetune", "sweep", "all"], default="all")
    p.add_argument("--weights", type=str, default=None, help="Pesi da usare in modalita' sweep")
    args = p.parse_args()

    cfg = load_config(args.config)
    device = 0 if get_device().type == "cuda" else "cpu"
    out_dir = OUTPUT_DIR / "detector"
    out_dir.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_annotations(TRAIN_PKL)
    df_train, df_val, _ = get_split(df, split_file=cfg["split_file"])
    gt_val = {img: np.stack(g["bbox"].values).astype(np.float64) for img, g in df_val.groupby("image_name")}
    val_paths = [TRAIN_IMG_DIR / name for name in sorted(gt_val.keys())]

    best_weights = args.weights or cfg["finetune"]["weights"]

    if args.mode in ("zeroshot", "all"):
        zcfg = cfg["zeroshot"]
        summary = []
        for w in zcfg["weights"]:
            for use_nms in (True, False):
                det = PersonDetector(
                    w, imgsz=zcfg["imgsz"], conf=zcfg["conf"], iou=zcfg["iou"],
                    use_nms=use_nms, device=device,
                )
                preds = det.predict_images(val_paths, batch_size=cfg["sweep"]["batch_size"],
                                           desc=f"Zero-shot {w} nms={use_nms}")
                pboxes = {k: v[0] for k, v in preds.items()}
                m = detection_recall(gt_val, pboxes, iou_thr=0.5)
                row = {"weights": w, "use_nms": use_nms, **m}
                summary.append(row)
                print(f"[Zero-shot] {w} nms={use_nms}: Recall@0.5={m['recall']:.4f} "
                      f"| Prec={m['precision']:.4f} | boxes/img={m['boxes_per_img']:.2f}")
        (out_dir / "zeroshot_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if args.mode in ("finetune", "all"):
        fcfg = cfg["finetune"]
        pseudo_preds = None
        if fcfg.get("use_pseudo_labels", False):
            # Pseudo-label SOLO sul train set per mitigare le persone non annotate in MPII
            train_paths = [TRAIN_IMG_DIR / name for name in sorted(df_train["image_name"].unique())]
            det_coco = PersonDetector(
                fcfg["weights"], imgsz=fcfg["imgsz"], conf=fcfg.get("pseudo_conf", 0.65),
                iou=0.7, use_nms=True, device=device,
            )
            pseudo_preds = det_coco.predict_images(train_paths, batch_size=cfg["sweep"]["batch_size"],
                                                   desc="Pseudo-label COCO (solo train)")

        yaml_path = prepare_yolo_dataset(
            df_train, df_val, cfg["yolo_data_dir"], TRAIN_IMG_DIR,
            pseudo_preds=pseudo_preds,
            pseudo_conf=fcfg.get("pseudo_conf", 0.65),
            pseudo_iou_max=fcfg.get("pseudo_iou_max", 0.30),
        )
        run_name = f"{Path(fcfg['weights']).stem}_mpii"
        res = finetune_yolo(
            yaml_path, weights=fcfg["weights"], project="runs/detector", name=run_name,
            epochs=fcfg["epochs"], imgsz=fcfg["imgsz"], batch=fcfg["batch"],
            lr0=fcfg["lr0"], freeze=fcfg["freeze"], workers=fcfg["workers"], device=device,
        )
        candidates = []
        if getattr(res, "save_dir", None) is not None:
            candidates.append(Path(res.save_dir) / "weights" / "best.pt")
        candidates.extend([
            Path("runs/detector") / run_name / "weights" / "best.pt",
            Path("runs/detect/runs/detector") / run_name / "weights" / "best.pt",
        ])
        ft_best = next((c for c in candidates if c.exists()), None)
        if ft_best is not None:
            dst = CHECKPOINT_DIR / "best_det.pt"
            shutil.copy2(ft_best, dst)
            best_weights = str(dst)
            print(f"Copiato detector fine-tuned in: {dst} (da {ft_best})")
        else:
            print(f"ATTENZIONE: best.pt non trovato nei percorsi attesi: {candidates}")

    if args.mode in ("sweep", "all"):
        scfg = cfg["sweep"]
        det = PersonDetector(
            best_weights, imgsz=cfg["zeroshot"]["imgsz"],
            conf=min(scfg["conf_grid"]), iou=0.70, use_nms=True, device=device,
        )
        df_sweep = sweep_conf_iou(
            det, df_val, TRAIN_IMG_DIR,
            conf_grid=scfg["conf_grid"], iou_grid=scfg["iou_grid"], batch_size=scfg["batch_size"],
        )
        df_sweep.to_csv(out_dir / "sweep_conf_iou.csv", index=False)
        print("\nTop 5 configurazioni (conf, iou):")
        print(df_sweep.head(5).to_string(index=False))

        # Calibrazione lineare dei box (valutata sul punto migliore)
        top = df_sweep.iloc[0]
        raw = det.predict_images(val_paths, batch_size=scfg["batch_size"],
                                 conf=float(top["conf"]), iou=float(top["iou_nms"]), desc="Calib check")
        pboxes = {k: v[0] for k, v in raw.items()}
        calib = fit_box_calibration(gt_val, pboxes, iou_thr=0.5)
        pboxes_cal = {k: apply_box_calibration(v, calib) for k, v in pboxes.items()}
        m_before = detection_recall(gt_val, pboxes, 0.5)
        m_after = detection_recall(gt_val, pboxes_cal, 0.5)
        print(f"\nCalibrazione box: {calib}")
        print(f"Recall@0.5 prima={m_before['recall']:.4f} -> dopo={m_after['recall']:.4f}")
        (out_dir / "box_calibration.json").write_text(json.dumps({
            "weights": best_weights, "conf": float(top["conf"]), "iou_nms": float(top["iou_nms"]),
            "calibration": calib, "recall_before": m_before["recall"], "recall_after": m_after["recall"],
        }, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
