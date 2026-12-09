"""Valutazione end-to-end su validation (inclusa ablation decoding/TTA) ed export `281116_280867.json`.

Esempi:
  python scripts/run_export.py --det checkpoints/best_det.pt --pose checkpoints/p1_b256_mse_coco_best.pt --mode val
  python scripts/run_export.py --det checkpoints/best_det.pt --pose checkpoints/p1_b256_mse_coco_best.pt --mode export
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import OUTPUT_DIR, SUBMISSION_PATH, TEST_IMG_DIR, TRAIN_IMG_DIR, TRAIN_PKL
from src.dataset import get_split, gt_by_image, load_annotations
from src.metrics import evaluate, summarize
from src.pipeline import TopDownPipeline, export_submission
from scripts.validate_json import validate_predictions


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--det", type=str, required=True, help="Pesi YOLO26 (.pt)")
    p.add_argument("--pose", type=str, required=True, help="Checkpoint ViTPose (.pt)")
    p.add_argument("--mode", choices=["val", "ablation_infer", "export"], default="val")
    p.add_argument("--split-file", type=str, default="data/splits/split_seed42.json")
    p.add_argument("--det-imgsz", type=int, default=960)
    p.add_argument("--det-conf", type=float, default=0.15)
    p.add_argument("--det-iou", type=float, default=0.70)
    p.add_argument("--calib-json", type=str, default=None, help="Opzionale: box_calibration.json")
    p.add_argument("--out", type=str, default=str(SUBMISSION_PATH))
    args = p.parse_args()

    calib = None
    if args.calib_json and Path(args.calib_json).exists():
        calib = json.loads(Path(args.calib_json).read_text(encoding="utf-8")).get("calibration")

    pipe = TopDownPipeline.from_checkpoints(
        det_weights=args.det, pose_ckpt=args.pose,
        det_imgsz=args.det_imgsz, det_conf=args.det_conf, det_iou=args.det_iou,
        use_nms=True, flip_test=True, decode_method="dark", box_calibration=calib,
    )

    if args.mode in ("val", "ablation_infer"):
        df = load_annotations(TRAIN_PKL)
        _, df_val, _ = get_split(df, split_file=args.split_file)
        gt = gt_by_image(df_val)
        val_imgs = sorted(gt.keys())

        if args.mode == "val":
            preds = pipe.predict_dataset(val_imgs, img_dir=TRAIN_IMG_DIR, desc="Val E2E")
            val_json = OUTPUT_DIR / "val_e2e_preds.json"
            val_json.parent.mkdir(parents=True, exist_ok=True)
            val_json.write_text(json.dumps(preds), encoding="utf-8")
            assert not validate_predictions(preds, val_imgs)
            res = evaluate(gt, preds)
            print("Val E2E:", summarize(res))
            save_m = {k: v for k, v in res.items() if k != "errors_norm"}
            (OUTPUT_DIR / "val_e2e_metrics.json").write_text(json.dumps(save_m, indent=2), encoding="utf-8")
        else:
            # Ablation in inferenza (costo zero di training): decoding e flip-test
            rows = []
            for decode in ("argmax", "quarter", "dark"):
                for flip in (False, True):
                    pipe.decode_method = decode
                    pipe.flip_test = flip
                    preds = pipe.predict_dataset(val_imgs, img_dir=TRAIN_IMG_DIR,
                                                 desc=f"Abl {decode} flip={flip}")
                    res = evaluate(gt, preds)
                    row = {"decode": decode, "flip_test": flip,
                           "pckh@0.1_hf0.6": res["pckh@0.1_hf0.6"], "pckh@0.1_hf1": res["pckh@0.1_hf1"]}
                    rows.append(row)
                    print(row)
            (OUTPUT_DIR / "ablation_inference.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")

    elif args.mode == "export":
        out = export_submission(pipe, output_path=args.out, img_dir=TEST_IMG_DIR)
        preds = json.loads(out.read_text(encoding="utf-8"))
        from src.dataset import load_test_annotations_names
        errs = validate_predictions(preds, load_test_annotations_names())
        assert not errs, f"Errori nello schema finale: {errs}"
        print(f"Esportazione completata e validata: {out}")


if __name__ == "__main__":
    main()
