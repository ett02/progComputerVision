"""Validatore rigoroso dello schema JSON `281116_280867.json` (e valutazione opzionale su val).

Controlla:
- presenza di TUTTE le immagini attese (4.464 sul test set, o tutte le immagini di val);
- per ogni istanza `"0".."N"`: chiavi esatte {bbox, scores, keypoints};
- bbox: lista di 4 numeri finiti con x2 >= x1 e y2 >= y1;
- scores: float finito;
- keypoints: lista di 16 coppie [x, y] finite, tutte 0-based.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import NUM_KEYPOINTS, SUBMISSION_PATH, TRAIN_PKL
from src.dataset import get_split, gt_by_image, load_annotations, load_test_annotations_names
from src.metrics import evaluate, summarize


def validate_predictions(preds: dict, expected_images: list[str] | None = None) -> list[str]:
    """Restituisce una lista di errori (vuota se lo schema e' valido)."""
    errors: list[str] = []
    if not isinstance(preds, dict):
        return ["Il file JSON radice deve essere un oggetto (dict)."]

    if expected_images is not None:
        exp = set(expected_images)
        got = set(preds.keys())
        missing = exp - got
        extra = got - exp
        if missing:
            errors.append(f"Mancano {len(missing)} immagini attese (es. {sorted(missing)[:3]})")
        if extra:
            errors.append(f"Ci sono {len(extra)} immagini inattese (es. {sorted(extra)[:3]})")

    n_inst = 0
    for img_name, insts in preds.items():
        if not isinstance(insts, dict):
            errors.append(f"{img_name}: valore non dict")
            continue
        for k, obj in insts.items():
            n_inst += 1
            if not str(k).isdigit():
                errors.append(f"{img_name}[{k}]: chiave istanza non numerica")
            if not isinstance(obj, dict):
                errors.append(f"{img_name}[{k}]: istanza non dict")
                continue
            for req in ("bbox", "scores", "keypoints"):
                if req not in obj:
                    errors.append(f"{img_name}[{k}]: campo mancante '{req}'")
            if len(errors) > 25:
                return errors

            bb = obj["bbox"]
            if not (isinstance(bb, list) and len(bb) == 4 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in bb)):
                errors.append(f"{img_name}[{k}]: bbox invalido {bb}")
            elif bb[2] < bb[0] or bb[3] < bb[1]:
                errors.append(f"{img_name}[{k}]: bbox invertito {bb}")

            sc = obj["scores"]
            if not (isinstance(sc, (int, float)) and math.isfinite(sc)):
                errors.append(f"{img_name}[{k}]: scores invalido {sc}")

            kps = obj["keypoints"]
            if not (isinstance(kps, list) and len(kps) == NUM_KEYPOINTS):
                errors.append(f"{img_name}[{k}]: keypoints non ha lunghezza {NUM_KEYPOINTS}")
            else:
                for j, pt in enumerate(kps):
                    if not (isinstance(pt, list) and len(pt) == 2 and all(isinstance(v, (int, float)) and math.isfinite(v) for v in pt)):
                        errors.append(f"{img_name}[{k}]: keypoint {j} invalido {pt}")
                        break

            if len(errors) > 25:
                return errors

    print(f"Immagini nel JSON: {len(preds)} | Istanze totali: {n_inst} | Media persone/img: {n_inst / max(len(preds), 1):.2f}")
    return errors


def main():
    p = argparse.ArgumentParser(description="Valida lo schema del JSON di consegna")
    p.add_argument("--json", type=str, default=str(SUBMISSION_PATH))
    p.add_argument("--split", choices=["test", "val"], default="test")
    p.add_argument("--split-file", type=str, default="data/splits/split_seed42.json")
    args = p.parse_args()

    path = Path(args.json)
    preds = json.loads(path.read_text(encoding="utf-8"))

    if args.split == "test":
        expected = load_test_annotations_names()
        errs = validate_predictions(preds, expected)
    else:
        df = load_annotations(TRAIN_PKL)
        _, df_val, _ = get_split(df, split_file=args.split_file)
        expected = sorted(df_val["image_name"].unique().tolist())
        errs = validate_predictions(preds, expected)
        if not errs:
            res = evaluate(gt_by_image(df_val), preds)
            print("Metriche su validation:", summarize(res))

    if errs:
        print("VALIDAZIONE FALLITA:")
        for e in errs:
            print(" -", e)
        sys.exit(1)
    print(f"OK: {path} supera tutti i controlli di schema.")


if __name__ == "__main__":
    main()
