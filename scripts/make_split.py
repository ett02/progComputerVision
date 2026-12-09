"""Genera (o verifica) lo split train/val raggruppato per vidx sul solo train.pkl."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.constants import SPLIT_DIR, TRAIN_PKL
from src.dataset import get_split, load_annotations


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val-size", type=float, default=0.15)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    split_path = SPLIT_DIR / f"split_seed{args.seed}.json"
    if args.force and split_path.exists():
        split_path.unlink()

    df = load_annotations(TRAIN_PKL)
    tr, va, split = get_split(df, split_file=split_path, seed=args.seed, val_size=args.val_size)

    assert not set(tr["vidx"]) & set(va["vidx"]), "LEAKAGE: vidx condivisi tra train e val!"
    assert not set(tr["image_name"]) & set(va["image_name"]), "LEAKAGE: immagini condivise!"

    print(f"Split salvato in: {split_path}")
    print(f"Train: {len(tr):5d} istanze | {tr['image_name'].nunique():5d} immagini | {tr['vidx'].nunique():4d} video")
    print(f"Val:   {len(va):5d} istanze | {va['image_name'].nunique():5d} immagini | {va['vidx'].nunique():4d} video")
    print(f"Rapporto val istanze: {len(va) / len(df):.3f} | vidx overlap: 0")


if __name__ == "__main__":
    main()
