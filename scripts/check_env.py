"""Controlla l'ambiente (GPU, CUDA/Blackwell sm_120, bf16, versioni librerie, dataset)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import importlib
import torch

from src.constants import TEST_IMG_DIR, TEST_PKL, TRAIN_IMG_DIR, TRAIN_PKL


def main():
    print(f"Python:  {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__} | CUDA build: {torch.version.cuda}")
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        cap = torch.cuda.get_device_capability(0)
        archs = torch.cuda.get_arch_list()
        print(f"GPU:     {name} | compute capability: sm_{cap[0]}{cap[1]}")
        print(f"Archs:   {archs}")
        print(f"sm_120 supportato: {'sm_120' in ' '.join(archs)}")
        x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            y = x @ x
        torch.cuda.synchronize()
        print(f"bf16 matmul OK: shape={tuple(y.shape)}, finite={bool(torch.isfinite(y).all())}")
    else:
        print("GPU:     nessuna GPU CUDA disponibile (modalita' CPU)")

    print("\nLibrerie:")
    for mod in ["ultralytics", "timm", "transformers", "albumentations", "cv2", "sklearn", "pandas", "pyarrow", "numpy"]:
        try:
            m = importlib.import_module(mod)
            print(f"  {mod:15s}: {getattr(m, '__version__', 'ok')}")
        except Exception as e:
            print(f"  {mod:15s}: MANCANTE ({e})")

    print("\nDataset:")
    for label, p in [("train.pkl", TRAIN_PKL), ("test.pkl", TEST_PKL),
                     ("train imgs", TRAIN_IMG_DIR), ("test imgs", TEST_IMG_DIR)]:
        exists = p.exists()
        extra = f" ({len(list(p.glob('*.jpg')))} jpg)" if exists and p.is_dir() else ""
        print(f"  {label:12s}: {'OK' if exists else 'MANCANTE'} -> {p}{extra}")


if __name__ == "__main__":
    main()
