"""Training e valutazione (oracle con box GT) dello Stadio 2: ViTPose-Base.

- AMP `bfloat16` su GPU (nativo su Blackwell, nessun GradScaler).
- AdamW con 2 gruppi di learning rate: backbone (lr * backbone_lr_mult) e decoder (lr).
- Warmup lineare + Cosine Annealing, gradient clipping.
- Checkpoint del miglior PCKh@0.1 (0.6*diag) su validation + `history.csv` per i grafici.

Uso:
    from src.train_pose import train
    train("p1_b256_mse_coco")                       # esperimento predefinito
    train("p1_b256_mse_coco", epochs=5)             # con override puntuali

    python -m src.train_pose p2_b256_ohkm_coco      # da terminale
"""
from __future__ import annotations

import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .constants import CHECKPOINT_DIR, OUTPUT_DIR, TRAIN_IMG_DIR, TRAIN_PKL
from .dataset import PoseDataset, get_split, gt_by_image, load_annotations
from .decoding import decode_heatmaps, hm_to_original, predict_heatmaps
from .losses import JointsMSELoss
from .metrics import evaluate, summarize
from .models import build_model

# --------------------------------------------------------------------------------------
# Configurazione: un unico dizionario di default + piccoli override per ogni esperimento
# --------------------------------------------------------------------------------------
DEFAULT_CFG = dict(
    seed=42,
    input_size=(256, 192),      # (H, W) del crop
    heatmap_size=(64, 48),      # (H, W) delle heatmap = input / 4
    sigma=2.0,                  # sigma gaussiana delle heatmap target
    bbox_padding=1.25,          # espansione del box (+25%)
    vis0_weight=1.0,            # peso dei keypoint annotati ma occlusi (vis == 0)
    loss_topk=None,             # None = MSE standard; K = OHKM sui K keypoint piu' difficili
    grad_checkpointing=False,
    # augmentation (solo train)
    aug=dict(scale_factor=0.30, rot_factor=35.0, rot_prob=0.6, flip_prob=0.5,
             half_body_prob=0.3, half_body_min_joints=8, color_jitter_prob=0.5, erasing_prob=0.3),
    # ottimizzazione
    epochs=60, batch_size=64, lr=5e-4, backbone_lr_mult=0.2, weight_decay=0.05,
    warmup_iters=500, min_lr_ratio=0.01, grad_clip=1.0, num_workers=8, eval_every=2,
    # valutazione
    flip_test=True, decode="dark", blur_kernel=11,
)

EXPERIMENTS = {
    "p1_b256_mse_coco": {},                                                   # baseline
    "p2_b256_ohkm_coco": dict(loss_topk=8),                                   # MSE vs OHKM
    "p3_b256_mse_vis0_05": dict(vis0_weight=0.5),                             # peso vis==0
    "p4_b384_mse_coco": dict(input_size=(384, 288), heatmap_size=(96, 72), sigma=3.0,
                             batch_size=32, lr=3e-4, epochs=50, grad_checkpointing=True),
}


def get_cfg(name: str, **overrides) -> dict:
    cfg = {**DEFAULT_CFG, "name": name, **EXPERIMENTS[name], **overrides}
    return cfg


def _lr_factor(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = min(max((step - warmup_steps) / max(total_steps - warmup_steps, 1), 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def evaluate_pose_oracle(model, val_loader, df_val, device, cfg: dict, amp_dtype=torch.bfloat16) -> dict:
    """Valuta ViTPose sui bounding box GT del validation set (oracle Stadio 1)."""
    model.eval()
    preds_by_img: dict[str, dict] = {}
    counters: dict[str, int] = {}

    for batch in tqdm(val_loader, desc="Val pose", leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        hm = predict_heatmaps(model, imgs, flip_test=cfg["flip_test"], amp_dtype=amp_dtype).cpu().numpy()
        coords_hm, maxvals = decode_heatmaps(hm, method=cfg["decode"], blur_kernel=cfg["blur_kernel"])
        coords_orig = hm_to_original(coords_hm, batch["inv_hm"].numpy())

        for i, idx in enumerate(batch["index"].numpy()):
            r = df_val.iloc[int(idx)]
            pid = counters.get(r["image_name"], 0)
            counters[r["image_name"]] = pid + 1
            preds_by_img.setdefault(r["image_name"], {})[str(pid)] = {
                "bbox": r["bbox"].tolist(),
                "scores": float(np.mean(maxvals[i])),
                "keypoints": coords_orig[i].tolist(),
            }
    return evaluate(gt_by_image(df_val), preds_by_img)


def train(name: str, full_train: bool = False, resume: str | None = None, **overrides) -> Path:
    """Esegue il training dell'esperimento `name`. Restituisce il path del checkpoint migliore."""
    cfg = get_cfg(name, **overrides)
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_name = name + ("_full" if full_train else "")
    exp_dir = OUTPUT_DIR / "experiments" / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    (exp_dir / "config.json").write_text(json.dumps(cfg, indent=2, default=list), encoding="utf-8")

    # ---- dati ----
    df = load_annotations(TRAIN_PKL)
    df_train, df_val, _ = get_split(df, split_file="data/splits/split_seed42.json")
    if full_train:
        df_train = df.reset_index(drop=True)
    ds_kw = dict(input_size=cfg["input_size"], heatmap_size=cfg["heatmap_size"], sigma=cfg["sigma"],
                 bbox_padding=cfg["bbox_padding"], vis0_weight=cfg["vis0_weight"])
    train_ds = PoseDataset(df_train, TRAIN_IMG_DIR, train=True, aug=cfg["aug"], **ds_kw)
    val_ds = PoseDataset(df_val, TRAIN_IMG_DIR, train=False, **ds_kw)
    nw = cfg["num_workers"] if device.type == "cuda" else min(cfg["num_workers"], 2)
    loader_kw = dict(batch_size=cfg["batch_size"], num_workers=nw, pin_memory=device.type == "cuda",
                     persistent_workers=nw > 0)
    train_loader = DataLoader(train_ds, shuffle=True, drop_last=True, **loader_kw)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kw)

    # ---- modello, loss, ottimizzatore ----
    model = build_model(cfg["input_size"], pretrained=True, grad_checkpointing=cfg["grad_checkpointing"]).to(device)
    criterion = JointsMSELoss(cfg["loss_topk"]).to(device)
    optimizer = torch.optim.AdamW(
        [{"params": model.backbone.parameters(), "lr_scale": cfg["backbone_lr_mult"]},
         {"params": model.head.parameters(), "lr_scale": 1.0}],
        lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16

    epochs = cfg["epochs"]
    total_steps = epochs * len(train_loader)
    start_epoch, best_score = 0, -1.0
    if resume:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch, best_score = ckpt["epoch"] + 1, ckpt["best_score"]
        print(f"Ripreso da {resume} (epoca {start_epoch}, best {best_score:.4f})")

    best_path, last_path, hist_path = CHECKPOINT_DIR / f"{exp_name}_best.pt", exp_dir / "last.pt", exp_dir / "history.csv"
    fields = ["epoch", "train_loss", "lr", "pckh@0.1_hf0.6", "pckh@0.1_hf1", "elapsed_s"]
    if start_epoch == 0:
        with open(hist_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    # ---- loop ----
    step = start_epoch * len(train_loader)
    print(f"[{exp_name}] device={device} | {len(train_ds)} train / {len(val_ds)} val | {epochs} epoche")
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        model.train()
        running = 0.0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False):
            factor = _lr_factor(step, total_steps, cfg["warmup_iters"], cfg["min_lr_ratio"])
            for g in optimizer.param_groups:
                g["lr"] = cfg["lr"] * g["lr_scale"] * factor
            imgs = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            weights = batch["target_weight"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = criterion(model(imgs), targets, weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            optimizer.step()
            running += loss.item()
            step += 1

        row = {"epoch": epoch + 1, "train_loss": round(running / len(train_loader), 6),
               "lr": cfg["lr"] * factor, "pckh@0.1_hf0.6": "", "pckh@0.1_hf1": ""}

        if not full_train and ((epoch + 1) % cfg["eval_every"] == 0 or epoch + 1 == epochs):
            res = evaluate_pose_oracle(model, val_loader, df_val, device, cfg, amp_dtype if use_amp else None)
            row["pckh@0.1_hf0.6"], row["pckh@0.1_hf1"] = round(res["pckh@0.1_hf0.6"], 5), round(res["pckh@0.1_hf1"], 5)
            print(f"Ep {epoch + 1:02d}/{epochs} | loss={row['train_loss']:.5f} | {summarize(res)}")
            if res["pckh@0.1_hf0.6"] > best_score:
                best_score = res["pckh@0.1_hf0.6"]
                torch.save({"model": model.state_dict(), "config": cfg, "epoch": epoch,
                            "best_score": best_score}, best_path)
                (exp_dir / "metrics_best.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        else:
            print(f"Ep {epoch + 1:02d}/{epochs} | loss={row['train_loss']:.5f}")

        row["elapsed_s"] = round(time.time() - t0, 1)
        with open(hist_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "config": cfg,
                    "epoch": epoch, "best_score": best_score}, last_path)

    if full_train:
        torch.save({"model": model.state_dict(), "config": cfg, "epoch": epochs - 1}, best_path)
    return best_path


if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in EXPERIMENTS:
        sys.exit(f"Uso: python -m src.train_pose <{'|'.join(EXPERIMENTS)}> [--full-train]")
    print("Checkpoint finale:", train(sys.argv[1], full_train="--full-train" in sys.argv))
