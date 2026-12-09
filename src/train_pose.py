"""Training e valutazione (oracle con box GT) dello Stadio 2: ViTPose-Base.

Caratteristiche principali:
- `torch.amp.autocast('cuda', dtype=torch.bfloat16)` su Blackwell (nativo, senza GradScaler).
- AdamW con Layer-Wise Learning Rate Decay sulla backbone ViT (decoder a lr pieno).
- Warmup lineare per `warmup_iters` passi + Cosine Annealing fino a `min_lr_ratio * lr`.
- Gradient clipping (`clip_grad_norm_`).
- Checkpointing automatico del miglior `PCKh@0.1` (con `head_factor` da config, default 0.6).
- Log completo in CSV (`history.csv`) e `metrics_best.json` per grafici e presentazione.

Uso da riga di comando:
    python -m src.train_pose --config configs/pose_b256_mse.yaml
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .config import get_device, load_config, save_config, set_seed
from .constants import CHECKPOINT_DIR, OUTPUT_DIR, TRAIN_IMG_DIR, TRAIN_PKL
from .dataset import PoseDataset, get_split, gt_by_image, load_annotations
from .decoding import decode_heatmaps, hm_to_original, predict_heatmaps
from .losses import build_loss
from .metrics import evaluate, summarize
from .models import build_model, param_groups_lrd


def _lr_factor(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
    progress = min(max(progress, 0.0), 1.0)
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * progress))


def set_optimizer_lr(optimizer: torch.optim.Optimizer, base_lr: float, factor: float) -> None:
    for pg in optimizer.param_groups:
        pg["lr"] = base_lr * pg.get("lr_scale", 1.0) * factor


@torch.no_grad()
def evaluate_pose_oracle(
    model: torch.nn.Module,
    val_loader: DataLoader,
    df_val,
    device: torch.device,
    flip_test: bool = True,
    decode_method: str = "dark",
    blur_kernel: int = 11,
    amp_dtype: torch.dtype | None = torch.bfloat16,
    alpha: float = 0.1,
) -> dict:
    """Valuta ViTPose sui bounding box GT del validation set (oracle stage-1)."""
    model.eval()
    preds_by_img: dict[str, dict] = {}
    counters: dict[str, int] = {}

    for batch in tqdm(val_loader, desc="Val pose", leave=False):
        imgs = batch["image"].to(device, non_blocking=True)
        inv_hm = batch["inv_hm"].numpy()
        indices = batch["index"].numpy()

        hm = predict_heatmaps(model, imgs, flip_test=flip_test, amp_dtype=amp_dtype).cpu().numpy()
        coords_hm, maxvals = decode_heatmaps(hm, method=decode_method, blur_kernel=blur_kernel)
        coords_orig = hm_to_original(coords_hm, inv_hm)

        for i, idx in enumerate(indices):
            r = df_val.iloc[int(idx)]
            img_name = r["image_name"]
            pid = counters.get(img_name, 0)
            counters[img_name] = pid + 1
            preds_by_img.setdefault(img_name, {})[str(pid)] = {
                "bbox": r["bbox"].tolist(),
                "scores": float(np.mean(maxvals[i])),
                "keypoints": coords_orig[i].tolist(),
            }

    gt = gt_by_image(df_val)
    return evaluate(gt, preds_by_img, iou_thr=0.5, alpha=alpha, head_factors=(0.6, 1.0))


def train(cfg: dict, full_train: bool = False, resume: str | None = None) -> Path:
    """Esegue il training completo descritto in `cfg`. Restituisce il path al checkpoint best."""
    set_seed(cfg.get("seed", 42))
    device = get_device()
    exp_name = cfg["name"] + ("_full" if full_train else "")
    exp_dir = OUTPUT_DIR / "experiments" / exp_name
    exp_dir.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    save_config(cfg, exp_dir / "config.yaml")

    df = load_annotations(TRAIN_PKL)
    dcfg = cfg["data"]
    df_train, df_val, _ = get_split(df, split_file=dcfg.get("split_file"))
    if full_train:
        df_train = df.reset_index(drop=True)

    mcfg = cfg["model"]
    in_size = tuple(mcfg["input_size"])
    hm_size = tuple(mcfg["heatmap_size"])

    train_ds = PoseDataset(
        df_train, TRAIN_IMG_DIR, train=True, input_size=in_size, heatmap_size=hm_size,
        sigma=dcfg["sigma"], bbox_padding=dcfg["bbox_padding"],
        vis0_weight=dcfg["vis0_weight"], aug=dcfg.get("aug"),
    )
    val_ds = PoseDataset(
        df_val, TRAIN_IMG_DIR, train=False, input_size=in_size, heatmap_size=hm_size,
        sigma=dcfg["sigma"], bbox_padding=dcfg["bbox_padding"],
        vis0_weight=dcfg["vis0_weight"],
    )

    tcfg = cfg["train"]
    nw = int(tcfg.get("num_workers", 6)) if device.type == "cuda" else min(int(tcfg.get("num_workers", 2)), 2)
    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=tcfg["batch_size"], shuffle=True,
        num_workers=nw, pin_memory=pin, drop_last=True, persistent_workers=nw > 0,
    )
    val_loader = DataLoader(
        val_ds, batch_size=tcfg["batch_size"], shuffle=False,
        num_workers=nw, pin_memory=pin, persistent_workers=nw > 0,
    )

    model = build_model(mcfg).to(device)
    print(f"[{exp_name}] device={device} | init={model.init_info}")
    criterion = build_loss(cfg["loss"]).to(device)

    pgs = param_groups_lrd(model, tcfg["lr"], tcfg["weight_decay"], tcfg.get("layer_decay", 0.75))
    optimizer = torch.optim.AdamW(pgs, lr=tcfg["lr"], betas=(0.9, 0.999))

    amp_mode = str(tcfg.get("amp", "bf16")).lower()
    amp_dtype = torch.bfloat16 if amp_mode == "bf16" else (torch.float16 if amp_mode == "fp16" else None)
    use_amp = device.type == "cuda" and amp_dtype is not None
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    epochs = int(tcfg["epochs"])
    total_steps = epochs * len(train_loader)
    warmup = int(tcfg.get("warmup_iters", 500))
    min_lr_ratio = float(tcfg.get("min_lr_ratio", 0.01))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    eval_every = int(tcfg.get("eval_every", 2))

    ecfg = cfg.get("eval", {})
    hf_sel = float(ecfg.get("head_factor", 0.6))
    sel_key = f"pckh@0.1_hf{hf_sel:g}"

    start_epoch = 0
    best_score = -1.0
    if resume:
        ckpt = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        start_epoch = int(ckpt.get("epoch", 0)) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        print(f"Ripreso da {resume} (epoch {start_epoch}, best {best_score:.4f})")

    best_path = CHECKPOINT_DIR / f"{exp_name}_best.pt"
    last_path = exp_dir / "last.pt"
    hist_path = exp_dir / "history.csv"
    fields = [
        "epoch", "train_loss", "lr_head", "pckh@0.1_hf0.6", "pckh@0.1_hf1",
        "pckh@0.1_hf0.6_jointlevel", "elapsed_s",
    ]
    if not hist_path.exists() or start_epoch == 0:
        with open(hist_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writeheader()

    global_step = start_epoch * len(train_loader)
    for epoch in range(start_epoch, epochs):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{epochs}", leave=False)
        for batch in pbar:
            factor = _lr_factor(global_step, total_steps, warmup, min_lr_ratio)
            set_optimizer_lr(optimizer, tcfg["lr"], factor)

            imgs = batch["image"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            weights = batch["target_weight"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype or torch.float32, enabled=use_amp):
                preds = model(imgs)
                loss = criterion(preds, targets, weights)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            running_loss += float(loss.item())
            global_step += 1
            pbar.set_postfix(loss=f"{loss.item():.5f}", lr=f"{tcfg['lr'] * factor:.2e}")

        train_loss = running_loss / max(len(train_loader), 1)
        lr_head = tcfg["lr"] * _lr_factor(global_step - 1, total_steps, warmup, min_lr_ratio)

        row = {
            "epoch": epoch + 1, "train_loss": round(train_loss, 6), "lr_head": lr_head,
            "pckh@0.1_hf0.6": "", "pckh@0.1_hf1": "", "pckh@0.1_hf0.6_jointlevel": "",
            "elapsed_s": round(time.time() - t0, 1),
        }

        do_eval = (not full_train) and (((epoch + 1) % eval_every == 0) or (epoch + 1 == epochs))
        if do_eval:
            res = evaluate_pose_oracle(
                model, val_loader, df_val, device,
                flip_test=ecfg.get("flip_test", True),
                decode_method=ecfg.get("decode", "dark"),
                blur_kernel=ecfg.get("blur_kernel", 11),
                amp_dtype=amp_dtype,
            )
            row["pckh@0.1_hf0.6"] = round(res["pckh@0.1_hf0.6"], 5)
            row["pckh@0.1_hf1"] = round(res["pckh@0.1_hf1"], 5)
            row["pckh@0.1_hf0.6_jointlevel"] = round(res["pckh@0.1_hf0.6_jointlevel"], 5)
            score = res[sel_key]
            print(f"Ep {epoch + 1:02d}/{epochs} | loss={train_loss:.5f} | {summarize(res)} | {row['elapsed_s']}s")

            if score > best_score:
                best_score = score
                torch.save({
                    "model": model.state_dict(), "config": cfg,
                    "epoch": epoch, "best_score": best_score,
                }, best_path)
                save_metrics = {k: v for k, v in res.items() if k != "errors_norm"}
                (exp_dir / "metrics_best.json").write_text(json.dumps(save_metrics, indent=2), encoding="utf-8")
        else:
            print(f"Ep {epoch + 1:02d}/{epochs} | loss={train_loss:.5f} | lr={lr_head:.2e} | {row['elapsed_s']}s")

        with open(hist_path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)

        torch.save({
            "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "config": cfg, "epoch": epoch, "best_score": best_score,
        }, last_path)

    if full_train:
        torch.save({"model": model.state_dict(), "config": cfg, "epoch": epochs - 1}, best_path)
    return best_path


def main():
    p = argparse.ArgumentParser(description="Training ViTPose-Base (Stadio 2)")
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--full-train", action="store_true", help="Addestra su tutto train.pkl (senza val)")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--epochs", type=int, default=None, help="Override numero epoche")
    p.add_argument("--batch-size", type=int, default=None, help="Override batch size")
    args = p.parse_args()

    cfg = load_config(args.config)
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    best = train(cfg, full_train=args.full_train, resume=args.resume)
    print(f"Checkpoint finale salvato in: {best}")


if __name__ == "__main__":
    main()
