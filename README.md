# Multi-Person 2D Pose Estimation (Top-Down: YOLO26 + ViTPose-Base)

Pipeline completa di stima della posa 2D multi-persona in **PyTorch puro** (senza `mmpose`/`mmcv`), progettata per GPU NVIDIA RTX 5070 Ti (Blackwell `sm_120`, CUDA 12.8+, `bfloat16`).

- **Stadio 1 (Person Detector):** YOLO26 (`ultralytics`, classe `person`, testa one-to-many + NMS classica `nms=True`).
- **Ponte Stadio 1 → 2:** ritaglio affine unbiased (UDP) con espansione del 25%, aspect ratio preservato e riproiezione inversa esatta.
- **Stadio 2 (Pose Estimator):** ViTPose-Base (`ViT-B/16` + `SimpleDecoder` 16 canali MPII) in PyTorch puro, decoding sub-pixel **DARK** e **Flip-Test (TTA)**.
- **Metriche ufficiali:** `Recall@0.5` (sbarramento ≥ 0.80, target > 0.92) e `PCKh@0.1` (baseline-1 = 0.34, baseline-2 = 0.38, target 0.45+).
- **Deliverable JSON:** `outputs/281116_280867.json`.

---

## 1. Setup dell'ambiente (macchina di training con RTX 5070 Ti)

Assicurati che la cartella `data/` (non tracciata da git) contenga `train.pkl`, `test.pkl` e `dataset/{train,test}/*.jpg`, poi esegui:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python scripts/check_env.py
```

Verifica test automatici (incluso il sanity check affine + DARK round-trip):
```bash
.venv/bin/python -m pytest tests -v
```

---

## 2. Flusso operativo

### Passo 1 — Split train/val raggruppato per `vidx` e EDA
```bash
.venv/bin/python scripts/make_split.py
```
Apri ed esegui `notebooks/01_eda_and_sanity_check.ipynb` per le statistiche del dataset e i controlli visivi.

### Passo 2 — Stadio 1: YOLO26 (zero-shot, fine-tuning, sweep `conf`/`iou`)
```bash
.venv/bin/python scripts/train_detector.py --config configs/det_yolo26.yaml --mode all
```
Confronta `yolo26m`/`yolo26l` con `nms=True` vs `nms=False`, esegue il fine-tuning sul solo split train (con pseudo-label COCO per le persone non annotate in MPII) e salva lo sweep in `outputs/detector/sweep_conf_iou.csv` e il modello migliore in `checkpoints/best_det.pt`.

### Passo 3 — Stadio 2: ViTPose-Base e ablation
```bash
# P1: Baseline ViTPose-B 256x192, init COCO-pose, JointsMSELoss
.venv/bin/python -m src.train_pose --config configs/pose_b256_mse.yaml

# P2: Confronto loss -> JointsOHKMMSELoss (topk=8)
.venv/bin/python -m src.train_pose --config configs/pose_b256_ohkm.yaml

# P3: Confronto peso vis==0 (0.5 vs 1.0)
.venv/bin/python -m src.train_pose --config configs/pose_b256_vis0_05.yaml

# P5: Confronto pre-training -> MAE ImageNet
.venv/bin/python -m src.train_pose --config configs/pose_b256_mae.yaml

# P4: Alta risoluzione 384x288 (heatmap 96x72) per massimizzare PCKh@0.1
.venv/bin/python -m src.train_pose --config configs/pose_b384_mse.yaml
```
Tutti gli esperimenti salvano curve e metriche in `outputs/experiments/<nome>/` e il miglior checkpoint in `checkpoints/<nome>_best.pt`.

### Passo 4 — Valutazione End-to-End, Ablation Inferenza ed Export JSON
```bash
# Valutazione end-to-end sulla validation (YOLO + ViTPose)
.venv/bin/python scripts/run_export.py \
  --det checkpoints/best_det.pt \
  --pose checkpoints/p4_b384_mse_coco_best.pt \
  --mode val

# Ablation decoding (argmax / quarter / dark) x flip-test (off / on)
.venv/bin/python scripts/run_export.py \
  --det checkpoints/best_det.pt \
  --pose checkpoints/p4_b384_mse_coco_best.pt \
  --mode ablation_infer

# Export finale sul test set + validazione rigorosa dello schema
.venv/bin/python scripts/run_export.py \
  --det checkpoints/best_det.pt \
  --pose checkpoints/p4_b384_mse_coco_best.pt \
  --mode export

# Validazione standalone di outputs/281116_280867.json
.venv/bin/python scripts/validate_json.py --json outputs/281116_280867.json --split test
```

I notebook `notebooks/02_train_pipeline.ipynb` e `notebooks/03_test_and_export.ipynb` eseguono e documentano l'intero flusso con grafici e analisi qualitativa pronta per la presentazione.
