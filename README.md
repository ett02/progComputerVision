# Multi-Person 2D Pose Estimation (Top-Down: YOLO26 + ViTPose-Base)

Pipeline di stima della posa 2D multi-persona su MPII, progettata per GPU NVIDIA RTX 5070 Ti (Blackwell `sm_120`, CUDA 12.8+, `bfloat16`). Niente `mmpose`/`mmcv`.

- **Stadio 1 (Person Detector):** YOLO26 (`ultralytics`, classe `person`, testa one-to-many + NMS classica `nms=True`).
- **Ponte Stadio 1 → 2:** ritaglio affine unbiased (UDP) con espansione del 25%, aspect ratio preservato e riproiezione inversa esatta.
- **Stadio 2 (Pose Estimator):** ViTPose-Base (backbone `ViT-B/16` di Hugging Face pre-addestrata su COCO-pose + `SimpleDecoder` a 16 canali scritto in PyTorch), decoding sub-pixel **DARK** e **Flip-Test (TTA)**.
- **Metriche ufficiali:** `Recall@0.5` (sbarramento ≥ 0.80, target > 0.92) e `PCKh@0.1` (baseline-1 = 0.34, baseline-2 = 0.38, target 0.45+).
- **Deliverable JSON:** `outputs/281116_280867.json`.

Documentazione tecnica: [docs/ARCHITETTURA_E_CLASSI.md](docs/ARCHITETTURA_E_CLASSI.md).

---

## 1. Setup dell'ambiente (macchina di training con RTX 5070 Ti)

Assicurati che la cartella `data/` (non tracciata da git) contenga `train.pkl`, `test.pkl` e `dataset/{train,test}/*.jpg`, poi:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest tests -v     # include il sanity check affine + DARK
```

---

## 2. Flusso operativo

Il flusso è guidato dai 3 notebook in `notebooks/` (che importano tutto da `src/`); qui sotto i comandi equivalenti da terminale.

### Passo 1 — EDA e split raggruppato per `vidx`
Esegui `notebooks/01_eda_and_sanity_check.ipynb`: crea `data/splits/split_seed42.json` (condiviso da Stadio 1 e 2), mostra le statistiche del dataset e il sanity check del ponte affine.

### Passo 2 — Stadio 1: YOLO26 (zero-shot, fine-tuning, sweep `conf`/`iou`)
```bash
.venv/bin/python scripts/train_detector.py --mode all      # oppure zeroshot | finetune | sweep
```
Confronta `yolo26m`/`yolo26l` con `nms=True` vs `nms=False`, fa il fine-tuning sul solo split train, salva lo sweep in `outputs/detector/sweep_conf_iou.csv` e il modello in `checkpoints/best_det.pt`. Le costanti (epoche, `imgsz`, griglie dello sweep) sono in cima allo script.

### Passo 3 — Stadio 2: ViTPose-Base e ablation
Gli iperparametri stanno in `src/train_pose.py` (`DEFAULT_CFG` + un piccolo override per esperimento in `EXPERIMENTS`):

```bash
.venv/bin/python -m src.train_pose p1_b256_mse_coco      # baseline: MSE, 256x192, init COCO-pose
.venv/bin/python -m src.train_pose p2_b256_ohkm_coco     # loss OHKM (top-8 keypoint)
.venv/bin/python -m src.train_pose p3_b256_mse_vis0_05   # peso 0.5 per i keypoint occlusi (vis==0)
.venv/bin/python -m src.train_pose p4_b384_mse_coco      # alta risoluzione 384x288
```
Da Python: `train("p1_b256_mse_coco", epochs=30)` accetta override puntuali (`lr`, `batch_size`, ...) e `resume="outputs/experiments/<exp>/last.pt"` per riprendere un run interrotto.
Ogni esperimento salva curve e metriche in `outputs/experiments/<nome>/` e il miglior checkpoint in `checkpoints/<nome>_best.pt`.

### Passo 4 — Valutazione End-to-End ed export JSON
Esegui `notebooks/03_test_and_export.ipynb` (imposta `POSE_CKPT` sul checkpoint migliore): valuta la pipeline completa sulla validation, salva gli esempi qualitativi, genera `outputs/281116_280867.json` e ne valida lo schema con `validate_predictions`.
