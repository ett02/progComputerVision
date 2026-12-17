# Multi-Person 2D Pose Estimation (Top-Down: YOLO26 + ViTPose-Base)

Pipeline **Top-Down a 2 stadi** essenziale e autoesplicativa (3 sole classi in `src/`, senza `mmpose`/`mmcv`), ottimizzata per GPU NVIDIA RTX 5070 Ti (`sm_120`, CUDA 12.8+, `bfloat16`).

- **Stadio 1 (Person Detector):** YOLO26 (`ultralytics`, classe `person`, `nms=True`).
- **Ponte Stadio 1 → 2:** ritaglio affine unbiased (**UDP**) con `+25%` di margine, proporzioni preservate e riproiezione inversa esatta.
- **Stadio 2 (Pose Estimator):** `VitPoseForPoseEstimation` di Hugging Face (`usyd-community/vitpose-base`, adattato da 17 giunti COCO a 16 MPII), decoding sub-pixel **DARK** e **Flip-Test**.
- **Metriche ufficiali:** `Recall@0.5` (sbarramento ≥ 0.80, target > 0.92) e `PCKh@0.1` (`0.6 · diag(head_bbox)`, Baseline-1 = 0.34, Baseline-2 = 0.38).
- **Deliverable JSON:** `outputs/281116_280867.json`.

---

## 1. Setup dell'ambiente

Assicurati che `data/` contenga `train.pkl`, `test.pkl` e `dataset/{train,test}/*.jpg`, poi esegui:

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest tests -v
```

---

## 2. Flusso operativo (via Notebook o CLI)

### Notebook (consigliato — esegui in ordine `01 → 02 → 03`)
1. **`notebooks/01_eda_and_sanity_check.ipynb`** — split anti-leakage per `vidx`, statistiche EDA e sanity check Affine UDP + DARK.
2. **`notebooks/02_train_pipeline.ipynb`** — Stadio 1 (`YOLO26`), controllo Data Augmentation, training Stadio 2 (`P1` 256×192 e `P4` 384×288) e grafici.
3. **`notebooks/03_test_and_export.ipynb`** — valutazione End-to-End sulla validation, analisi qualitativa (6 migliori + 6 peggiori) ed export validato di `outputs/281116_280867.json`.

### Equivalente da terminale (opzionale)
```bash
# Stadio 1: zero-shot, fine-tuning YOLO26 e sweep (conf, iou)
.venv/bin/python -m src.detector --mode all

# Stadio 2: P1 (baseline 256x192) e P4 (alta risoluzione 384x288)
.venv/bin/python -m src.train_pose p1_b256_mse_coco
.venv/bin/python -m src.train_pose p4_b384_mse_coco
```

Per i dettagli su classi, moduli e workflow consulta `docs/ARCHITETTURA_E_CLASSI.md`.
