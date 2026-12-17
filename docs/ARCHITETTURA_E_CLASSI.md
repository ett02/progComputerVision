# Architettura del Progetto e Guida alle Classi

Guida tecnica di riferimento del progetto **Multi-Person 2D Pose Estimation (Top-Down 2-Stage: YOLO26 + ViTPose-Base)** su dataset MPII (matricola `281116_280867`).

---

## 1. Struttura del repository (10 moduli in `src/`, 3 classi nostre)

```text
Foto RGB (H×W)
   │
   ▼
[STADIO 1: PersonDetector (YOLO26m, class=0, nms=True)]  ──► Bounding box [x1, y1, x2, y2] + scores
   │
   ▼
[PONTE AFFINE UDP (crop_person, +25%, aspect 0.75)]      ──► Ritaglio fisso (256×192 o 384×288) + inv_hm
   │
   ▼
[STADIO 2: VitPoseForPoseEstimation (HF, 16 MPII)]       ──► 16 heatmap 2D (64×48 o 96×72) + Flip-Test
   │
   ▼
[DECODING DARK + RIPROIEZIONE INVERSA]                   ──► 16 keypoint (x, y) 0-based -> 281116_280867.json
```

```text
progComputerVision/
├── src/                        # Libreria core: 10 moduli, 3 classi nostre
│   ├── constants.py            # Path, matricola, 16 keypoint MPII, FLIP_PAIRS, SKELETON, MPII_FROM_COCO
│   ├── dataset.py              # load_annotations (1->0-based), get_split (vidx), PoseDataset
│   ├── transforms.py           # Ponte affine UDP, crop_person, generate_heatmaps, augmentation geometriche
│   ├── models.py               # build_model(): VitPoseForPoseEstimation (HF) adattato a 16 giunti MPII
│   ├── decoding.py             # get_max_preds, DARK, Flip-Test (predict_heatmaps), hm_to_original
│   ├── metrics.py              # box_iou, match_boxes, detection_recall, head_size, evaluate (PCKh@0.1)
│   ├── detector.py             # PersonDetector, prepare_yolo_dataset, finetune_yolo, sweep_conf_iou, run_detector_stage
│   ├── train_pose.py           # DEFAULT_CFG, EXPERIMENTS (P1, P4), pose_mse_loss, evaluate_pose_oracle, train()
│   ├── pipeline.py             # TopDownPipeline, load_pose_checkpoint, export_submission, validate_predictions
│   └── visualize.py            # draw_pose, plot_gt_vs_pred, plot_yolo_sweep, plot_training_curves, plot_per_joint_pckh
├── notebooks/
│   ├── 01_eda_and_sanity_check.ipynb   # EDA, split vidx, sanity check affine + DARK
│   ├── 02_train_pipeline.ipynb         # Stadio 1 YOLO26, Data Augmentation, Stadio 2 P1/P4 e grafici
│   └── 03_test_and_export.ipynb        # Valutazione end-to-end, analisi qualitativa, export e validazione JSON
├── tests/                      # 17 test pytest (affine/DARK, metriche, modelli, pipeline, schema JSON)
└── docs/                       # tracciaprogetto2026.pdf, ARCHITETTURA_E_CLASSI.md
```

---

## 2. Le 3 classi del progetto

| # | Classe | Modulo | Superclasse | Ruolo |
|---|---|---|---|---|
| 1 | `PersonDetector` | `src/detector.py` | `object` | Wrapper di `ultralytics.YOLO` limitato alla classe `person` (`0`) con `nms=True` |
| 2 | `PoseDataset` | `src/dataset.py` | `torch.utils.data.Dataset` | Un campione = una persona: crop affine UDP + augmentation + 16 heatmap GT |
| 3 | `TopDownPipeline` | `src/pipeline.py` | `object` | Collega Stadio 1, `crop_person`, Stadio 2 (`VitPoseForPoseEstimation`), Flip-Test e DARK fino al JSON |

```mermaid
classDiagram
    class TopDownPipeline {
        +PersonDetector detector
        +VitPoseForPoseEstimation pose_model
        +tuple input_size
        +tuple heatmap_size
        +bool flip_test
        +str decode_method
        +from_checkpoints(det_weights, pose_ckpt, ...)
        +predict_poses(img_rgb, boxes)
        +predict_dataset(image_names, img_dir, ...)
    }

    class PersonDetector {
        +YOLO model
        +dict kwargs
        +_run(sources, **override)
        +predict_images(image_paths, batch_size, ...)
    }

    class PoseDataset {
        +DataFrame df
        +bool train
        +Compose photometric
        +__len__()
        +__getitem__(idx)
    }

    TopDownPipeline *-- PersonDetector : Stadio 1
    TopDownPipeline *-- VitPoseForPoseEstimation : Stadio 2 (Hugging Face)
```

Il modello dello Stadio 2 (`VitPoseForPoseEstimation`) è importato direttamente da `transformers` (con `use_simple_decoder=False`, cioè il decoder classico `2× ConvTranspose2d + BatchNorm + ReLU + Conv 1×1`), evitando codice Transformer/decoder duplicato. La funzione di loss `pose_mse_loss` è una semplice funzione di 4 righe in `src/train_pose.py`.

---

## 3. Dettaglio dei moduli

### 3.1 Stadio 1 — `src/detector.py`
- **`PersonDetector`:** usa `classes=[0]` (`person`) e `nms=True` (testa one-to-many + NMS classica per massimizzare `Recall@0.5` anche con persone sovrapposte). `predict_images(...)` lavora a batch su GPU.
- **`prepare_yolo_dataset`:** crea `data/yolo_mpii/` usando symlink alle immagini di train/val e label `0 cx cy w h` normalizzate.
- **`finetune_yolo`:** fine-tuning 25 epoche (`freeze=10`, `cos_lr=True`, `patience=10`, `imgsz=960`).
- **`sweep_conf_iou`:** valuta `18` coppie `(conf, iou_nms)` eseguendo YOLO solo 3 volte (una per `iou_nms`) e filtrando in RAM.
- **`run_detector_stage(mode="all")`:** eseguibile sia dal notebook 02 sia da CLI (`python -m src.detector --mode all`).

### 3.2 Ponte Affine UDP e Dati — `src/transforms.py` e `src/dataset.py`
- **`load_annotations`:** sottrae `1.0` ai soli `keypoints` (1-based Matlab → 0-based), lascia invariati i `bbox`, forza `visibility = -1` sui `NaN`.
- **`get_split`:** carica o crea `data/splits/split_seed42.json` via `GroupShuffleSplit` su `vidx` (85/15, 0 video condivisi).
- **`bbox_to_center_scale` + `get_affine_transform` + `crop_person`:** ritaglio affine **UDP** (`W-1`, `H-1`, aspect `0.75`, padding `+25%`), condiviso in modo identico da `PoseDataset` e `TopDownPipeline`.
- **`generate_heatmaps`:** genera 16 gaussiane 2D centrate su coordinate **float non arrotondate** (fondamentale per DARK).
- **`PoseDataset`:** applica in training `half_body_transform` (30%), `sample_augmentation` (scala `±30%`, rotazione `±35°`, flip `50%` + `flip_joints_order`), `ColorJitter` (50%) e `CoarseDropout` (30%).

### 3.3 Modello, Training e Decoding — `src/models.py`, `src/train_pose.py`, `src/decoding.py`
- **`build_model(input_size, pretrained=True, grad_checkpointing=False)`:** carica `usyd-community/vitpose-base`, interpola bicubicamente i position embedding se `input_size != (256, 192)`, imposta i 16 nomi MPII su `id2label`/`label2id` e copia i 12 canali condivisi COCO→MPII nell'ultimo layer `head.conv`.
- **`EXPERIMENTS` (2 profili):**
  - `p1_b256_mse_coco`: `256×192` → heatmap `64×48`, `sigma=2.0`, `batch=64`, `lr=5e-4`, `60` epoche.
  - `p4_b384_mse_coco`: `384×288` → heatmap `96×72`, `sigma=3.0`, `batch=32`, `lr=3e-4`, `50` epoche, `grad_checkpointing=True`.
- **`pose_mse_loss`:** `0.5 * MSE` per keypoint in `float32`, azzerata dove `weight == 0` (`vis == -1` o fuori ritaglio).
- **`train(name)`:** `AMP bfloat16`, `AdamW` (backbone `0.2 × lr`, head `1.0 × lr`), warmup lineare (500 step) + Cosine Annealing, valutazione ogni 2 epoche con `evaluate_pose_oracle` (Flip-Test + DARK), checkpoint automatico del miglior `pckh@0.1`.
- **`predict_heatmaps` + `decode_heatmaps("dark")` + `hm_to_original`:** Flip-Test senza shift (grazie a UDP), modulazione gaussiana + logaritmo + sviluppo di Taylor al 2° ordine (`mu = m - H^{-1} grad`) e riproiezione esatta con `inv_hm`.

### 3.4 Metriche, Pipeline e Visualizzazione — `src/metrics.py`, `src/pipeline.py`, `src/visualize.py`
- **`evaluate`:** matching greedy one-to-one a `IoU ≥ 0.5`, restituisce `recall@0.5`, `precision@0.5`, **`pckh@0.1`** (standard MPII `d_head = 0.6 · diag`, strict: GT mancate valgono `0`) e `per_joint` (16 articolazioni).
- **`TopDownPipeline` + `export_submission` + `validate_predictions`:** inferenza completa su validation o sulle 4.464 immagini di test e controllo rigoroso dello schema di `outputs/281116_280867.json`.
- **`visualize.py`:** `draw_pose`, `plot_gt_vs_pred`, `plot_yolo_sweep`, `plot_training_curves`, `plot_per_joint_pckh`.

---

## 4. Invarianti da non violare mai
1. **Coordinate 0-based:** i `keypoints` di `train.pkl` (1-based) vengono decrementati di `1.0` una sola volta in `load_annotations()`; i `bbox` sono già 0-based; il JSON finale è 0-based sull'immagine originale.
2. **UDP (`size - 1`):** mantiene allineati crop, heatmap e flip senza shift artificiale.
3. **Ordine dei 16 keypoint MPII:** definito una sola volta in `src/constants.py`.
4. **Zero leakage:** `test.pkl` e `data/dataset/test/` non entrano mai in training o split; train/val sono separati per `vidx`.
