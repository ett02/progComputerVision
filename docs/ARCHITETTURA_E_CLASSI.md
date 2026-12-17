# Architettura del Progetto e Guida alle Classi

Riferimento tecnico del progetto **Multi-Person 2D Pose Estimation (Top-Down 2-Stage: YOLO26 + ViTPose-Base)** dopo la semplificazione. Descrive l'organizzazione dei moduli, le **6 classi** del progetto, le funzioni di supporto, i workflow (con gli oggetti che si scambiano) e le convenzioni da non violare.

---

## Indice

1. [Visione d'insieme e struttura del repository](#1-visione-dinsieme-e-struttura-del-repository)
2. [Le 6 classi e le loro relazioni](#2-le-6-classi-e-le-loro-relazioni)
3. [Stadio 1 — `PersonDetector`](#3-stadio-1--persondetector-srcdetectorpy)
4. [Dati e augmentation — `PoseDataset`](#4-dati-e-augmentation--posedataset-srcdatasetpy)
5. [Stadio 2 — `ViTPose` e `SimpleDecoder`](#5-stadio-2--vitpose-e-simpledecoder-srcmodelspy)
6. [Loss — `JointsMSELoss`](#6-loss--jointsmseloss-srclossespy)
7. [Inferenza end-to-end — `TopDownPipeline`](#7-inferenza-end-to-end--topdownpipeline-srcpipelinepy)
8. [Moduli funzionali (senza classi)](#8-moduli-funzionali-senza-classi)
9. [Esperimenti, script, notebook e test](#9-esperimenti-script-notebook-e-test)
10. [Workflow: classi, funzioni e oggetti scambiati](#10-workflow-classi-funzioni-e-oggetti-scambiati)
11. [Convenzioni critiche e invarianti](#11-convenzioni-critiche-e-invarianti)
12. [Cosa è stato semplificato rispetto alla prima versione](#12-cosa-è-stato-semplificato-rispetto-alla-prima-versione)

---

## 1. Visione d'insieme e struttura del repository

Architettura **Top-Down a due stadi**:

1. **Stadio 1 (`YOLO26`)**: trova le persone → bounding box `[x1, y1, x2, y2]` + confidence.
2. **Ponte affine (UDP)**: ritaglia ogni persona in un crop di dimensione fissa (`256×192` o `384×288`) con una matrice affine `2×3` esattamente invertibile.
3. **Stadio 2 (`ViTPose-Base`)**: il crop attraversa la backbone `ViT-B/16` e il `SimpleDecoder` → **16 heatmap** (una per articolazione MPII).
4. **Decoding sub-pixel (`DARK`) + Flip-Test + riproiezione inversa**: dalle heatmap alle coordinate `(x, y)` sull'immagine originale.

```text
progComputerVision/
├── src/                  # libreria: le 6 classi + funzioni matematiche e di training
│   ├── constants.py      # path, matricola, ordine keypoint MPII, FLIP_PAIRS, SKELETON
│   ├── dataset.py        # load_annotations, split per vidx, PoseDataset
│   ├── transforms.py     # ponte affine UDP, augmentation geometriche, heatmap target
│   ├── models.py         # ViTPose, SimpleDecoder, build_model
│   ├── losses.py         # JointsMSELoss (MSE o OHKM)
│   ├── decoding.py       # argmax / DARK, flip-test, riproiezione inversa
│   ├── metrics.py        # IoU, Recall@0.5, PCKh@0.1
│   ├── detector.py       # PersonDetector, dataset YOLO, fine-tuning, sweep
│   ├── pipeline.py       # TopDownPipeline, export JSON, validate_predictions
│   ├── train_pose.py     # DEFAULT_CFG + EXPERIMENTS + loop di training
│   └── visualize.py      # scheletri, confronto GT/pred, curve di training
├── scripts/train_detector.py   # Stadio 1: zero-shot, fine-tuning, sweep
├── notebooks/            # 01 EDA e sanity check | 02 training e ablation | 03 test ed export
├── tests/                # pytest: affine/DARK round-trip, metriche, modello, pipeline, schema JSON
├── docs/                 # traccia ufficiale + guide
├── data/                 # dataset e split (non tracciato da git)
├── checkpoints/          # best_det.pt, <esperimento>_best.pt (non tracciato)
└── outputs/              # 281116_280867.json, esperimenti, figure, esempi qualitativi
```

I notebook non contengono logica: importano da `src/`.

---

## 2. Le 6 classi e le loro relazioni

| # | Classe | Modulo | Superclasse | Ruolo |
|---|---|---|---|---|
| 1 | `PersonDetector` | `src/detector.py` | `object` | Wrapper YOLO26 (classe `person`, NMS classica) |
| 2 | `PoseDataset` | `src/dataset.py` | `Dataset` | Campione `(crop, heatmap target, pesi, inv_hm)` con augmentation |
| 3 | `SimpleDecoder` | `src/models.py` | `nn.Module` | 2 deconvoluzioni + `Conv1×1` → 16 heatmap |
| 4 | `ViTPose` | `src/models.py` | `nn.Module` | Stadio 2 completo: backbone HF + `SimpleDecoder` |
| 5 | `JointsMSELoss` | `src/losses.py` | `nn.Module` | MSE mascherata sulla visibilità, con OHKM opzionale (`topk`) |
| 6 | `TopDownPipeline` | `src/pipeline.py` | `object` | Orchestratore: immagine → JSON `281116_280867.json` |

```mermaid
classDiagram
    class TopDownPipeline {
        +PersonDetector detector
        +ViTPose pose_model
        +from_checkpoints()
        +predict_poses(img_rgb, boxes)
        +predict_dataset(image_names, img_dir)
    }
    class PersonDetector {
        +YOLO model
        +dict kwargs
        +predict_image()
        +predict_images()
    }
    class ViTPose {
        +VitPoseBackbone backbone
        +SimpleDecoder head
        +forward(x)
    }
    class SimpleDecoder {
        +ConvTranspose2d deconv1
        +BatchNorm2d batchnorm1
        +ConvTranspose2d deconv2
        +BatchNorm2d batchnorm2
        +Conv2d conv
        +forward(x)
    }
    class PoseDataset {
        +DataFrame df
        +bool train
        +Compose photometric
        +__getitem__(idx)
    }
    class JointsMSELoss {
        +int topk
        +forward(pred, target, weight)
    }
    TopDownPipeline *-- PersonDetector : Stadio 1
    TopDownPipeline *-- ViTPose : Stadio 2
    ViTPose *-- SimpleDecoder : head
```

`PoseDataset` e `JointsMSELoss` non fanno parte della pipeline di inferenza: li usa solo `train_pose.py`.
La backbone (`VitPoseBackbone`) è la classe di Hugging Face `transformers`, non nostra.

---

## 3. Stadio 1 — `PersonDetector` (`src/detector.py`)

Incapsula `ultralytics.YOLO` limitato alla classe `person` (`classes=[0]`).

- **`__init__(weights, imgsz=960, conf=0.15, iou=0.70, use_nms=True, device=None, max_det=50)`**: carica i pesi (COCO zero-shot o fine-tuned) e salva i parametri di inferenza in `self.kwargs`.
  **`use_nms=True`** è la scelta chiave: YOLO26 ha di default una testa *end-to-end* (`one-to-one`, senza NMS) che in scene affollate riduce la Recall. In `ultralytics`, `nms=True` imposta `end2end=False` e riattiva la testa `one-to-many` + NMS classica.
- **`_run(sources, **override)`**: chiama `model.predict` e converte ogni risultato in `(boxes (M,4) xyxy float32, scores (M,))` ordinati per score decrescente (array vuoti se nessuna persona). Unico punto di conversione, usato dai due metodi pubblici.
- **`predict_image(image, conf=None, iou=None)`**: un path o un array BGR → `(boxes, scores)`.
- **`predict_images(paths, batch_size=16, conf=None, iou=None)`**: inferenza a batch → `{image_name: (boxes, scores)}`.

Funzioni nello stesso modulo:
- `prepare_yolo_dataset(df_train, df_val, out_dir)`: crea `images/{train,val}` (symlink, nessuna copia delle immagini), `labels/` normalizzate (`0 cx cy w h`) e `data.yaml`, dal **solo** split train/val (assert: mai la cartella test).
- `finetune_yolo(...)`: fine-tuning leggero (`freeze=10`, `cos_lr`, `patience=10`).
- `sweep_conf_iou(detector, df_val, ...)`: griglia `(conf, iou_nms)`; per ogni `iou` YOLO gira una volta a `min(conf_grid)` e si filtra per confidenza in memoria. Restituisce un DataFrame ordinato per Recall.

---

## 4. Dati e augmentation — `PoseDataset` (`src/dataset.py`)

`Dataset` PyTorch dello Stadio 2: **un indice = una persona** (una riga del DataFrame).

**Guardrail anti-leakage**: `assert "test" not in str(img_dir) or not train`.

- **`__init__(df, img_dir, train, input_size, heatmap_size, sigma, bbox_padding, vis0_weight, aug)`**: salva le dimensioni (`in_h, in_w`, `hm_h, hm_w`), `aspect = in_w / in_h` (0.75), `sigma` (2.0 per 64×48, 3.0 per 96×72), `padding` (1.25), `vis0_weight` (peso dei keypoint occlusi) e, solo in training, la pipeline fotometrica `albumentations` (`ColorJitter` + `CoarseDropout`).
- **`_weights(vis)`**: `vis==1 → 1.0`, `vis==0 → vis0_weight`, `vis==-1 → 0.0`.
- **`__getitem__(idx)`**:
  1. `read_rgb` → `img_rgb (H,W,3)`.
  2. `bbox_to_center_scale(bbox, 0.75, 1.25)` → `center, scale`.
  3. Solo train: con probabilità `half_body_prob` e ≥ 8 keypoint visibili, `half_body_transform` ricentra su busto o gambe; `sample_augmentation` campiona scala (±30%), rotazione (±35°) e flip.
  4. `get_affine_transform` costruisce **due matrici coerenti** (`m_in` → crop, `m_hm` → griglia heatmap) e l'inversa `inv_hm`. Tutte le trasformazioni geometriche stanno in un'unica matrice, quindi immagine e keypoint restano allineati.
  5. `warp_crop` ritaglia (padding a zero fuori bordo); `affine_points` trasforma i keypoint; con flip, `flip_joints_order` scambia i giunti sinistra/destra (`FLIP_PAIRS`).
  6. Augmentation fotometriche sul solo crop; `generate_heatmaps` produce le 16 gaussiane sub-pixel e azzera il peso dei keypoint fuori crop.
  7. Restituisce:
     ```python
     {"image": Tensor(3,H,W),            # normalizzato ImageNet
      "target": Tensor(16,Hm,Wm),        # heatmap GT
      "target_weight": Tensor(16,),      # 0 = ignorato dalla loss
      "inv_hm": Tensor(2,3),             # heatmap -> immagine originale
      "index": int}
     ```

Funzioni nello stesso modulo:
- `load_annotations(pkl)`: **unico punto** in cui i keypoint passano da 1-based (Matlab) a 0-based (`- 1.0`); i bbox restano invariati; `NaN` ⇒ `visibility = -1`.
- `make_split` / `get_split`: `GroupShuffleSplit(test_size=0.15, groups=vidx, random_state=42)` salvato in `data/splits/split_seed42.json`, con assert di intersezione vuota fra i `vidx`. Lo stesso split serve Stadio 1 e Stadio 2.
- `gt_by_image(df)`: formato `{image: [istanze]}` per `metrics.evaluate`.
- `normalize_image`, `read_rgb`, `load_test_annotations_names` (solo i nomi file di test, mai le etichette).

---

## 5. Stadio 2 — `ViTPose` e `SimpleDecoder` (`src/models.py`)

### 5.1 `SimpleDecoder(nn.Module)`
Decoder "classic" di ViTPose: porta le feature da risoluzione `1/16` a `1/4` (heatmap).

- Layer: `deconv1: ConvTranspose2d(768→256, k=4, s=2, p=1)` → `batchnorm1` → ReLU → `deconv2: ConvTranspose2d(256→256, …)` → `batchnorm2` → ReLU → `conv: Conv2d(256→16, k=1)`.
- I nomi dei parametri sono **identici a quelli di Hugging Face**, così i pesi COCO si caricano con un normale `load_state_dict`.
- Init: pesi di `deconv1/2` e `conv` con `std=0.001`, bias di `conv` a 0 (i 4 canali MPII non pre-addestrati partono quasi a zero).

### 5.2 `ViTPose(nn.Module)`
Contiene `self.backbone` (`VitPoseBackbone` di Hugging Face: patch embedding, 12 blocchi Transformer, `LayerNorm`) e `self.head` (`SimpleDecoder`).

- **`forward(x)`**: `x (B,3,H,W)` → `backbone(x).feature_maps[-1]` = token `(B,N,768)` → `reshape` in feature map `(B,768,H/16,W/16)` → `head` → heatmap `(B,16,H/4,W/4)`.

### 5.3 `build_model(input_size, pretrained, grad_checkpointing)`
- `pretrained=True`: scarica `usyd-community/vitpose-base` (ViTPose-B su COCO, decoder classico); copia backbone e decoder; dell'ultimo layer (17 canali COCO) copia i **12 canali in comune** con MPII (`MPII_FROM_COCO`: caviglie, ginocchia, anche, polsi, gomiti, spalle). I 4 canali specifici MPII (`Pelvis`, `Thorax`, `Upper neck`, `Head top`) vengono appresi dal fine-tuning.
- `input_size ≠ (256,192)`: i position embedding sono interpolati (bicubica) alla nuova griglia di patch.
- `pretrained=False`: pesi casuali (test offline).
- `grad_checkpointing=True`: ricalcola le attivazioni in backward, per stare nei 12 GB di VRAM a 384×288.

Verifica: sui 12 canali condivisi l'output coincide con il modello Hugging Face ufficiale (differenza massima `1e-7`, a 256×192 e a 384×288).

### 5.4 Dimensioni dei tensori

| Fase | `256×192` | `384×288` |
|---|---|---|
| Crop in input | `(B,3,256,192)` | `(B,3,384,288)` |
| Token dopo patch embedding (conv 16×16, padding 2) | `(B,192,768)` = 16×12 patch | `(B,432,768)` = 24×18 patch |
| Feature map 2D | `(B,768,16,12)` | `(B,768,24,18)` |
| Dopo `deconv1` | `(B,256,32,24)` | `(B,256,48,36)` |
| Dopo `deconv2` | `(B,256,64,48)` | `(B,256,96,72)` |
| Heatmap finali | `(B,16,64,48)` | `(B,16,96,72)` |

---

## 6. Loss — `JointsMSELoss` (`src/losses.py`)

Un'unica classe per le due loss del confronto sperimentale.

- **`forward(pred, target, weight)`**: calcola in `float32` $\ell_{b,j} = \tfrac12\, w_{b,j}\,\overline{(\hat H_{b,j}-H_{b,j})^2}$ (media sui pixel), matrice `(B,16)`.
  - `weight` (`target_weight`) vale 0 per i keypoint non annotati (`vis==-1`) o fuori crop: non contribuiscono al gradiente.
  - **`topk=None`** → **MSE standard**: media su tutti i giunti.
  - **`topk=K`** → **OHKM** (Online Hard Keypoints Mining): per ogni persona si mediano solo i `K` giunti con loss più alta (`torch.topk`), concentrando il gradiente su polsi, caviglie e giunti occlusi.

Nel codice: `JointsMSELoss()` per P1/P3/P4 e `JointsMSELoss(topk=8)` per P2.

---

## 7. Inferenza end-to-end — `TopDownPipeline` (`src/pipeline.py`)

- **`__init__(detector, pose_model, input_size, heatmap_size, bbox_padding, flip_test, decode_method, blur_kernel, pose_batch_size, device)`**.
- **`from_checkpoints(det_weights, pose_ckpt, ...)`** (classmethod): costruisce `PersonDetector(use_nms=True)` e, con `load_pose_checkpoint`, ricostruisce `ViTPose` leggendo `input_size`, `heatmap_size`, `bbox_padding`, `blur_kernel` dalla `config` salvata nel checkpoint.
- **`predict_poses(img_rgb, boxes)`** → `kps (M,16,2)`:
  1. per ogni box: `bbox_to_center_scale` → `get_affine_transform` → `warp_crop` → `normalize_image`; salva anche l'inversa `inv_hm`;
  2. crop impilati in mini-batch (`pose_batch_size`) → `predict_heatmaps` (bf16 + flip-test);
  3. `decode_heatmaps` (DARK) → `hm_to_original(coords, inv_hm)`;
  4. clip dentro `[0, W-1] × [0, H-1]`.
- **`predict_dataset(image_names, img_dir)`** → `{image: {"0": {bbox, scores, keypoints}, ...}}`: Stadio 1 a batch su tutte le immagini, poi `predict_poses` per immagine (con box clippati ai bordi). Immagini senza persone → `{}`, così nessuna chiave manca nel JSON.

Funzioni nello stesso modulo:
- `load_pose_checkpoint(path)` → `(model in eval, cfg)`.
- `export_submission(pipeline)` → scrive `outputs/281116_280867.json` su tutte le 4.464 immagini di test.
- `validate_predictions(preds, expected_images)` → lista di errori (vuota = schema valido): immagini presenti, chiavi `bbox/scores/keypoints`, 4 coordinate box non invertite, 16 coppie `[x, y]` finite.

---

## 8. Moduli funzionali (senza classi)

| Modulo | Funzioni principali |
|---|---|
| `constants.py` | `TRAIN_PKL`, `TEST_PKL`, `*_IMG_DIR`, `SUBMISSION_PATH`, `MATRICOLA`, `KEYPOINT_NAMES`, `FLIP_PAIRS`, `SKELETON`, `UPPER/LOWER_BODY_IDS`, `MPII_FROM_COCO`, `IMAGENET_MEAN/STD`, `flip_index()` (permutazione dei canali dopo un flip). |
| `transforms.py` | `bbox_to_center_scale`, `get_affine_transform` (UDP, `size-1`, con `flip` e `inv`), `affine_points`, `warp_crop`, `flip_joints_order`, `generate_heatmaps` (gaussiane centrate sulla posizione **float** esatta), `half_body_transform`, `sample_augmentation`. |
| `decoding.py` | `get_max_preds`, `gaussian_modulation`, `_taylor`, `decode_heatmaps(method='argmax'\|'dark')`, `hm_to_original`, `predict_heatmaps` (forward + flip-test). |
| `metrics.py` | `box_iou`, `match_boxes` (greedy one-to-one), `head_size`, `evaluate` (Recall/Precision@0.5, `pckh@0.1_hf0.6`, `pckh@0.1_hf1`, PCKh per articolazione), `detection_recall`, `summarize`. |
| `train_pose.py` | `DEFAULT_CFG`, `EXPERIMENTS`, `get_cfg`, `_lr_factor` (warmup + cosine), `evaluate_pose_oracle` (valutazione con box GT), `train(name, full_train, resume, **override)`. |
| `visualize.py` | `draw_pose`, `plot_gt_vs_pred`, `plot_training_curves`, `plot_per_joint_pckh`. |

**DARK** (`decode_heatmaps(..., 'dark')`): blur gaussiano (kernel 11) preservando il picco → $\log$ della heatmap → espansione di Taylor al 2° ordine nel massimo, $\mu = m - H^{-1}\nabla$. Su una gaussiana è esatto; l'errore di ricostruzione misurato sul train è `0.010 px` contro `4.08 px` con `argmax`.

**Flip-test** (`predict_heatmaps`): heatmap del crop + heatmap del crop specchiato (`torch.flip`) riflesse e con i canali sinistra/destra scambiati (`flip_index()`), poi la media, prima del decoding. Con la trasformazione UDP non serve alcuno shift di 1 pixel.

---

## 9. Esperimenti, script, notebook e test

**Esperimenti Stadio 2** (`EXPERIMENTS` in `src/train_pose.py`; ognuno è un piccolo override di `DEFAULT_CFG`):

| Nome | Override rispetto al default | Scopo |
|---|---|---|
| `p1_b256_mse_coco` | — | Baseline: 256×192, MSE, init COCO-pose |
| `p2_b256_ohkm_coco` | `loss_topk=8` | Confronto MSE vs OHKM |
| `p3_b256_mse_vis0_05` | `vis0_weight=0.5` | Peso dei keypoint occlusi |
| `p4_b384_mse_coco` | 384×288, heatmap 96×72, `sigma=3`, `batch_size=32`, `lr=3e-4`, `epochs=50`, `grad_checkpointing` | Alta risoluzione |

Default: `epochs=60`, `batch_size=64`, `lr=5e-4` sul decoder e `lr × 0.2` sulla backbone, `AdamW(weight_decay=0.05)`, warmup 500 iterazioni + cosine, `grad_clip=1.0`, AMP `bfloat16`. Il checkpoint migliore è scelto su `pckh@0.1_hf0.6` in validation.

**Script**: `scripts/train_detector.py --mode zeroshot|finetune|sweep|all` (costanti in cima al file).

**Notebook**: `01_eda_and_sanity_check` (split, EDA, round-trip affine+DARK) · `02_train_pipeline` (YOLO, controllo augmentation, ablation P1–P4) · `03_test_and_export` (valutazione end-to-end, esempi qualitativi, export e validazione del JSON).

**Test** (`pytest tests`): round-trip GT → affine → heatmap → DARK → inversa (errore ≈ 0 px); IoU/matching/PCKh su casi sintetici; coerenza del flip; assenza di leakage nello split; forme del modello a entrambe le risoluzioni; mascheratura MSE/OHKM; `PoseDataset` su immagini reali; pipeline con detector finto; `validate_predictions`.

---

## 10. Workflow: classi, funzioni e oggetti scambiati

Ogni nodo è `Classe.metodo` o funzione (con il file); ogni arco riporta **l'oggetto** passato, con tipo e forma.

### 10.1 Stadio 1 — YOLO26 (`scripts/train_detector.py`)

```mermaid
flowchart TD
    subgraph INIT["1. Annotazioni e split"]
        PKL["data/train.pkl"] -->|"load_annotations() [dataset.py]"| DF["df: DataFrame (kp 0-based, bbox 0-based, vis -1 su NaN)"]
        DF -->|"get_split() [dataset.py]"| SPLIT["df_train (11728 ist.) + df_val (2085 ist.)"]
        SPLIT -->|"groupby(image_name)"| GTVAL["gt_val: dict[img, ndarray(N,4)] + val_paths"]
    end

    subgraph ZS["2. Zero-shot (nms=True vs nms=False)"]
        GTVAL -->|"per yolo26m/l x nms"| DETZS["PersonDetector(weights, use_nms)"]
        DETZS -->|"predict_images(val_paths)"| ZSPRED["dict[img, (boxes M x 4, scores M)]"]
        ZSPRED -->|"detection_recall() [metrics.py]"| ZSOUT["outputs/detector/zeroshot_summary.json"]
    end

    subgraph FT["3. Fine-tuning leggero"]
        SPLIT -->|"prepare_yolo_dataset() [detector.py]"| YDATA["data/yolo_mpii/ (symlink + label .txt + data.yaml)"]
        YDATA -->|"finetune_yolo(freeze=10, cos_lr) [detector.py]"| FTW["checkpoints/best_det.pt"]
    end

    subgraph SW["4. Sweep conf / iou"]
        FTW --> DETFT["PersonDetector(best_det.pt, use_nms=True)"]
        DETFT -->|"sweep_conf_iou(df_val) [detector.py]"| SWCSV["outputs/detector/sweep_conf_iou.csv"]
    end
```

### 10.2 Stadio 2 — training e validazione (`src/train_pose.py`)

```mermaid
flowchart TD
    subgraph DATA["1. PoseDataset.__getitem__ [dataset.py]"]
        ROW["riga df: image_name, bbox, keypoints (16,2), visibility (16,)"] -->|"read_rgb()"| IMG["img_rgb: ndarray (H,W,3) uint8"]
        ROW -->|"bbox_to_center_scale(0.75, 1.25) [transforms.py]"| CS["center (2,), scale (2,)"]
        CS -->|"solo train: half_body_transform() + sample_augmentation()"| CSA["center', scale', rot, flip"]
        CSA -->|"get_affine_transform() UDP"| MATS["m_in, m_hm, inv_hm: (2,3)"]
        IMG -->|"warp_crop(m_in)"| CROP["crop (in_h, in_w, 3)"]
        CROP -->|"solo train: albumentations; normalize_image()"| T_IMG["image: Tensor (3,in_h,in_w)"]
        ROW -->|"affine_points(keypoints, m_hm) (+ flip_joints_order)"| JHM["joints_hm (16,2) float"]
        JHM -->|"_weights(vis) + generate_heatmaps(sigma) [transforms.py]"| T_HM["target (16,Hm,Wm) + target_weight (16,)"]
    end

    subgraph BATCH["2. DataLoader"]
        T_IMG --> DL["batch: image (B,3,H,W), target (B,16,Hm,Wm), target_weight (B,16), inv_hm (B,2,3)"]
        T_HM --> DL
        MATS --> DL
    end

    subgraph MODEL["3. Forward (ViTPose [models.py], AMP bf16)"]
        BM["build_model(input_size) -> pesi COCO-pose da Hugging Face"] -.->|"inizializza"| BB
        DL -->|"image"| BB["ViTPose.backbone: VitPoseBackbone"]
        BB -->|"token (B,N,768) -> reshape"| FMAP["feature map (B,768,H/16,W/16)"]
        FMAP -->|"ViTPose.head: SimpleDecoder"| PRED["pred: Tensor (B,16,H/4,W/4)"]
    end

    subgraph OPT["4. Loss e ottimizzazione"]
        PRED --> LOSS["JointsMSELoss(topk) [losses.py]"]
        DL -->|"target, target_weight"| LOSS
        LOSS -->|"loss scalare"| BW["backward + clip_grad_norm_"]
        BW -->|"_lr_factor(): warmup + cosine"| STEP["AdamW (2 gruppi: backbone lr x 0.2, head lr) -> last.pt"]
    end

    subgraph EVAL["5. Validazione oracle (evaluate_pose_oracle)"]
        STEP -->|"ogni eval_every epoche"| TTA["predict_heatmaps(flip_test=True) [decoding.py]"]
        TTA -->|"hm (B,16,Hm,Wm)"| CHM["decode_heatmaps('dark') -> coords_hm (B,16,2)"]
        CHM -->|"hm_to_original(coords_hm, inv_hm)"| CORIG["preds_by_img: coordinate 0-based originali"]
        CORIG -->|"evaluate(gt_by_image(df_val), preds) [metrics.py]"| MET["pckh@0.1_hf0.6, pckh@0.1_hf1, per_joint"]
        MET -->|"se hf0.6 migliora"| SAVE["checkpoints/<exp>_best.pt + metrics_best.json + history.csv"]
    end
```

### 10.3 Inferenza end-to-end ed export (`notebooks/03_test_and_export.ipynb`)

```mermaid
flowchart TD
    subgraph LOAD["1. TopDownPipeline.from_checkpoints [pipeline.py]"]
        CK["checkpoints/best_det.pt + <exp>_best.pt"] --> PIPE["TopDownPipeline"]
        PIPE --> S1["self.detector: PersonDetector(use_nms=True)"]
        PIPE -->|"load_pose_checkpoint()"| S2["self.pose_model: ViTPose (eval)"]
    end

    subgraph STAGE1["2. predict_dataset - Stadio 1"]
        NAMES["load_test_annotations_names() -> 4464 nomi"] --> S1RUN["PersonDetector.predict_images(paths, batch=16)"]
        S1RUN --> DETS["dets: dict[img, (boxes M x 4, scores M)]"]
    end

    subgraph STAGE2["3. predict_poses - Stadio 2"]
        DETS -->|"read_rgb(); clip dei box ai bordi"| BOXES["img_rgb (H,W,3) + boxes (M,4)"]
        BOXES -->|"per box: bbox_to_center_scale + get_affine_transform + warp_crop + normalize_image"| CROPB["crop (M,3,H,W) + inv_mats (M,2,3)"]
        CROPB -->|"predict_heatmaps(flip_test=True) [decoding.py]"| HMB["hm (M,16,Hm,Wm)"]
        HMB -->|"decode_heatmaps('dark')"| CHM["coords_hm (M,16,2)"]
        CHM -->|"hm_to_original(coords_hm, inv_mats) + clip"| KPS["kps (M,16,2) 0-based, immagine originale"]
    end

    subgraph OUT["4. Export, validazione, visualizzazione"]
        KPS -->|"dict {img: {'0': {bbox, scores, keypoints}}}"| EXP["export_submission() -> outputs/281116_280867.json"]
        EXP -->|"validate_predictions(preds, expected_imgs)"| CHK["schema valido: 4464 immagini, 16 kp finiti, box validi"]
        KPS -->|"su validation: evaluate(gt_val, val_preds)"| E2E["Recall@0.5 e PCKh@0.1 end-to-end"]
        E2E -->|"plot_gt_vs_pred() + draw_pose() [visualize.py]"| QUAL["outputs/qualitative/ (6 migliori + 6 peggiori)"]
    end
```

### 10.4 Ciclo di vita degli oggetti

| Oggetto | Creato da | Usato da | Trasformazione |
|---|---|---|---|
| `df` | `load_annotations()` | `get_split`, `PoseDataset`, `prepare_yolo_dataset`, `gt_by_image` | keypoint 1-based → 0-based (`-1.0`); `NaN` ⇒ `visibility=-1`; `bbox` invariati |
| `split` (JSON) | `make_split()` / `get_split()` | Stadio 1 e Stadio 2 | `df` → `df_train` (1.603 video) + `df_val` (284 video), 0 `vidx` in comune |
| `img_rgb` | `read_rgb()` | `warp_crop`, `draw_pose` (e BGR a YOLO) | `uint8 (H,W,3)` → crop `(in_h,in_w,3)` → `Tensor float32 (3,in_h,in_w)` normalizzato ImageNet |
| `boxes, scores` | `PersonDetector.predict_images` | `bbox_to_center_scale`, `match_boxes` | `ndarray (M,4)` xyxy ordinati per score → clip ai bordi → `(center, scale)` con aspect 0.75 e ×1.25 |
| `m_in, m_hm, inv_hm` | `get_affine_transform()` | `warp_crop`, `affine_points`, `hm_to_original` | matrici `(2,3)` UDP: immagine ↔ crop e immagine ↔ heatmap; `inv_hm` è l'inversa esatta di `m_hm` |
| `target, target_weight` | `generate_heatmaps()` | `JointsMSELoss` | `joints_hm (16,2)` float + `vis` → heatmap `(16,Hm,Wm)` + pesi `(16,)` (0 per `vis=-1` o fuori crop) |
| `pred` / `hm` | `ViTPose.forward` / `predict_heatmaps` | `JointsMSELoss`, `decode_heatmaps` | `(B,16,Hm,Wm)` bf16 → float32 → media col flip (canali scambiati con `flip_index()`) → DARK |
| `coords_hm` → `kps` | `decode_heatmaps` → `hm_to_original` | `evaluate`, `export_submission` | coordinate sub-pixel nella heatmap → coordinate 0-based sull'immagine originale → `list[list[float]]` nel JSON |
| checkpoint `.pt` | `train()` / `finetune_yolo()` | `load_pose_checkpoint`, `from_checkpoints`, `resume` | `{model, config, epoch, best_score}`; `last.pt` include anche `optimizer` |

---

## 11. Convenzioni critiche e invarianti

1. **Coordinate**: i keypoint dei `.pkl` sono 1-based (Matlab) e vengono convertiti **una sola volta** in `load_annotations`. I `bbox` sono già 0-based e non si toccano. Il JSON è 0-based sull'immagine originale.
2. **Allineamento UDP (`size - 1`)**: `get_affine_transform` e il flip orizzontale (`x → W-1-x`) usano coordinate allineate ai centri dei pixel: nessun bias di 0.5 px e flip-test senza shift empirico.
3. **Ordine dei 16 keypoint MPII**: definito solo in `constants.py`; `FLIP_PAIRS` garantisce la simmetria in augmentation e flip-test.
4. **Visibilità**: `NaN` ⇒ `vis=-1` ⇒ peso 0 in loss e in PCKh; `vis=0` ha peso `vis0_weight` (1.0 o 0.5).
5. **Anti-leakage**: lo split per `vidx` è unico per i due stadi; `test.pkl` e `data/dataset/test/` non entrano mai in training, tuning o EDA (guardrail in `PoseDataset` e `prepare_yolo_dataset`).

---

## 12. Cosa è stato semplificato rispetto alla prima versione

| | Prima | Ora |
|---|---|---|
| Classi | 14 | 6 |
| File in `src/` | 13 | 11 |
| Script | 5 | 1 (`train_detector.py`) |
| File YAML | 6 | 0 (config in `train_pose.py`) |
| Righe (`src/` + `scripts/`) | ~2.500 | ~1.535 |

Eliminato o accorpato:
- **`models.py`**: le 6 classi del ViT scritte a mano (`PatchEmbed`, `Attention`, `Mlp`, `DropPath`, `Block`, `ViT`) e il remapping dei pesi sono sostituiti da `VitPoseBackbone` di Hugging Face. Resta nostro il `SimpleDecoder`.
- **`losses.py`**: `JointsOHKMMSELoss` e `CombinedLoss` → un solo parametro `topk` di `JointsMSELoss`.
- **Calibrazione dei box** e **pseudo-label COCO**: nessun guadagno misurato (Recall `0.9981` prima e dopo la calibrazione) e il fine-tuning parte già da Recall zero-shot `0.996`.
- **LLRD a 14 gruppi** → 2 gruppi di learning rate (backbone × 0.2, decoder).
- **Config YAML, `src/config.py`, `src/targets.py`** (accorpato in `transforms.py`), 4 script, decoding `quarter`, metriche `matched`/`jointlevel`.
- **Esperimento P5 (init MAE)**: rimosso insieme a `load_mae_timm`.

Differenze che possono influire sui risultati, da ricontrollare con un nuovo training:
- **Checkpoint vecchi incompatibili**: i `.pt` di ViTPose salvati con la versione precedente hanno nomi dei layer diversi e non si caricano più (vanno riaddestrati; `best_det.pt` di YOLO non è toccato).
- **Niente stochastic depth**: la backbone di Hugging Face non applica `DropPath`, mentre prima si usava `drop_path=0.3`.
- **Ottimizzatore**: 2 gruppi di lr (backbone `lr×0.2`, `weight_decay=0.05` su tutti i parametri) al posto del Layer-Wise LR Decay (`0.75`, `weight_decay=0.1`).
