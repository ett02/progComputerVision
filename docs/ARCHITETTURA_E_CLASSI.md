# Architettura del Progetto e Guida Completa alle Classi

Guida tecnica di riferimento del progetto **Multi-Person 2D Pose Estimation (Top-Down 2-Stage: YOLO26 + ViTPose-Base)** su dataset MPII (matricola `281116_280867`).

Copre l'intera architettura attuale del repository: struttura delle cartelle, obiettivi e metriche ufficiali, **tutte le 6 classi** definite in `src/` (firme esatte, attributi, metodi, scelte progettuali e casi limite), tutti i **moduli funzionali**, i **workflow completi** con i diagrammi degli oggetti scambiati, i notebook, i comandi operativi e i test automatici.

---

## Indice

1. [Panoramica, obiettivi ufficiali e struttura del repository](#1-panoramica-obiettivi-ufficiali-e-struttura-del-repository)
2. [Mappa delle 6 classi e diagramma UML](#2-mappa-delle-6-classi-e-diagramma-uml)
3. [Stadio 1 — Person Detector (`src/detector.py`)](#3-stadio-1--person-detector-srcdetectorpy)
4. [Pipeline Dati e Augmentation (`src/dataset.py`)](#4-pipeline-dati-e-augmentation-srcdatasetpy)
5. [Stadio 2 — ViTPose-Base (`src/models.py`)](#5-stadio-2--vitpose-base-srcmodelspy)
6. [Funzione di Loss (`src/losses.py`)](#6-funzione-di-loss-srclossespy)
7. [Pipeline End-to-End ed Export JSON (`src/pipeline.py`)](#7-pipeline-end-to-end-ed-export-json-srcpipelinepy)
8. [Moduli funzionali e matematica della pipeline](#8-moduli-funzionali-e-matematica-della-pipeline)
   - [8.1 Costanti e convenzioni (`src/constants.py`)](#81-costanti-e-convenzioni-srcconstantspy)
   - [8.2 Ponte affine UDP e heatmap target (`src/transforms.py`)](#82-ponte-affine-udp-e-heatmap-target-srctransformspy)
   - [8.3 Decoding sub-pixel DARK e Flip-Test (`src/decoding.py`)](#83-decoding-sub-pixel-dark-e-flip-test-srcdecodingpy)
   - [8.4 Metriche ufficiali (`src/metrics.py`)](#84-metriche-ufficiali-srcmetricspy)
   - [8.5 Configurazione esperimenti e training loop (`src/train_pose.py`)](#85-configurazione-esperimenti-e-training-loop-srctrain_posepy)
   - [8.6 Visualizzazione e grafici (`src/visualize.py`)](#86-visualizzazione-e-grafici-srcvisualizepy)
9. [Guida operativa: Notebook, CLI, Dipendenze e Test](#9-guida-operativa-notebook-cli-dipendenze-e-test)
10. [Grafi dei Workflow: classi, funzioni e oggetti scambiati](#10-grafi-dei-workflow-classi-funzioni-e-oggetti-scambiati)
    - [10.1 Workflow 1 — Stadio 1 YOLO26](#101-workflow-1--stadio-1-yolo26-scriptstrain_detectorpy)
    - [10.2 Workflow 2 — Stadio 2 Training e Validazione ViTPose](#102-workflow-2--stadio-2-training-e-validazione-vitpose-srctrain_posepy)
    - [10.3 Workflow 3 — Inferenza End-to-End, Export e Validazione JSON](#103-workflow-3--inferenza-end-to-end-export-e-validazione-json)
    - [10.4 Tabella del ciclo di vita degli oggetti](#104-tabella-del-ciclo-di-vita-degli-oggetti)
11. [Invarianti critici e risultati di riferimento verificati](#11-invarianti-critici-e-risultati-di-riferimento-verificati)

---

## 1. Panoramica, obiettivi ufficiali e struttura del repository

Il sistema risolve la **stima della posa 2D multi-persona** su immagini RGB con una pipeline **Top-Down a 2 stadi** senza dipendenze da `mmpose`/`mmcv`, ottimizzata per GPU NVIDIA RTX 5070 Ti (Blackwell `sm_120`, CUDA 12.8+, `bfloat16`):

```text
Immagine RGB (H×W)
   │
   ▼
[STADIO 1: PersonDetector (YOLO26, class=0, nms=True)]  ──► Bounding box [x1, y1, x2, y2] + scores
   │
   ▼
[PONTE AFFINE UDP (+25% padding, aspect 0.75)]          ──► Crop fissi (256×192 o 384×288) + inv_hm
   │
   ▼
[STADIO 2: ViTPose (VitPoseBackbone + SimpleDecoder)]   ──► 16 heatmap 2D (64×48 o 96×72) + Flip-Test
   │
   ▼
[DECODING DARK + RIPROIEZIONE INVERSA]                  ──► 16 keypoint (x, y) 0-based -> 281116_280867.json
```

### Requisiti ufficiali (dalla traccia `docs/tracciaprogetto2026.pdf`)

| Fase | Metrica | Soglia traccia | Obiettivo di progetto |
|---|---|---|---|
| **Fase 1 (Sbarramento)** | `Recall@0.5` sui bbox (`IoU ≥ 0.5`) | `≥ 0.80` | `> 0.92` *(raggiunto: `0.996` zero-shot, `0.998` fine-tuned)* |
| **Fase 2 (Valutazione)** | `PCKh@0.1` (`d_head = 0.6 · diag(head_bbox)`) | Baseline-1 `0.34` · Baseline-2 (bonus) `0.38` | `> 0.45` |
| **Deliverable JSON** | `outputs/281116_280867.json` | 4.464 immagini di test, coordinate **0-based** | Validato automaticamente con `validate_predictions` |

### Struttura del repository (~1.538 righe tra `src/` e `scripts/`)

```text
progComputerVision/
├── src/                        # Libreria core: 11 moduli, 6 classi
│   ├── constants.py            # (54 righe)  Path, matricola, 16 keypoint MPII, FLIP_PAIRS, SKELETON, MPII_FROM_COCO
│   ├── dataset.py              # (186 righe) load_annotations (1->0-based), split per vidx, PoseDataset
│   ├── transforms.py           # (156 righe) Ponte affine UDP, augmentation geometriche, generate_heatmaps
│   ├── models.py               # (116 righe) SimpleDecoder, ViTPose, build_model (backbone HF COCO-pose)
│   ├── losses.py               # (26 righe)  JointsMSELoss (MSE standard o OHKM via parametro topk)
│   ├── decoding.py             # (115 righe) get_max_preds, DARK, Flip-Test (predict_heatmaps), hm_to_original
│   ├── metrics.py              # (123 righe) box_iou, match_boxes, detection_recall, head_size, evaluate (PCKh@0.1)
│   ├── detector.py             # (141 righe) PersonDetector, prepare_yolo_dataset, finetune_yolo, sweep_conf_iou
│   ├── pipeline.py             # (166 righe) TopDownPipeline, load_pose_checkpoint, export_submission, validate_predictions
│   ├── train_pose.py           # (210 righe) DEFAULT_CFG, EXPERIMENTS (P1–P4), evaluate_pose_oracle, train()
│   └── visualize.py            # (156 righe) draw_pose, plot_gt_vs_pred, plot_training_curves, plot_per_joint_pckh
├── scripts/
│   └── train_detector.py       # (88 righe)  CLI Stadio 1: --mode zeroshot | finetune | sweep | all
├── notebooks/                  # Notebook "sottili" che importano tutta la logica da src/
│   ├── 01_eda_and_sanity_check.ipynb   # Split vidx, EDA dataset e sanity check round-trip affine + DARK
│   ├── 02_train_pipeline.ipynb         # Stadio 1 YOLO26, visualizzazione augmentation, ablation P1–P4 e grafici
│   └── 03_test_and_export.ipynb        # Valutazione end-to-end su val, esempi qualitativi, export e validazione JSON
├── tests/                      # 17 test pytest (affine/DARK, metriche, modelli, loss, pipeline, schema JSON)
├── docs/                       # tracciaprogetto2026.pdf, ARCHITETTURA_E_CLASSI.md, GUIDA_NOTEBOOK_02.md
├── requirements.txt            # Dipendenze Python (PyTorch cu128 installato prima per Blackwell sm_120)
├── data/                       # train.pkl, test.pkl, dataset/{train,test}/*.jpg, splits/  [non tracciato]
├── checkpoints/                # best_det.pt, <esperimento>_best.pt                      [non tracciato]
└── outputs/                    # 281116_280867.json, detector/, experiments/, figures/, qualitative/
```

---

## 2. Mappa delle 6 classi e diagramma UML

Tutto il progetto si regge su **6 sole classi**, ciascuna con una responsabilità netta:

| # | Classe | Modulo | Superclasse | Fase | Ruolo |
|---|---|---|---|---|---|
| 1 | `PersonDetector` | `src/detector.py` | `object` | Stadio 1 (val / inferenza) | Wrapper YOLO26 ristretto alla classe `person` (`0`) con NMS classica |
| 2 | `PoseDataset` | `src/dataset.py` | `torch.utils.data.Dataset` | Training / Val Stadio 2 | Un campione = una persona: crop affine UDP + augmentation + 16 heatmap GT |
| 3 | `SimpleDecoder` | `src/models.py` | `nn.Module` | Stadio 2 | Decoder deconvoluzionale (`1/16 → 1/4`) che produce le 16 heatmap MPII |
| 4 | `ViTPose` | `src/models.py` | `nn.Module` | Stadio 2 | Modello completo: `VitPoseBackbone` (HF) + `SimpleDecoder` |
| 5 | `JointsMSELoss` | `src/losses.py` | `nn.Module` | Training Stadio 2 | Loss MSE mascherata sulla visibilità, con OHKM attivabile via `topk` |
| 6 | `TopDownPipeline` | `src/pipeline.py` | `object` | Inferenza End-to-End | Collega Stadio 1, ponte affine, Stadio 2, Flip-Test e DARK fino al JSON |

```mermaid
classDiagram
    class TopDownPipeline {
        +PersonDetector detector
        +ViTPose pose_model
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
        +predict_image(image, conf, iou)
        +predict_images(image_paths, batch_size, ...)
    }

    class ViTPose {
        +VitPoseBackbone backbone
        +SimpleDecoder head
        +int patch_size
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
        +__len__()
        +_weights(vis)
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

- `PoseDataset` e `JointsMSELoss` intervengono solo in `src/train_pose.py` (training e validazione oracle).
- La backbone interna di `ViTPose` è `transformers.VitPoseBackbone` (ViT-B/16 di Hugging Face), così non duplichiamo codice Transformer boilerplate pur mantenendo `SimpleDecoder` e tutta la logica di training/decoding in PyTorch puro.

---

## 3. Stadio 1 — Person Detector (`src/detector.py`)

### Classe `PersonDetector`

Wrapper attorno a `ultralytics.YOLO` specializzato per il rilevamento della sola classe `person` (`classes=[0]`).

- **Firma costruttore:**
  ```python
  PersonDetector(
      weights="yolo26m.pt", imgsz=960, conf=0.15, iou=0.70,
      use_nms=True, device=None, max_det=50,
  )
  ```
- **Attributi:**
  - `self.model`: istanza `ultralytics.YOLO` caricata dai pesi indicati (COCO pre-addestrati o `checkpoints/best_det.pt`).
  - `self.kwargs`: dizionario dei parametri passati a `model.predict(...)` (`classes=[0]`, `imgsz`, `conf`, `iou`, `nms=use_nms`, `max_det`, `verbose=False`, più `device` se specificato).
- **Scelta progettuale critica (`use_nms=True`):**
  YOLO26 utilizza di default la testa *end-to-end* (`one-to-one`, senza NMS) che, in scene affollate o con persone sovrapposte, può sopprimere persone vere abbassando la Recall. In `ultralytics`, passare `nms=True` forza `end2end=False`, riattivando la testa classica `one-to-many` + Non-Maximum Suppression.
- **Metodi:**
  - `_run(sources: list, **override) -> list[tuple[ndarray, ndarray]]`: punto unico di inferenza e conversione. Per ogni immagine estrae `boxes (M, 4)` `float32` in formato `[x1, y1, x2, y2]` e `scores (M,)` ordinati per confidenza decrescente. Se non rileva nessuna persona restituisce `_EMPTY` (`(0, 4)` e `(0,)`).
  - `predict_image(image, conf=None, iou=None)`: accetta un path o un array NumPy BGR → `(boxes, scores)`.
  - `predict_images(image_paths, batch_size=16, conf=None, iou=None, desc="YOLO26 detect")`: elabora una lista di immagini a mini-batch su GPU con barra `tqdm` → `{image_name: (boxes, scores)}`.

### Funzioni di supporto in `src/detector.py`

| Funzione | Scopo |
|---|---|
| `prepare_yolo_dataset(df_train, df_val, out_dir, img_dir)` | Converte il solo split `train`/`val` nel formato directory di YOLO (`images/{train,val}` via **symlink** senza duplicare i 4,8 GB di JPG; `labels/{train,val}` con righe `0 cx cy w h` normalizzate in `[0, 1]`; `data.yaml`). Include `assert "test" not in str(img_dir)`. |
| `finetune_yolo(data_yaml, weights="yolo26m.pt", ..., epochs=25, imgsz=960, batch=16, lr0=1e-3, freeze=10)` | Fine-tuning leggero di YOLO26 sui bbox MPII con backbone parzialmente congelata (`freeze=10`), cosine LR (`cos_lr=True`) ed early stopping (`patience=10`). |
| `sweep_conf_iou(detector, df_val, img_dir, conf_grid=(0.05..0.30), iou_grid=(0.55, 0.65, 0.75))` | Valuta 18 coppie `(conf, iou_nms)` su validation. Ottimizzazione: esegue la GPU solo 3 volte (una per `iou_nms` a `conf=0.05`) e poi filtra in RAM per ciascuna confidenza. Restituisce un `DataFrame` ordinato per `recall@0.5` e `precision@0.5`. |

---

## 4. Pipeline Dati e Augmentation (`src/dataset.py`)

### Classe `PoseDataset(Dataset)`

Implementa il `Dataset` PyTorch per lo Stadio 2: **ogni indice corrisponde a una singola istanza (persona)** di `df`.

- **Firma costruttore:**
  ```python
  PoseDataset(
      df, img_dir=TRAIN_IMG_DIR, train=True,
      input_size=(256, 192), heatmap_size=(64, 48), sigma=2.0,
      bbox_padding=1.25, vis0_weight=1.0, aug=None,
  )
  ```
- **Guardrail anti-leakage:** `assert "test" not in str(img_dir) or not train` — impedisce di usare le immagini di test in modalità training.
- **Attributi:** dimensioni del crop (`in_h, in_w`) e delle heatmap (`hm_h, hm_w`), `aspect = in_w / in_h` (`0.75`), `sigma`, `padding` (`1.25`), `vis0_weight` (`1.0` o `0.5`), generatore casuale `self.rng`, e (solo con `train=True`) la pipeline fotometrica `albumentations.Compose`:
  - `ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.0, p=0.5)`
  - `CoarseDropout(num_holes_range=(1, 2), hole_height/width_range=(0.1, 0.3), fill="random_uniform", p=0.3)` per simulare occlusioni.
- **Metodi:**
  - `_weights(vis) -> ndarray (16,)`: assegna peso `1.0` a `vis == 1` (visibile), `vis0_weight` a `vis == 0` (annotato ma occluso), `0.0` a `vis == -1` (`NaN`, non annotato).
  - `__getitem__(idx) -> dict`:
    1. Carica l'immagine RGB (`read_rgb`).
    2. Calcola `(center, scale)` dal bounding box (`bbox_to_center_scale`, aspect `0.75`, padding `×1.25`).
    3. **Solo se `train=True`:**
       - Con probabilità `half_body_prob` (`0.3`) e almeno `8` keypoint visibili, `half_body_transform` ricentra il crop sulla sola metà superiore o inferiore (robustezza ai mezzi-busti).
       - `sample_augmentation` campiona scala (`±30%`), rotazione (`±35°`, `p=0.6`) e flip orizzontale (`p=0.5`).
    4. Costruisce `m_in` (immagine → crop), `m_hm` (immagine → heatmap) e `inv_hm` (heatmap → immagine) con `get_affine_transform`. Tutte le trasformazioni geometriche confluiscono in un'unica matrice affine, evitando qualsiasi disallineamento tra immagine e keypoint.
    5. Applica `warp_crop` (padding nero automatico fuori bordo) e `affine_points`. Se `flip=True`, chiama `flip_joints_order` per scambiare gli indici destra/sinistra (`FLIP_PAIRS`).
    6. Applica le augmentation fotometriche sul solo crop e genera le 16 heatmap sub-pixel con `generate_heatmaps` (azzerando il peso dei keypoint usciti dal riquadro).
    7. Restituisce:
       ```python
       {
           "image": Tensor(3, in_h, in_w),      # float32 normalizzato ImageNet
           "target": Tensor(16, hm_h, hm_w),    # 16 heatmap gaussiane GT
           "target_weight": Tensor(16,),        # maschera/peso per JointsMSELoss
           "inv_hm": Tensor(2, 3),              # trasformazione inversa per valutazione
           "index": int,                        # indice riga nel DataFrame
       }
       ```

### Funzioni di supporto in `src/dataset.py`

| Funzione | Scopo |
|---|---|
| `load_annotations(pkl_path=TRAIN_PKL)` | Legge il `.pkl`, sottrae `1.0` ai soli `keypoints` (**conversione Matlab 1-based → 0-based**), lascia i `bbox` 0-based invariati e forza `visibility = -1` su ogni coordinata `NaN`. |
| `make_split` / `get_split(df, split_file, seed=42, val_size=0.15)` | Crea o carica `data/splits/split_seed42.json` via `GroupShuffleSplit` su `vidx`, con `assert` di intersezione vuota tra i video di train e validation. Condiviso tra Stadio 1 e Stadio 2. |
| `gt_by_image(df)` | Raggruppa il DataFrame in `{image_name: [{bbox, keypoints, visibility, head_bbox}, ...]}` per `metrics.evaluate`. |
| `normalize_image(img_rgb)` / `read_rgb(path)` | Conversione BGR→RGB e normalizzazione `(x/255 - mean) / std` con statistiche ImageNet. |
| `load_test_annotations_names()` | Estrae **solo** la lista ordinata dei 4.464 nomi file di `test.pkl` per l'export finale (non legge mai le annotazioni di test). |

---

## 5. Stadio 2 — ViTPose-Base (`src/models.py`)

Architettura basata su **ViT-B/16** (~90,2M parametri complessivi) con transfer learning dai pesi ufficiali COCO-pose (`usyd-community/vitpose-base` su Hugging Face).

### 5.1 Classe `SimpleDecoder(nn.Module)`

Decoder classico di ViTPose: esegue un upsampling `×4` dalla griglia di feature della backbone (`1/16`) alla risoluzione delle heatmap (`1/4`).

- **Firma:** `SimpleDecoder(in_channels=768, channels=256, num_joints=16)`
- **Struttura:**
  1. `deconv1`: `ConvTranspose2d(768 → 256, k=4, s=2, p=1, bias=False)` → `batchnorm1` → `F.relu`
  2. `deconv2`: `ConvTranspose2d(256 → 256, k=4, s=2, p=1, bias=False)` → `batchnorm2` → `F.relu`
  3. `conv`: `Conv2d(256 → 16, k=1)` → 16 heatmap MPII
- **Scelte chiave:**
  - I nomi degli attributi (`deconv1`, `batchnorm1`, `deconv2`, `batchnorm2`, `conv`) ricalcano esattamente quelli di Hugging Face, consentendo un `load_state_dict` diretto senza tabelle di rimappatura.
  - I pesi convoluzionali sono inizializzati con `N(0, 0.001)` e il bias di `conv` a `0`, così i 4 canali specifici di MPII non pre-addestrati partono vicini allo zero senza introdurre rumore iniziale.

### 5.2 Classe `ViTPose(nn.Module)`

Unisce `self.backbone` (`transformers.VitPoseBackbone`: patch embedding `16×16` con `padding=2`, 12 blocchi Transformer con 12 teste di self-attention da 64 dim e MLP 3072-D, `LayerNorm` finale) e `self.head` (`SimpleDecoder`).

- **Firma:** `ViTPose(backbone, head, patch_size=16)`
- **`forward(x)`:**
  1. Estrae i token dall'ultimo blocco della backbone: `tokens = self.backbone(x).feature_maps[-1]` di forma `(B, N, 768)`.
  2. Li rimodella in feature map 2D: `(B, 768, H // 16, W // 16)`.
  3. Passa la feature map a `self.head(fmap)` ottenendo le heatmap `(B, 16, H // 4, W // 4)`.

### 5.3 Factory `build_model` e trasferimento pesi COCO → MPII

```python
build_model(input_size=(256, 192), pretrained=True, grad_checkpointing=False) -> ViTPose
```

1. **Con `pretrained=True`:** carica `usyd-community/vitpose-base` (COCO-17).
   - Se `input_size != (256, 192)` (es. `384×288` in P4), `_resized_pos_embed()` interpola bicubicamente la griglia dei position embedding da `16×12` a `24×18` (preservando lo slot `0`).
   - Copia tutti i pesi della backbone e i due strati `deconv1`/`deconv2` + `batchnorm1`/`batchnorm2` del decoder.
   - Nell'ultimo layer `conv` (17 canali COCO → 16 canali MPII), copia tramite `MPII_FROM_COCO` i **12 canali condivisi** (caviglie, ginocchia, anche, polsi, gomiti, spalle); i **4 canali specifici di MPII** (`Pelvis`, `Thorax`, `Upper neck`, `Head top`) vengono appresi dal fine-tuning.
2. **Con `pretrained=False`:** istanzia una `VitPoseBackbone` con pesi casuali (usata in `load_pose_checkpoint` prima di caricare il nostro `.pt` e nei test offline).
3. **Con `grad_checkpointing=True`:** chiama `backbone.activation_checkpointing_enable()` (con fallback a `gradient_checkpointing_enable()` per compatibilità con `transformers` 4.x/5.x), risparmiando molta VRAM a risoluzione `384×288`.

### 5.4 Dimensioni dei tensori nelle due risoluzioni

| Fase | Risoluzione base `256×192` (P1–P3) | Alta risoluzione `384×288` (P4) |
|---|---|---|
| Input crop | `(B, 3, 256, 192)` | `(B, 3, 384, 288)` |
| Token backbone (`patch 16×16`, `pad=2`) | `(B, 192, 768)` (`16×12`) | `(B, 432, 768)` (`24×18`) |
| Feature map 2D | `(B, 768, 16, 12)` | `(B, 768, 24, 18)` |
| Dopo `deconv1` | `(B, 256, 32, 24)` | `(B, 256, 48, 36)` |
| Dopo `deconv2` | `(B, 256, 64, 48)` | `(B, 256, 96, 72)` |
| Output heatmap (`conv`) | `(B, 16, 64, 48)` | `(B, 16, 96, 72)` |

---

## 6. Funzione di Loss (`src/losses.py`)

### Classe `JointsMSELoss(nn.Module)`

Un'unica classe compatta (26 righe) copre entrambe le funzioni di loss confrontate nelle ablation:

- **Firma:** `JointsMSELoss(topk: int | None = None)`
- **Formula (`forward(pred, target, weight)`):** calcola sempre in `float32` l'errore quadratico medio per ciascuna persona $b$ e ciascun keypoint $j$:
  $$\ell_{b,j} = \frac{1}{2} \cdot w_{b,j} \cdot \frac{1}{H_{\text{hm}} W_{\text{hm}}} \sum_{y,x} \left(\hat{H}_{b,j}(y,x) - H_{b,j}(y,x)\right)^2$$
  - I keypoint con `vis == -1` (o caduti fuori dal crop) hanno $w_{b,j} = 0$, quindi non producono gradiente.
  - **`topk=None` (MSE standard — P1, P3, P4):** restituisce `per_joint.mean()` su tutti i 16 giunti.
  - **`topk=8` (OHKM, *Online Hard Keypoints Mining* — P2):** per ogni persona del batch seleziona solo gli `8` keypoint con loss più alta (`torch.topk(per_joint, k=8, dim=1).values.mean()`), concentrando il gradiente sui giunti più difficili (tipicamente polsi, caviglie e articolazioni occluse).

---

## 7. Pipeline End-to-End ed Export JSON (`src/pipeline.py`)

### Classe `TopDownPipeline`

Orchestra l'intera catena di inferenza da file immagine su disco fino alle predizioni nel formato JSON ufficiale.

- **Firma costruttore:**
  ```python
  TopDownPipeline(
      detector, pose_model, input_size=(256, 192), heatmap_size=(64, 48),
      bbox_padding=1.25, flip_test=True, decode_method="dark",
      blur_kernel=11, pose_batch_size=32, device=None,
  )
  ```
- **Factory `TopDownPipeline.from_checkpoints(det_weights, pose_ckpt, det_imgsz=960, det_conf=0.15, det_iou=0.70, flip_test=True, decode_method="dark", device=None)`:**
  - Istanzia `PersonDetector(det_weights, ..., use_nms=True)`.
  - Carica ViTPose con `load_pose_checkpoint(pose_ckpt, device)`, recuperando automaticamente `input_size`, `heatmap_size`, `bbox_padding` e `blur_kernel` dalla configurazione salvata nel checkpoint.
- **Metodi:**
  - `predict_poses(img_rgb, boxes) -> ndarray (M, 16, 2)`:
    1. Se `len(boxes) == 0`, restituisce un array vuoto `(0, 16, 2)`.
    2. Per ogni box calcola `bbox_to_center_scale`, `get_affine_transform` (`m_in` e `inv_hm`), `warp_crop` e `normalize_image`.
    3. Esegue ViTPose a mini-batch (`pose_batch_size=32`) tramite `predict_heatmaps` (in `bfloat16` su GPU + **Flip-Test**).
    4. Applica `decode_heatmaps(..., method="dark")` e `hm_to_original(..., inv_mats)`.
    5. Esegue il clip delle coordinate dentro `[0, W-1] × [0, H-1]`.
  - `predict_dataset(image_names, img_dir=TEST_IMG_DIR, det_batch_size=16, desc="End-to-End") -> dict[str, dict]`:
    1. **Fase 1 (batch GPU):** lancia `detector.predict_images(...)` su tutte le immagini.
    2. **Fase 2 (per immagine):** se non ci sono persone assegna `{}` (così nessuna delle 4.464 chiavi di test manca mai); altrimenti legge l'immagine, clippa i box dentro i bordi, chiama `predict_poses` e serializza ogni persona con chiavi `"0"`, `"1"`, ...:
       ```json
       {
         "018340451.jpg": {
           "0": {
             "bbox": [x1, y1, x2, y2],
             "scores": 0.9989,
             "keypoints": [[x0, y0], [x1, y1], ..., [x15, y15]]
           }
         }
       }
       ```

### Funzioni di supporto in `src/pipeline.py`

| Funzione | Scopo |
|---|---|
| `load_pose_checkpoint(ckpt_path, device=None)` | Carica il `.pt` salvato da `train_pose.py`, istanzia `build_model(cfg["input_size"], pretrained=False)`, applica `load_state_dict` e restituisce `(model.eval(), cfg)`. |
| `export_submission(pipeline, output_path=SUBMISSION_PATH, img_dir=TEST_IMG_DIR, det_batch_size=16)` | Esegue `predict_dataset` su tutte le 4.464 immagini di `load_test_annotations_names()` e salva `outputs/281116_280867.json`. |
| `validate_predictions(preds, expected_images=None) -> list[str]` | Validatore rigoroso dello schema JSON: verifica presenza esatta di tutte le immagini attese, chiavi numeriche `"0".."N"`, campi obbligatori `{bbox, scores, keypoints}`, 4 coordinate finite con `x2 >= x1` e `y2 >= y1`, `scores` finito e esattamente 16 coppie `[x, y]` finite. Restituisce `[]` se valido. |

---

## 8. Moduli funzionali e matematica della pipeline

### 8.1 Costanti e convenzioni (`src/constants.py`)
- **Percorsi:** `TRAIN_PKL`, `TEST_PKL`, `TRAIN_IMG_DIR` (`data/dataset/train`), `TEST_IMG_DIR` (`data/dataset/test`), `SPLIT_DIR`, `CHECKPOINT_DIR`, `OUTPUT_DIR`, `SUBMISSION_PATH` (`outputs/281116_280867.json`).
- **Ordine MPII (16 keypoint, immutabile):**
  `0: R.ankle, 1: R.knee, 2: R.hip, 3: L.hip, 4: L.knee, 5: L.ankle, 6: Pelvis, 7: Thorax, 8: Upper neck, 9: Head top, 10: R.wrist, 11: R.elbow, 12: R.shoulder, 13: L.shoulder, 14: L.elbow, 15: L.wrist`.
- **Simmetria e scheletro:** `FLIP_PAIRS = [(0,5), (1,4), (2,3), (10,15), (11,14), (12,13)]`, `flip_index()` (permutazione canali), `SKELETON` (15 segmenti), `UPPER_BODY_IDS` (`7..15`), `LOWER_BODY_IDS` (`0..6`), `MPII_FROM_COCO` (12 coppie condivise), `IMAGENET_MEAN` e `IMAGENET_STD`.

### 8.2 Ponte affine UDP e heatmap target (`src/transforms.py`)
- **`bbox_to_center_scale(bbox, aspect_ratio=0.75, padding=1.25)`:** allarga il lato corto per mantenere `w/h = 0.75` e moltiplica entrambi i lati per `1.25` (+25% di contesto attorno a mani, piedi e testa).
- **`get_affine_transform(center, scale, rot, output_size, flip=False, inv=False)`:** costruisce la matrice affine `2×3` per composizione esplicita in formulazione **UDP (*Unbiased Data Processing*)**:
  $$M = T_{\text{dst}} \cdot S \cdot R(\theta) \cdot T_{\text{src}}, \quad S = \operatorname{diag}\!\left(\frac{W-1}{s_w},\, \frac{H-1}{s_h},\, 1\right), \quad T_{\text{dst}} = \text{traslazione a }\left(\frac{W-1}{2},\, \frac{H-1}{2}\right)$$
  Usare `W - 1` e `H - 1` (distanza tra centro del primo e dell'ultimo pixel) elimina lo sfasamento sistematico di `0.5 px` e rende il flip `x → (W - 1) - x` perfettamente coerente tra immagine e heatmap. Con `inv=True` calcola `np.linalg.inv(M)`.
- **`generate_heatmaps(joints_hm, weights, heatmap_size, sigma)`:** genera 16 gaussiane 2D centrate sulle coordinate **float non arrotondate** `(mx, my)`:
  $$H_j(x, y) = \exp\!\left(-\frac{(x - m_x)^2 + (y - m_y)^2}{2\sigma^2}\right)$$
  Così la heatmap conserva l'informazione sub-pixel richiesta da DARK. I keypoint `NaN` o fuori `[0, W-1] × [0, H-1]` ricevono `target_weight = 0`.
- **Altre funzioni:** `affine_points`, `warp_crop` (`cv2.warpAffine` bilineare con bordo nero), `flip_joints_order`, `half_body_transform`, `sample_augmentation`.

### 8.3 Decoding sub-pixel DARK e Flip-Test (`src/decoding.py`)
- **`predict_heatmaps(model, images, flip_test=True, amp_dtype=torch.bfloat16)`:** esegue il forward in `bfloat16` (su CUDA) e converte le heatmap in `float32`. Se `flip_test=True`, passa anche `torch.flip(images, dims=[3])`, riflippa le heatmap risultanti, riordina i canali con `flip_index()` e ne fa la media. Grazie a UDP non serve alcuno shift di 1 pixel.
- **`decode_heatmaps(heatmaps, method="dark", blur_kernel=11)`:**
  - `"argmax"`: massimo intero (`get_max_preds`), utile solo come baseline di confronto.
  - `"dark"` (*Distribution-Aware Coordinate Representation*):
    1. `gaussian_modulation`: blur gaussiano `11×11` preservando il picco massimo;
    2. logaritmo $L = \ln(\max(H, 10^{-10}))$ (il logaritmo di una gaussiana è una parabola quadratica);
    3. `_taylor`: nel massimo intero $m = (p_x, p_y)$ calcola gradiente $\nabla L$ e Hessiana $2\times 2$ con differenze finite centrali a passo 1 e sposta il punto nel vertice sub-pixel:
       $$\mu = m - \mathcal{H}^{-1}\nabla L \quad (\text{con guardia } |\text{offset}| < 1.5)$$
- **`hm_to_original(coords_hm, inv_mats)`:** riproietta le coordinate sub-pixel dalla heatmap all'immagine originale con `affine_points(..., inv_hm)`.

### 8.4 Metriche ufficiali (`src/metrics.py`)
- **`box_iou(a, b)`** e **`match_boxes(gt_boxes, pred_boxes, iou_thr=0.5)`:** matching **greedy one-to-one** per IoU decrescente (ogni persona GT può essere abbinata al massimo a una predizione).
- **`detection_recall(gt_boxes_by_img, pred_boxes_by_img, iou_thr=0.5)`:** restituisce `recall`, `precision`, `boxes_per_img`.
- **`head_size(head_bbox, head_factor=0.6)`:** $d_{\text{head}} = \text{head\_factor} \cdot \sqrt{(x_2-x_1)^2 + (y_2-y_1)^2}$.
- **`evaluate(gt, preds, iou_thr=0.5, alpha=0.1)`:** calcola per ogni persona GT:
  $$\text{PCKh}@\alpha = \frac{1}{N} \sum_{i : \text{vis}_i \neq -1} \mathbb{1}\!\left[\frac{\|\hat{k}_i - k_i\|_2}{d_{\text{head}}} < \alpha\right]$$
  Una GT non trovata dal detector riceve punteggio `0` (modalità strict). Restituisce `n_gt`, `n_pred`, `recall@0.5`, `precision@0.5`, `pckh@0.1_hf0.6` (standard MPII, usato per scegliere il checkpoint migliore), `pckh@0.1_hf1` (diagonale piena) e `per_joint_hf0.6` (accuratezza separata dei 16 keypoint).

### 8.5 Configurazione esperimenti e training loop (`src/train_pose.py`)

Tutte le impostazioni dello Stadio 2 vivono in un unico dizionario `DEFAULT_CFG` + 4 override compatti in `EXPERIMENTS`:

| Nome esperimento | Override rispetto a `DEFAULT_CFG` | Scopo sperimentale |
|---|---|---|
| `p1_b256_mse_coco` | *(nessuno — usa tutti i default)* | Baseline `256×192`, MSE, init COCO-pose |
| `p2_b256_ohkm_coco` | `loss_topk=8` | Confronto loss: MSE vs OHKM |
| `p3_b256_mse_vis0_05` | `vis0_weight=0.5` | Impatto del peso sui keypoint occlusi (`vis == 0`) |
| `p4_b384_mse_coco` | `input_size=(384, 288)`, `heatmap_size=(96, 72)`, `sigma=3.0`, `batch_size=32`, `lr=3e-4`, `epochs=50`, `grad_checkpointing=True` | Guadagno dell'alta risoluzione su `PCKh@0.1` |

- **Default (`DEFAULT_CFG`):** `seed=42`, `epochs=60`, `batch_size=64`, `lr=5e-4`, `backbone_lr_mult=0.2` (2 gruppi AdamW: backbone a `1e-4`, decoder a `5e-4`), `weight_decay=0.05`, `warmup_iters=500`, `min_lr_ratio=0.01`, `grad_clip=1.0`, `num_workers=8`, `eval_every=2`, `flip_test=True`, `decode="dark"`, `blur_kernel=11`.
- **Loop `train(name, full_train=False, resume=None, **overrides)`:**
  - Usa `torch.autocast("cuda", dtype=torch.bfloat16)` su GPU (nativo su Blackwell, nessun `GradScaler`).
  - Aggiorna il LR a ogni step con `_lr_factor` (warmup lineare + cosine annealing).
  - Ogni `eval_every` epoche valuta con `evaluate_pose_oracle` (sui box GT di validation, con Flip-Test + DARK), salva il checkpoint migliore in `checkpoints/<exp>_best.pt` + `metrics_best.json`, appende `history.csv` e aggiorna `last.pt` (con stato optimizer per eventuale `resume`).
  - Supporta `--full-train` per riaddestrare su tutto `train.pkl` una volta scelti gli iperparametri.

### 8.6 Visualizzazione e grafici (`src/visualize.py`)
- `draw_pose`: disegna bbox, score e scheletro MPII (blu lato destro, arancio lato sinistro, verde asse centrale; cerchi pieni per `vis=1`, cerchi vuoti per `vis=0`).
- `plot_gt_vs_pred`: affianca Ground Truth e predizioni per l'analisi qualitativa.
- `plot_training_curves`: loss di training e `pckh@0.1_hf0.6` di più esperimenti con linee Baseline-1 (`0.34`) e Baseline-2 (`0.38`).
- `plot_per_joint_pckh`: bar chart dell'accuratezza delle 16 articolazioni.

---

## 9. Guida operativa: Notebook, CLI, Dipendenze e Test

### Setup su RTX 5070 Ti (CUDA 12.8+)
```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python -m pytest tests -v
```
Dipendenze dirette in `requirements.txt`: `ultralytics>=8.4`, `transformers>=4.50`, `safetensors`, `huggingface_hub`, `albumentations>=2.0`, `opencv-python`, `scikit-learn`, `pandas>=2.2`, `pyarrow`, `numpy>=2`, `matplotlib`, `tqdm`, `pytest`, `ipykernel`, `jupyter`, `nbformat`, `nbconvert`.

### I 3 Notebook e la CLI
1. **`notebooks/01_eda_and_sanity_check.ipynb`:** crea/verifica `data/splits/split_seed42.json`, calcola le statistiche EDA su `train.pkl`, salva `outputs/figures/eda_visibility.png` e `eda_gt_samples.png`, ed esegue il sanity check round-trip affine + DARK su 500 istanze reali.
2. **`notebooks/02_train_pipeline.ipynb`** *(e CLI `.venv/bin/python scripts/train_detector.py --mode all` / `.venv/bin/python -m src.train_pose p1_b256_mse_coco`)*: esegue Stadio 1 (zero-shot `nms=True/False`, fine-tuning YOLO26, sweep), ispeziona 8 campioni augmentati di `PoseDataset`, avvia le ablation P1–P4 di ViTPose e genera `yolo_sweep.png`, `ablation_curves.png` e `per_joint_best.png`.
3. **`notebooks/03_test_and_export.ipynb`:** carica `best_det.pt` e il miglior `<exp>_best.pt` in `TopDownPipeline`, misura `Recall@0.5` e `PCKh@0.1` end-to-end sulla validation, salva 6 casi migliori e 6 casi peggiori in `outputs/qualitative/`, genera `outputs/281116_280867.json` sulle 4.464 immagini di test e lo verifica con `validate_predictions`.

### Suite di test (`tests/`, 17 test)
- **`tests/test_affine_roundtrip.py` (6 test):** round-trip `GT → affine → heatmap → DARK → inversa → GT` a `64×48` e `96×72`, con e senza augmentation (errore medio `< 0.05 px`, 99° percentile `< 0.1 px`), confronto DARK vs argmax con modulazione gaussiana, esattezza di `get_affine_transform(..., inv=True)` con e senza flip.
- **`tests/test_metrics.py` (5 test):** `box_iou` e `match_boxes`, `evaluate` (`hf=0.6` vs `hf=1.0`, predizioni vuote), involuzione di `flip_index()`, coerenza geometrica del flip UDP senza shift, assenza di overlap `vidx`/`image_name` in `get_split`.
- **`tests/test_models_and_pipeline.py` (6 test):** forme di output `ViTPose` a `256×192` e `384×288`, mascheratura `JointsMSELoss` standard vs OHKM (`topk=8`), validità delle chiavi in `EXPERIMENTS`, `PoseDataset` su immagini reali di `train.pkl`, `predict_heatmaps(flip_test=True)` + `TopDownPipeline.predict_dataset` + `validate_predictions`, controlli negativi di `validate_predictions` (immagini mancanti, 15 keypoint, `NaN`).

---

## 10. Grafi dei Workflow: classi, funzioni e oggetti scambiati

Ogni nodo mostra la **Classe.metodo** o **funzione** eseguita (con il file); ogni arco descrive l'**oggetto concreto** passato e trasformato (tipo, dimensioni, sistema di coordinate).

### 10.1 Workflow 1 — Stadio 1 YOLO26 (`scripts/train_detector.py`)

```mermaid
flowchart TD
    subgraph INIT["1. Annotazioni e split"]
        PKL["data/train.pkl"] -->|"load_annotations() [dataset.py]"| DF["df: DataFrame (kp 0-based, bbox 0-based, vis -1 su NaN)"]
        DF -->|"get_split() [dataset.py]"| SPLIT["df_train (11728 ist.) + df_val (2085 ist.) + split_seed42.json"]
        SPLIT -->|"groupby(image_name)"| GTVAL["gt_val: dict[img, ndarray(N,4)] + val_paths"]
    end

    subgraph ZS["2. Benchmark zero-shot (nms=True vs nms=False)"]
        GTVAL -->|"per yolo26m/l x nms"| DETZS["class PersonDetector(weights, use_nms) [detector.py]"]
        DETZS -->|"predict_images(val_paths)"| ZSPRED["dict[img, (boxes M x 4, scores M)]"]
        ZSPRED -->|"detection_recall(gt_val, pboxes) [metrics.py]"| ZSOUT["outputs/detector/zeroshot_summary.json"]
    end

    subgraph FT["3. Fine-tuning leggero"]
        SPLIT -->|"prepare_yolo_dataset() [detector.py]"| YDATA["data/yolo_mpii/ (symlink img + label .txt + data.yaml)"]
        YDATA -->|"finetune_yolo(freeze=10, cos_lr) [detector.py]"| FTW["checkpoints/best_det.pt"]
    end

    subgraph SW["4. Sweep conf / iou"]
        FTW --> DETFT["class PersonDetector(best_det.pt, use_nms=True)"]
        DETFT -->|"sweep_conf_iou(df_val) [detector.py]"| SWCSV["outputs/detector/sweep_conf_iou.csv"]
    end
```

### 10.2 Workflow 2 — Stadio 2 Training e Validazione ViTPose (`src/train_pose.py`)

```mermaid
flowchart TD
    subgraph DATA["1. class PoseDataset.__getitem__ [dataset.py]"]
        ROW["riga df: image_name, bbox, keypoints (16,2), visibility (16,)"] -->|"read_rgb()"| IMG["img_rgb: ndarray (H,W,3) uint8"]
        ROW -->|"bbox_to_center_scale(0.75, 1.25) [transforms.py]"| CS["center (2,), scale (2,)"]
        CS -->|"solo train: half_body_transform() + sample_augmentation()"| CSA["center', scale', rot(+-35), flip(bool)"]
        CSA -->|"get_affine_transform() UDP"| MATS["m_in, m_hm, inv_hm: ndarray (2,3)"]
        IMG -->|"warp_crop(img_rgb, m_in)"| CROP["crop: ndarray (in_h, in_w, 3)"]
        CROP -->|"solo train: albumentations; normalize_image()"| T_IMG["image: Tensor (3, in_h, in_w)"]
        ROW -->|"affine_points(keypoints, m_hm) + flip_joints_order()"| JHM["joints_hm (16,2) float + vis"]
        JHM -->|"_weights(vis) + generate_heatmaps(sigma) [transforms.py]"| T_HM["target (16, Hm, Wm) + target_weight (16,)"]
    end

    subgraph BATCH["2. DataLoader"]
        T_IMG --> DL["batch: image (B,3,H,W), target (B,16,Hm,Wm), target_weight (B,16), inv_hm (B,2,3)"]
        T_HM --> DL
        MATS --> DL
    end

    subgraph MODEL["3. Forward class ViTPose [models.py] (AMP bfloat16)"]
        BM["build_model(input_size, pretrained=True) -> pesi COCO-pose HF"] -.->|"inizializza"| BB
        DL -->|"image"| BB["ViTPose.backbone: VitPoseBackbone (12 blocchi ViT-B/16)"]
        BB -->|"feature_maps[-1] (B,N,768) -> reshape"| FMAP["feature map (B, 768, H/16, W/16)"]
        FMAP -->|"ViTPose.head: class SimpleDecoder (2x Deconv+BN+ReLU + Conv1x1)"| PRED["pred: Tensor (B, 16, H/4, W/4)"]
    end

    subgraph OPT["4. Loss e ottimizzazione"]
        PRED --> LOSS["class JointsMSELoss(topk) [losses.py]"]
        DL -->|"target, target_weight (0 su vis=-1)"| LOSS
        LOSS -->|"loss scalare float32"| BW["loss.backward() + clip_grad_norm_(1.0)"]
        BW -->|"_lr_factor(): warmup 500 + cosine"| STEP["AdamW (backbone lr x 0.2, head lr) -> last.pt"]
    end

    subgraph EVAL["5. Validazione oracle (evaluate_pose_oracle)"]
        STEP -->|"ogni eval_every epoche su val_loader"| TTA["predict_heatmaps(flip_test=True) [decoding.py]"]
        TTA -->|"hm (B, 16, Hm, Wm) float32"| CHM["decode_heatmaps('dark') -> coords_hm (B,16,2)"]
        CHM -->|"hm_to_original(coords_hm, inv_hm)"| CORIG["preds_by_img: coordinate 0-based originali"]
        CORIG -->|"evaluate(gt_by_image(df_val), preds) [metrics.py]"| MET["pckh@0.1_hf0.6, pckh@0.1_hf1, per_joint_hf0.6"]
        MET -->|"se pckh@0.1_hf0.6 migliora"| SAVE["checkpoints/<exp>_best.pt + metrics_best.json + history.csv"]
    end
```

### 10.3 Workflow 3 — Inferenza End-to-End, Export e Validazione JSON

```mermaid
flowchart TD
    subgraph LOAD["1. class TopDownPipeline.from_checkpoints [pipeline.py]"]
        CK["checkpoints/best_det.pt + checkpoints/<exp>_best.pt"] --> PIPE["class TopDownPipeline"]
        PIPE --> S1["self.detector: class PersonDetector (use_nms=True)"]
        PIPE -->|"load_pose_checkpoint() -> cfg + weights"| S2["self.pose_model: class ViTPose (eval)"]
    end

    subgraph STAGE1["2. predict_dataset - Stadio 1 (batch GPU)"]
        NAMES["load_test_annotations_names() -> 4464 nomi (o val_imgs)"] --> S1RUN["PersonDetector.predict_images(paths, batch=16)"]
        S1RUN --> DETS["dets: dict[img, (boxes M x 4, scores M)]"]
    end

    subgraph STAGE2["3. predict_poses - Stadio 2 (per immagine)"]
        DETS -->|"read_rgb() + clip dei box [0..W-1, 0..H-1]"| BOXES["img_rgb (H,W,3) + boxes (M,4)"]
        BOXES -->|"per box: bbox_to_center_scale + get_affine_transform + warp_crop + normalize_image"| CROPB["batch Tensor(M,3,H,W) + inv_mats (M,2,3)"]
        CROPB -->|"predict_heatmaps(pose_model, batch, flip_test=True) [decoding.py]"| HMB["hm: ndarray (M, 16, Hm, Wm)"]
        HMB -->|"decode_heatmaps(hm, 'dark')"| CHM["coords_hm: ndarray (M, 16, 2)"]
        CHM -->|"hm_to_original(coords_hm, inv_mats) + clip"| KPS["kps: ndarray (M, 16, 2) 0-based originali"]
    end

    subgraph OUT["4. Export, validazione e analisi qualitativa"]
        KPS -->|"serializza {img: {'0': {bbox, scores, keypoints}}}"| EXP["export_submission() -> outputs/281116_280867.json"]
        EXP -->|"validate_predictions(preds, expected_imgs) [pipeline.py]"| CHK["schema valido: 4464 img, 16 kp finiti, box validi"]
        KPS -->|"solo su val: evaluate(gt_val, val_preds) [metrics.py]"| E2E["Recall@0.5 + PCKh@0.1 End-to-End"]
        E2E -->|"plot_gt_vs_pred() + draw_pose() [visualize.py]"| QUAL["outputs/qualitative/ (6 best + 6 worst)"]
    end
```

### 10.4 Tabella del ciclo di vita degli oggetti

| Oggetto | Creato da | Modificato / consumato da | Tipo, forma e trasformazione |
|---|---|---|---|
| `df` (`DataFrame`) | `load_annotations()` | `get_split`, `PoseDataset`, `prepare_yolo_dataset`, `gt_by_image` | Keypoint 1-based → `float32` 0-based (`-1.0`); `NaN` ⇒ `visibility = -1`; `bbox` lasciati 0-based. |
| `split` (JSON) | `make_split()` / `get_split()` | Stadio 1 e Stadio 2 | Separa `df` in `df_train` (11.728 ist., 9.014 img, 1.603 video) e `df_val` (2.085 ist., 1.524 img, 284 video), 0 `vidx` condivisi. |
| `img_rgb` | `read_rgb()` | `warp_crop`, `draw_pose` | `uint8 (H,W,3)` → crop affine `(in_h,in_w,3)` → `Tensor float32 (3,in_h,in_w)` normalizzato ImageNet. |
| `boxes, scores` | `PersonDetector.predict_images` | `sweep_conf_iou`, `bbox_to_center_scale`, `match_boxes` | `ndarray float32 (M,4)` `[x1,y1,x2,y2]` ordinati per `scores` decrescenti → clip ai bordi → `(center, scale)` con aspect `0.75` e padding `×1.25`. |
| `m_in, m_hm, inv_hm` | `get_affine_transform()` | `warp_crop`, `affine_points`, `hm_to_original` | Matrici affini `float32 (2,3)` UDP (`size - 1`): `inv_hm` è l'inversa esatta di `m_hm`. |
| `target, target_weight` | `generate_heatmaps()` | `JointsMSELoss` | Da `joints_hm (16,2)` float + `vis (16,)` → 16 heatmap gaussiane sub-pixel `(16,Hm,Wm)` e pesi `(16,)` (`0` su `vis=-1` o fuori bordo). |
| `pred` / `hm` | `ViTPose.forward` / `predict_heatmaps` | `JointsMSELoss`, `decode_heatmaps` | `(B,16,Hm,Wm)` `bf16` → `float32` → in inferenza mediato col flip (`torch.flip` + `flip_index()`) → modulato + log + Taylor (`DARK`). |
| `coords_hm → kps` | `decode_heatmaps` → `hm_to_original` | `evaluate`, `export_submission` | Coordinate sub-pixel in spazio heatmap `(M,16,2)` → coordinate 0-based immagine originale → `list[list[float]]` nel JSON. |
| Checkpoint `.pt` | `train()` / `finetune_yolo()` | `load_pose_checkpoint`, `from_checkpoints`, `resume` | `best_det.pt` (YOLO26) e `<exp>_best.pt` (`{model, config, epoch, best_score}`); `last.pt` salva anche `optimizer`. |

---

## 11. Invarianti critici e risultati di riferimento verificati

### 5 invarianti da non violare mai
1. **Coordinate 1-based vs 0-based:** i `keypoints` nei `.pkl` sono 1-based (Matlab) e vengono decrementati di `1.0` **una sola volta** in `load_annotations()`. I `bbox` sono già 0-based e non si toccano. Tutto il JSON finale è 0-based sull'immagine originale.
2. **Allineamento UDP (`size - 1`):** elimina il bias di `0.5 px` e consente il Flip-Test (`torch.flip`) senza shift artificiale di 1 pixel.
3. **Ordine dei 16 keypoint MPII:** fissato una sola volta in `src/constants.py`; `FLIP_PAIRS` e `flip_index()` preservano la simmetria anatomica destra/sinistra.
4. **Visibilità (`1`, `0`, `-1`):** `NaN` equivale sempre a `vis = -1` (peso `0` in loss e ignorato in `PCKh`); `vis = 0` ha peso configurabile `vis0_weight ∈ {1.0, 0.5}`.
5. **Integrità anti-leakage:** un unico split per `vidx` (`split_seed42.json`) per entrambi gli stadi; `test.pkl` e `data/dataset/test/` non entrano mai in EDA, training o tuning.

### Numeri chiave già verificati sul dataset reale
- **Dataset:** `train.pkl` = **13.813** istanze / **10.538** immagini / **1.887** video (split: `11.728` train / `2.085` val, `0` video in comune); `test.pkl` = **4.464** immagini.
- **Soglia `PCKh@0.1`:** diagonale mediana della testa `125.6 px` → soglia `0.1 × 0.6 × diag` mediana = **`7.54 px`** sull'immagine originale.
- **Sanity check round-trip (500 persone reali, notebook 01):**
  - `argmax`: errore medio **`4.08 px`** (p99 `11.53 px`) — brucia oltre metà della tolleranza di `PCKh@0.1`.
  - **`DARK`**: errore medio **`0.010 px`** (p99 `0.0015 px`) — ricostruzione praticamente esatta.
- **Stadio 1 (`YOLO26`, validation set):**
  - Zero-shot `yolo26m.pt`: `Recall@0.5 = 0.9962` (`nms=True`) vs `0.9928` (`nms=False`); `yolo26l.pt`: `0.9966` vs `0.9957`.
  - Fine-tuned `checkpoints/best_det.pt`: `Recall@0.5 = 0.9981` a `conf=0.05, iou=0.65` (`Precision@0.5 = 0.530`, `2.58 box/img`; oppure `Recall@0.5 = 0.9952`, `Precision@0.5 = 0.582`, `2.34 box/img` a `conf=0.15`).
- **Stadio 2 (`ViTPose-Base`):** compatibilità numerica di `src/models.py` con il modello ufficiale HF verificata entro `1.8e-7` sia a `256×192` sia a `384×288` (incluso `activation_checkpointing_enable()` in backward). *(Nota: i checkpoint `.pt` di ViTPose vanno addestrati con questo `src/models.py`, mentre `checkpoints/best_det.pt` di YOLO26 è già pronto.)*
