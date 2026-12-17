# Guida Completa a `02_train_pipeline.ipynb` e agli Script Correlati

## Indice

1. [Panoramica: cos'è una pipeline Top-Down e mappa dei file](#1-panoramica-cosè-una-pipeline-top-down-e-mappa-dei-file)
2. [Notebook `02_train_pipeline.ipynb` cella per cella](#2-notebook-02_train_pipelineipynb-cella-per-cella)
3. [Costanti e configurazioni (`constants.py`, `train_pose.py`)](#3-costanti-e-configurazioni-constantspy-train_posepy)
4. [Stadio 1 — Person Detector YOLO26 (`scripts/train_detector.py` e `src/detector.py`)](#4-stadio-1--person-detector-yolo26-scriptstrain_detectorpy-e-srcdetectorpy)
5. [Ponte Stadio 1 → Stadio 2 e preparazione dati (`dataset.py`, `transforms.py`)](#5-ponte-stadio-1--stadio-2-e-preparazione-dati-datasetpy-transformspy)
6. [Stadio 2 — Architettura ViTPose-Base (`src/models.py`)](#6-stadio-2--architettura-vitpose-base-srcmodelspy)
7. [Funzioni di errore / Loss (`src/losses.py`)](#7-funzioni-di-errore--loss-srclossespy)
8. [Ciclo di addestramento dello Stadio 2 (`src/train_pose.py`)](#8-ciclo-di-addestramento-dello-stadio-2-srctrain_posepy)
9. [Decoding sub-pixel DARK e Flip-Test (`src/decoding.py`)](#9-decoding-sub-pixel-dark-e-flip-test-srcdecodingpy)
10. [Metriche ufficiali: Recall@0.5 e PCKh@0.1 (`src/metrics.py`)](#10-metriche-ufficiali-recall05-e-pckh01-srcmetricspy)
11. [Visualizzazione e grafici (`src/visualize.py`)](#11-visualizzazione-e-grafici-srcvisualizepy)
12. [Mappa completa dei file generati](#12-mappa-completa-dei-file-generati)
13. [Glossario rapido dei termini tecnici](#13-glossario-rapido-dei-termini-tecnici)

---

## 1. Panoramica: cos'è una pipeline Top-Down e mappa dei file

L'obiettivo del progetto è prendere una foto contenente una o più persone e individuare per ciascuna persona i **16 punti chiave dello scheletro (*keypoint*)** nello standard **MPII** (caviglie, ginocchia, fianchi, bacino, torace, collo, sommità della testa, polsi, gomiti, spalle).

Invece di cercare tutti i punti di tutte le persone in un solo colpo, il progetto usa l'approccio **Top-Down** ("dall'alto verso il basso"), diviso in **due stadi**:

```text
Foto intera
   │
   ▼
[STADIO 1: YOLO26]  ───► Trova un rettangolo (bounding box) attorno a ogni persona
   │
   ▼
[PONTE AFFINE UDP]  ───► Ritaglia ogni persona in una dimensione fissa (es. 256×192)
   │
   ▼
[STADIO 2: ViTPose] ───► Produce 16 mappe di calore (heatmap), una per articolazione
   │
   ▼
[DARK + INVERSA]    ───► Estrae le coordinate (x, y) precise e le riporta sulla foto originale
```

### Come si collegano i file al notebook `02_train_pipeline.ipynb`

| File | Ruolo nella pipeline |
|---|---|
| `notebooks/02_train_pipeline.ipynb` | Orchestratore visivo: avvia Stadio 1, mostra la data augmentation, avvia Stadio 2 e disegna tabelle e grafici. |
| `src/constants.py` | Tutte le costanti fisse: percorsi, ordine dei 16 keypoint, coppie destra/sinistra, collegamenti dello scheletro, mapping COCO→MPII. |
| `scripts/train_detector.py` | Script principale dello Stadio 1: configurazione in cima al file, zero-shot, fine-tuning e sweep delle soglie. |
| `src/detector.py` | Classe `PersonDetector` e funzioni operative di YOLO26: inferenza a batch, preparazione dataset YOLO, fine-tuning e sweep. |
| `src/dataset.py` | Carica `train.pkl`, crea lo split anti-leakage per video (`vidx`) e definisce il `PoseDataset` usato in training/validation. |
| `src/transforms.py` | Matematica del ritaglio affine **UDP**, trasformazione inversa, augmentation geometriche (scala, rotazione, flip, half-body) e generazione delle 16 heatmap target (`generate_heatmaps`). |
| `src/models.py` | **ViTPose-Base** (`ViTPose` + `SimpleDecoder`): usa la backbone `VitPoseBackbone` di Hugging Face pre-addestrata COCO-pose con il nostro decoder a 16 canali. |
| `src/losses.py` | Unica classe `JointsMSELoss(topk=None)` che gestisce sia **MSE** (`topk=None`) sia **OHKM** (`topk=8`). |
| `src/train_pose.py` | Configurazione (`DEFAULT_CFG` + `EXPERIMENTS` P1–P4) e loop completo di addestramento e validazione dello Stadio 2. |
| `src/decoding.py` | Estrae le coordinate `(x, y)` dalle heatmap (`argmax` o **`DARK`**), gestisce il **Flip-Test** e riproietta nella foto originale. |
| `src/metrics.py` | Calcola le metriche ufficiali: `IoU`, matching one-to-one, `Recall@0.5`, `Precision@0.5` e `PCKh@0.1`. |
| `src/visualize.py` | Disegna le curve di training (`plot_training_curves`) e il grafico a barre per articolazione (`plot_per_joint_pckh`). |

---

## 2. Notebook `02_train_pipeline.ipynb` cella per cella

Il notebook contiene **5 celle di codice**, pensate per essere eseguite dall'alto verso il basso.

### Cella 1 — Import e controllo della GPU

### Cella 2 (Sezione 1) — Stadio 1: Person Detector (`YOLO26`)
```python
RUN_DETECTOR = False
if RUN_DETECTOR:
    !cd .. && {sys.executable} scripts/train_detector.py --mode all
```
- Il punto esclamativo `!` esegue un comando di terminale direttamente dentro il notebook: torna nella root (`cd ..`) e lancia `scripts/train_detector.py` in modalità `all` (tutte e tre le fasi: zero-shot → fine-tuning → sweep). Usare `{sys.executable}` garantisce che venga sempre usato lo stesso interprete Python del notebook (sia in `.venv` locale sia su Colab).
- Se `RUN_DETECTOR = False`, salta il training e **legge semplicemente i file già salvati** in `outputs/detector/`:
  1. `zeroshot_summary.json` → mostrato come tabella Pandas (confronto tra `yolo26m` e `yolo26l`, con `nms=True` e `nms=False`).
  2. `sweep_conf_iou.csv` → mostra le prime 10 combinazioni migliori e disegna un grafico con:
     - asse X: soglia di confidenza `conf` (`0.05` → `0.30`);
     - asse Y: `Recall@0.5`;
     - una curva per ciascun valore di `iou_nms` (`0.55`, `0.65`, `0.75`);
     - due linee orizzontali di riferimento: rossa (`0.80`, sbarramento minimo del progetto) e verde (`0.92`, obiettivo target).
     - Il grafico viene salvato in `outputs/figures/yolo_sweep.png`.

### Cella 3 (Sezione 2) — Controllo visivo della Data Augmentation
```python
from src.train_pose import get_cfg

df = load_annotations(TRAIN_PKL)
df_train, df_val, _ = get_split(df, split_file="data/splits/split_seed42.json")
cfg_p1 = get_cfg("p1_b256_mse_coco")
ds = PoseDataset(df_train.head(20), TRAIN_IMG_DIR, train=True, ...)
```
- Crea un `PoseDataset` in modalità `train=True` sulle prime 20 persone del training set e chiama **8 volte** `ds[0]` (cioè sempre la **stessa identica persona**, indice `0`).
- Poiché ogni chiamata estrae trasformazioni casuali diverse (rotazione, scala, flip, mezzo busto, cambi colore, buchi/cutout), ottiene **8 ritagli diversi**.
- **Perché `img * std + mean`?** Il dataset restituisce immagini *normalizzate* per la rete neurale (valori centrati intorno allo zero). Per visualizzarle con `matplotlib` bisogna invertire la normalizzazione e riportarle nell'intervallo `[0, 1]`.
- Sopra ogni riquadro stampa `w>0: X/16`, cioè quanti dei 16 keypoint cadono ancora dentro quel ritaglio con peso positivo (ad esempio, se scatta l'augmentation *half-body*, il numero scende perché le gambe escono dal riquadro).

### Cella 4 (Sezione 3) — Training dello Stadio 2 (`ViTPose-Base`) e Ablation
```python
from src.train_pose import train

EXPERIMENTS = [
    ("P1: MSE (COCO, 256)",       "p1_b256_mse_coco"),
    ("P2: OHKM top8 (COCO, 256)", "p2_b256_ohkm_coco"),
    ("P3: vis0=0.5 (COCO, 256)",  "p3_b256_mse_vis0_05"),
    ("P4: MSE 384x288 (COCO)",    "p4_b384_mse_coco"),
]
RUN_TRAINING = ["p4_b384_mse_coco"]
```
- Definisce l'elenco dei 4 esperimenti di *ablation* (confronto scientifico in cui si cambia una variabile alla volta).
- Solo gli esperimenti il cui nome compare nella lista `RUN_TRAINING` vengono effettivamente lanciati tramite `train(exp_name)` (da `src/train_pose.py`, che contiene tutti gli iperparametri in `DEFAULT_CFG` + `EXPERIMENTS`).

### Cella 5 (Sezione 4) — Curve, tabella comparativa e grafico per articolazione
1. Cerca quali esperimenti hanno già un file `outputs/experiments/<nome>/history.csv` e chiama `plot_training_curves(...)` per disegnare affiancate **Training Loss** e **Validation PCKh@0.1** (salvato in `outputs/figures/ablation_curves.png`).
2. Legge `metrics_best.json` di ciascun esperimento completato e costruisce una tabella ordinata dal miglior `PCKh@0.1 (0.6·diag)` al peggiore.
3. Prende il modello risultato primo in classifica e chiama `plot_per_joint_pckh(...)` per mostrare quanto il modello è preciso su ciascuna delle 16 articolazioni (salvato in `outputs/figures/per_joint_best.png`).

---

## 3. Costanti e configurazioni (`constants.py`, `train_pose.py`)

### `src/constants.py`
Contiene tutte le convenzioni fisse che non devono mai cambiare tra un file e l'altro:
- **Percorsi:** `DATA_DIR` (`data/`), `TRAIN_PKL`, `TEST_PKL`, `TRAIN_IMG_DIR`, `TEST_IMG_DIR`, `SPLIT_DIR`, `CHECKPOINT_DIR`, `OUTPUT_DIR`, `SUBMISSION_PATH` (`outputs/281116_280867.json`).
- **Ordine dei 16 keypoint MPII (`KEYPOINT_NAMES`):**
  - `0–5`: gamba destra e sinistra (`0` caviglia dx, `1` ginocchio dx, `2` fianco dx, `3` fianco sx, `4` ginocchio sx, `5` caviglia sx).
  - `6–9`: asse centrale (`6` bacino/pelvis, `7` torace/thorax, `8` collo/upper neck, `9` sommità testa/head top).
  - `10–15`: braccio destro e sinistro (`10` polso dx, `11` gomito dx, `12` spalla dx, `13` spalla sx, `14` gomito sx, `15` polso sx).
- **`FLIP_PAIRS` e `flip_index()`:** quando un'immagine viene specchiata orizzontalmente, ciò che prima era a destra finisce a sinistra! Quindi vanno scambiati gli indici: `(0↔5), (1↔4), (2↔3), (10↔15), (11↔14), (12↔13)`. I punti centrali (`6, 7, 8, 9`) restano al loro posto.
- **`UPPER_BODY_IDS` (`7..15`) e `LOWER_BODY_IDS` (`0..6`):** usati per la *Half-Body augmentation*.
- **`MPII_FROM_COCO`:** tabella di corrispondenza tra i 17 punti del dataset COCO e i 16 punti di MPII. Ci sono **12 articolazioni in comune** (caviglie, ginocchia, fianchi, polsi, gomiti, spalle). I 4 punti centrali esclusivi di MPII (`Pelvis`, `Thorax`, `Upper neck`, `Head top`) non esistono in COCO e vengono inizializzati casualmente per poi essere imparati dal training.
- **`IMAGENET_MEAN` `(0.485, 0.456, 0.406)` e `IMAGENET_STD` `(0.229, 0.224, 0.225)`:** media e deviazione standard RGB standard di ImageNet, usate per normalizzare le immagini prima di darle a ViTPose.

### Configurazione degli esperimenti Stadio 2 (`DEFAULT_CFG` + `EXPERIMENTS` in `src/train_pose.py`)

Invece di moltiplicare file YAML quasi identici, tutti i valori di default stanno in un unico dizionario `DEFAULT_CFG` e ciascun esperimento specifica solo ciò che cambia (`get_cfg(name, **overrides)`):

| Esperimento | Nome in `EXPERIMENTS` | Input (H×W) | Heatmap (H×W) | $\sigma$ | Loss (`loss_topk`) | Peso `vis==0` | Epoche | Batch | LR | Grad Ckpt |
|---|---|---|---|---|---|---|---|---|---|---|
| **P1** (Baseline) | `p1_b256_mse_coco` | `256×192` | `64×48` | `2.0` | `None` (MSE) | `1.0` | `60` | `64` | `5e-4` | `False` |
| **P2** (Loss OHKM) | `p2_b256_ohkm_coco` | `256×192` | `64×48` | `2.0` | **`8` (OHKM)** | `1.0` | `60` | `64` | `5e-4` | `False` |
| **P3** (Occlusi) | `p3_b256_mse_vis0_05` | `256×192` | `64×48` | `2.0` | `None` (MSE) | **`0.5`** | `60` | `64` | `5e-4` | `False` |
| **P4** (Alta ris.) | `p4_b384_mse_coco` | **`384×288`** | **`96×72`** | **`3.0`** | `None` (MSE) | `1.0` | **`50`** | **`32`** | **`3e-4`** | **`True`** |

Nota su **P4**: aumentando la risoluzione di `1.5×`, anche $\sigma$ sale da `2.0` a `3.0` (`2.0 × 1.5`), il batch scende a `32`, il learning rate scala proporzionalmente (`3e-4`) e si attiva `grad_checkpointing=True` per rientrare comodamente nei 12 GB di VRAM.

---

## 4. Stadio 1 — Person Detector YOLO26 (`scripts/train_detector.py` e `src/detector.py`)

### Come funziona `PersonDetector` (`src/detector.py`)
È una classe "involucro" (*wrapper*) attorno al modello `YOLO` della libreria `ultralytics`.
- **`classes=[0]`:** su COCO esistono 80 categorie (auto, cani, sedie...). Qui filtriamo **solo la classe `0` (`person`)**.
- **`imgsz=960`:** ridimensiona il lato lungo dell'immagine a 960 pixel. Più grande è, meglio vede persone lontane o piccole.
- **`max_det=50`:** accetta al massimo 50 persone per immagine.
- **`nms=use_nms` (dettaglio architetturale chiave!):**
  - **Cos'è la NMS (*Non-Maximum Suppression*)?** Quando una rete YOLO scansiona l'immagine, spesso propone **molti rettangoli leggermente spostati attorno alla stessa persona**, ciascuno con un punteggio di confidenza. La NMS ordina i rettangoli dal più sicuro al meno sicuro: tiene il migliore e cancella tutti gli altri che hanno con lui una sovrapposizione (**IoU**) superiore alla soglia `iou`.
  - **Perché `nms=True` su YOLO26?** Di default YOLO26 usa una testa moderna *end-to-end* (`one-to-one`, `nms=False`) che cerca di produrre già un solo box per oggetto senza usare NMS. Tuttavia, nelle foto con persone molto vicine o parzialmente sovrapposte, la testa *one-to-one* può sopprimere una persona vera riducendo la **Recall**. Impostando `nms=True` attiviamo la testa *one-to-many* + NMS classica, che garantisce una Recall più alta.
- **`predict_image` e `predict_images`:** eseguono l'inferenza su una singola immagine o a blocchi (*batch* di 16 immagini per volta, molto più veloce su GPU), estraendo i rettangoli `xyxy` (`[x1, y1, x2, y2]`) e i punteggi `conf`, ordinati per confidenza decrescente.

### Le 3 fasi orchestrate da `scripts/train_detector.py`

Lo script accetta `--mode` tra `zeroshot`, `finetune`, `sweep` oppure `all` (le esegue tutte e tre in fila), lavorando **esclusivamente** sullo split `train/val` ricavato da `train.pkl` (mai `test.pkl`).

#### Fase A — Benchmark Zero-Shot (`--mode zeroshot`)
Prova i pesi pre-addestrati su COCO (`yolo26m.pt` e `yolo26l.pt`) sulla validation, ciascuno con `nms=True` e `nms=False` (4 combinazioni totali), calcola `detection_recall` a `IoU=0.5` e salva la tabella in `outputs/detector/zeroshot_summary.json`.

#### Fase B — Preparazione dataset + Fine-tuning (`--mode finetune`)
1. **Conversione nel formato cartelle di YOLO (`prepare_yolo_dataset`):**
   - Crea `data/yolo_mpii/images/{train,val}` usando **collegamenti simbolici (*symlink*)** alle immagini originali (così non duplica gigabyte su disco!).
   - Crea `data/yolo_mpii/labels/{train,val}` con un file `.txt` per immagine. Ogni riga rappresenta una persona nel formato richiesto da YOLO:
     `0 <cx/W> <cy/H> <bw/W> <bh/H>` (classe `0` e coordinate del centro/dimensioni normalizzate tra `0` e `1`).
   - Scrive il file descrittore `data/yolo_mpii/data.yaml`.
2. **Fine-tuning (`finetune_yolo`):**
   - Parte da `yolo26m.pt` e lo rifinisce per **25 epoche** (`batch=16`, `imgsz=960`, `lr0=1e-3`, scheduler coseno `cos_lr=True`, early stopping `patience=10`).
   - **`freeze=10`:** blocca i primi 10 moduli della backbone (che già sanno estrarre bordi, texture e forme generali) e addestra solo gli strati superiori e la testa di detection.
   - Copia automaticamente il miglior file `best.pt` prodotto in `checkpoints/best_det.pt`.

#### Fase C — Sweep `(conf, iou)` (`--mode sweep`)
- **Sweep efficiente (`sweep_conf_iou`):**
  - Prova `3` valori di `iou_nms` (`0.55, 0.65, 0.75`) × `6` valori di `conf` (`0.05, 0.10, 0.15, 0.20, 0.25, 0.30`) = **18 combinazioni**.
  - **Trucco di ottimizzazione nel codice:** anziché lanciare la GPU 18 volte, per ogni valore di `iou_nms` lancia YOLO **una sola volta** usando la confidenza minima (`conf=0.05`). Poi, in RAM su CPU, filtra i box tenendo solo quelli con `scores >= conf_thr` per ciascuna delle 6 soglie. Riduce i tempi di 6 volte!
  - Ordina la tabella per `recall@0.5` decrescente (e a parità di Recall, per `precision@0.5` decrescente) e salva tutto in `outputs/detector/sweep_conf_iou.csv`.

---

## 5. Ponte Stadio 1 → Stadio 2 e preparazione dati (`dataset.py`, `transforms.py`)

Questa è una delle parti più delicate della Pose Estimation Top-Down: se il ritaglio o la riproiezione sbagliano anche di soli 2–3 pixel, si perdono molti punti di `PCKh@0.1`.

### 5.1 Caricamento dati e Split anti-leakage (`src/dataset.py`)

#### `load_annotations(pkl_path)`
Carica il DataFrame Pandas da `data/train.pkl` e sistema 3 dettagli cruciali:
1. **Keypoint da 1-based a 0-based:** le annotazioni MPII originali arrivano da MATLAB (dove gli indici partono da `1`), mentre Python/OpenCV partono da `0`. Quindi esegue `keypoints - 1.0`.
2. **Bounding box invariati:** i `bbox` nel `.pkl` sono già 0-based, quindi non si sottrae 1.
3. **Coerenza `NaN ↔ vis == -1`:** in MPII ogni keypoint ha una flag di visibilità:
   - `vis = 1` → annotato e **visibile**;
   - `vis = 0` → annotato ma **occluso** (es. dietro un altro arto o un oggetto);
   - `vis = -1` → **non annotato** (coordinate `NaN`).
   Se una coordinata è `NaN`, lo script forza sempre `vis = -1` per coerenza assoluta.

#### `make_split` e `get_split`
- Usa `GroupShuffleSplit(test_size=0.15, random_state=42)` raggruppando per **`vidx`** (l'ID del video da cui proviene il frame).
- **Perché raggruppare per `vidx`?** Se dividessimo casualmente per immagine, due fotogrammi quasi identici dello stesso video finirebbero uno in training e uno in validation (*data leakage* temporale): la validation sembrerebbe artificialmente facilissima e il punteggio non sarebbe affidabile.
- Con il raggruppamento per `vidx`, tutti i frame di uno stesso video stanno o tutti in train (85%) o tutti in val (15%). Due `assert` garantiscono 0 sovrapposizioni.
- Lo split viene salvato una sola volta in `data/splits/split_seed42.json` e poi riutilizzato identico da tutti gli script e tutti gli esperimenti, così il confronto tra `P1`–`P4` è rigorosamente equo.

### 5.2 Ritaglio affine unbiased / UDP (`src/transforms.py`)

#### `bbox_to_center_scale(bbox, aspect_ratio=0.75, padding=1.25)`
1. Calcola centro `(cx, cy)` e dimensioni `(w, h)` del rettangolo della persona.
2. **Preserva l'aspect ratio (proporzioni):** il ritaglio di ViTPose è verticale (`192/256 = 0.75` oppure `288/384 = 0.75`). Se schiacciassimo un box largo in un rettangolo stretto, deformeremmo la persona! Quindi la funzione allarga il lato più corto finché `w / h == 0.75`.
3. **Espansione del +25% (`padding=1.25`):** moltiplica `w` e `h` per `1.25`. Serve a includere un po' di margine attorno a mani, piedi e testa (soprattutto se il box di YOLO è leggermente stretto).

#### `get_affine_transform(center, scale, rot, output_size, flip=False, inv=False)`
Costruisce una **matrice affine `2×3`** che trasforma l'immagine originale nel ritaglio (e allo stesso modo i keypoint) in un unico passaggio matematico, componendo 4 matrici `3×3`:

$$M = T_{\text{dst}} \cdot S \cdot R(\theta) \cdot T_{\text{src}}$$

1. $T_{\text{src}}$: sposta il centro della persona nell'origine `(0, 0)`.
2. $R(\theta)$: ruota attorno all'origine dell'angolo `rot` (in gradi).
3. $S$: ridimensiona la regione alla dimensione target `(out_w, out_h)`.
4. $T_{\text{dst}}$: sposta l'origine al centro del ritaglio finale.
5. (Se `flip=True`): moltiplica a sinistra per la matrice di riflessione orizzontale $x \mapsto (W - 1) - x$.
6. (Se `inv=True`): calcola l'inversa matematica esatta `np.linalg.inv(m)` per fare il percorso opposto (**dal ritaglio/heatmap alla foto originale**).

**Perché si usa `out_w - 1` e `out_h - 1` invece di `out_w` e `out_h` (UDP = *Unbiased Data Processing*)?**
In un'immagine di larghezza `W`, i pixel hanno indici da `0` a `W - 1`, quindi la distanza tra il centro del primo pixel e il centro dell'ultimo pixel è `W - 1` (e il centro esatto è `(W - 1) / 2`).
Usare `W - 1` allinea esattamente le coordinate dei pixel tra immagine di input (`256×192`), heatmap (`64×48`) e flip orizzontale, **eliminando lo sfasamento sistematico di mezzo pixel** tipico delle implementazioni classiche (dove bisognava poi "pezzare" il flip-test con uno shift di 1 pixel!).

#### Altre funzioni in `src/transforms.py`
- `affine_points(points, m)`: applica la matrice `2×3` a un elenco di coordinate `(N, 2)`. I `NaN` restano automaticamente `NaN`.
- `warp_crop(image, m, output_size)`: ritaglia e trasforma l'immagine usando `cv2.warpAffine` con interpolazione bilineare (`INTER_LINEAR`) e riempimento nero `(0, 0, 0)` se il box +25% sborda fuori dai margini della foto.
- `flip_joints_order(joints, vis)`: scambia gli indici destra/sinistra dopo un flip orizzontale.
- `half_body_transform(...)`: con probabilità `50%` seleziona solo i keypoint della parte superiore (`UPPER_BODY_IDS`) e con `50%` quelli della parte inferiore (`LOWER_BODY_IDS`), calcola il rettangolo minimo che li racchiude e ci applica un padding generoso (`1.5`). Insegna alla rete a lavorare anche su persone inquadrate solo a mezzo busto o tagliate dal bordo della foto.
- `sample_augmentation(...)`: estrae da distribuzioni normali (tagliate agli estremi) un fattore di scala in `[0.70, 1.30]`, una rotazione in `[-35°, +35°]` (nel 60% dei casi; nel 40% resta `0°`) e un booleano `flip` (50%).

### 5.3 Generazione delle Heatmap Target (`generate_heatmaps` in `src/transforms.py`)

`generate_heatmaps(joints_hm, weights, heatmap_size, sigma)` crea le **16 heatmap "vere"** (dimensione `64×48` oppure `96×72`):
- Per ciascun keypoint `j` con peso `> 0`, coordinate finite e interne alla heatmap (`0 <= mx <= W-1`, `0 <= my <= H-1`), calcola una **gaussiana 2D centrata esattamente sulle coordinate con la virgola `(mx, my)`**:

$$H_j(x, y) = \exp\!\left(-\frac{(x - m_x)^2 + (y - m_y)^2}{2\sigma^2}\right)$$

- **Dettaglio fondamentale (encoding unbiased/DARK):** `(mx, my)` **NON vengono arrotondati a numeri interi**! Così la campana gaussiana contiene già l'informazione sub-pixel, rendendo esatto il successivo decoding DARK (errore medio ~`0.01 px` verificato nel notebook 01).
- Se un keypoint è `NaN` oppure è uscito fuori dal riquadro (es. per colpa di una rotazione o di `half_body`), il suo `target_weight` viene messo a **`0.0`**, così la loss ignorerà completamente quel canale per quella persona.

### 5.4 Il `PoseDataset` (`src/dataset.py`)
Mette tutto insieme nel metodo `__getitem__(idx)` chiamato dal `DataLoader` per ogni persona:
1. Legge l'immagine RGB (`read_rgb`, convertendo da BGR di OpenCV a RGB).
2. Calcola `(center, scale)` dal bounding box (con `aspect = W/H` e `padding = 1.25`).
3. **Solo se `train=True`:**
   - Con probabilità `30%` (se la persona ha almeno `8` keypoint visibili) applica `half_body_transform`.
   - Campiona `(scala, rotazione, flip)` con `sample_augmentation`.
4. Costruisce due matrici affini coerenti: `m_in` (per il ritaglio immagine, es. `192×256`) e `m_hm` (per le coordinate in heatmap, es. `48×64`). Tutte le trasformazioni geometriche sono fuse in un'unica matrice: **immagine e keypoint non possono mai disallinearsi**.
5. Ritaglia l'immagine (`warp_crop`) e trasforma i keypoint (`affine_points`). Se `flip=True`, scambia gli indici destra/sinistra (`flip_joints_order`).
6. **Solo se `train=True` — Augmentation fotometriche (libreria `Albumentations`):**
   - `ColorJitter` (prob `50%`): varia luminosità, contrasto e saturazione di `±20%`.
   - `CoarseDropout` (prob `30%`): disegna 1 o 2 rettangoli casuali di rumore (10–30% della dimensione del ritaglio) per simulare occlusioni.
7. Assegna i pesi `_weights(vis)`: `1.0` se `vis == 1`, `vis0_weight` (`1.0` o `0.5` in P3) se `vis == 0`, `0.0` se `vis == -1`.
8. Chiama `generate_heatmaps` e calcola anche la matrice inversa `inv_hm` (usata poi in validazione per riportare le predizioni sulla foto originale).
9. Restituisce un dizionario con:
   - `"image"`: tensore PyTorch `(3, H, W)` normalizzato con media/std ImageNet;
   - `"target"`: 16 heatmap target `(16, H_hm, W_hm)`;
   - `"target_weight"`: pesi `(16,)`;
   - `"inv_hm"`: matrice inversa `(2, 3)`;
   - `"index"`: indice della riga nel DataFrame.

---

## 6. Stadio 2 — Architettura ViTPose-Base (`src/models.py`)

Il modulo contiene solo **2 classi** (`SimpleDecoder` e `ViTPose`) e una factory (`build_model`): usa direttamente la backbone `VitPoseBackbone` di Hugging Face (`transformers`) abbinata al nostro decoder deconvoluzionale a 16 canali, senza alcuna dipendenza da `mmpose`/`mmcv`.

### 6.1 Backbone: `VitPoseBackbone` (`ViT-B/16` di Hugging Face)
Un Vision Transformer vede il ritaglio come una sequenza di tasselli quadrati (**patch**) invece di usare solo convoluzioni classiche:

1. **Patch Embedding:** `Conv2d(3 → 768, kernel=16, stride=16, padding=2)` divide il ritaglio in patch `16×16` e trasforma ogni patch in un vettore numerico di lunghezza **`768`**:
   - Con input `256×192` ottiene **`16 × 12 = 192` token**;
   - Con input `384×288` (P4) ottiene **`24 × 18 = 432` token**.
2. **Position Embedding:** aggiunge a ogni token le "coordinate spaziali" apprese. Se `input_size` è diverso da `(256, 192)`, `_resized_pos_embed` interpola bicubicamente la griglia dei position embedding (es. `16×12 → 24×18`).
3. **12 Blocchi Transformer:** ogni blocco applica Multi-Head Self-Attention (12 teste da 64 dimensioni: ogni parte dell'immagine comunica direttamente con tutte le altre, es. polso ↔ gomito ↔ spalla) e un MLP con `GELU`, con connessioni residue e `LayerNorm`.
   - **Gradient Checkpointing (`grad_checkpointing=True` in P4):** attivato tramite `backbone.gradient_checkpointing_enable()`, ricalcola le attivazioni durante il backward riducendo drasticamente l'uso di VRAM a `384×288`.
4. **Ritorno a griglia 2D (in `ViTPose.forward`):** rimodella la sequenza `(B, N, 768)` in una feature map spaziale `(B, 768, H/16, W/16)`.

### 6.2 Decoder: `SimpleDecoder`
Trasforma la feature map `(B, 768, 16, 12)` nelle 16 heatmap finali `(B, 16, 64, 48)` (o `96×72` in P4):
1. **`deconv1` + `batchnorm1` + `ReLU`:** `ConvTranspose2d(768 → 256, kernel=4, stride=2, padding=1)` → raddoppia altezza e larghezza (`16×12 → 32×24`).
2. **`deconv2` + `batchnorm2` + `ReLU`:** `ConvTranspose2d(256 → 256, kernel=4, stride=2, padding=1)` → raddoppia ancora (`32×24 → 64×48`).
3. **`conv`:** `Conv2d(256 → 16, kernel=1)` → proietta i 256 canali nelle **16 heatmap MPII**.

I nomi dei layer (`deconv1`, `batchnorm1`, `deconv2`, `batchnorm2`, `conv`) sono identici a quelli del checkpoint Hugging Face, permettendo un caricamento diretto con `load_state_dict`.

### 6.3 Transfer Learning da COCO-pose (`build_model`)
1. Carica `usyd-community/vitpose-base` (ViTPose-B pre-addestrato su COCO con decoder classico).
2. Copia tutti i pesi della backbone (interpolando i position embedding se serve per `384×288`) e i due strati di deconvoluzione del decoder.
3. **Adattamento dell'ultimo layer (17 canali COCO → 16 canali MPII):** copia i pesi dei **12 keypoint in comune** (`MPII_FROM_COCO`), lasciando i 4 punti centrali specifici di MPII (`Pelvis`, `Thorax`, `Upper neck`, `Head top`) inizializzati con pesi piccoli (`std=0.001`) pronti al fine-tuning.

---

## 7. Funzione di errore / Loss (`src/losses.py`)

Un'unica classe `JointsMSELoss(topk=None)` confronta le 16 heatmap predette `pred` con le 16 heatmap vere `target`, pesandole con `weight` (`target_weight`):

Per ogni persona `b` e ogni keypoint `k`, calcola in **`float32`** la media dell'errore quadratico su tutti i pixel della heatmap, moltiplicata per `0.5` e per il peso `w_{b,k}`:

$$L_{b,k} = \frac{1}{2} \cdot w_{b,k} \cdot \frac{1}{H_{\text{hm}} W_{\text{hm}}} \sum_{x, y} \big(\hat{H}_{b,k}(x, y) - H_{b,k}(x, y)\big)^2$$

- **`topk=None` (MSE standard — usato in P1, P3, P4):** fa la media su tutto il batch e su tutti i 16 keypoint. I punti non annotati (`w = 0`) non contribuiscono al gradiente.
- **`topk=8` (OHKM = *Online Hard Keypoint Mining* — usato in P2):** per ogni persona seleziona con `torch.topk(..., k=8)` **solo gli 8 keypoint con l'errore più grande** e fa la media solo su quelli, concentrando i gradienti sulle articolazioni difficili (polsi, caviglie, giunti occlusi).

---

## 8. Ciclo di addestramento dello Stadio 2 (`src/train_pose.py`)

La funzione `train(name, full_train=False, resume=None, **overrides)` gestisce l'intero addestramento. Ecco ogni passaggio in ordine:

### Preparazione iniziale
1. **Riproducibilità e cartelle:** costruisce `cfg = get_cfg(name, **overrides)`, imposta il seed (`42`), sceglie la GPU, crea `outputs/experiments/<exp_name>/` e salva una copia di `config.json`.
2. **Dataset e `DataLoader`:** carica `train.pkl`, applica lo split fisso `split_seed42.json`, istanzia `train_ds` (`train=True`, con augmentation) e `val_ds` (`train=False`, senza augmentation).
   - `shuffle=True` e `drop_last=True` sul `train_loader` (mescola gli esempi a ogni epoca e scarta l'ultimo mini-batch incompleto per stabilità di BatchNorm).
   - `num_workers=8`, `pin_memory=True`, `persistent_workers=True`: carica e augmenta le immagini in parallelo su CPU mentre la GPU calcola.
3. **Modello, Loss e Ottimizzatore:**
   - Crea `ViTPose` con `build_model(cfg["input_size"], pretrained=True, grad_checkpointing=cfg["grad_checkpointing"])`.
   - Crea la loss con `JointsMSELoss(cfg["loss_topk"])`.
   - Crea **`AdamW`** (`weight_decay=0.05`) con **2 gruppi di learning rate**:
     - `model.backbone`: `lr × 0.2` (`backbone_lr_mult = 0.2`) per adattare delicatamente i pesi pre-addestrati COCO;
     - `model.head`: `lr × 1.0` pieno per far convergere rapidamente il decoder e i 4 canali nuovi di MPII.
4. **Precisione mista (`AMP bfloat16`):**
   - Su GPU NVIDIA attiva `torch.autocast(..., dtype=torch.bfloat16)`. `bfloat16` ha lo stesso intervallo dinamico di `float32`, quindi **non ha bisogno di `GradScaler`**.
5. **Ripresa opzionale (`resume`):** se viene passato `last.pt`, ricarica modello, stato di AdamW, epoca e miglior punteggio precedente.

### Scheduler del Learning Rate (`_lr_factor`)
Ad **ogni singolo passo (batch)**, aggiorna il learning rate di entrambi i gruppi (`lr * lr_scale * factor`) seguendo due fasi:
1. **Warmup lineare (primi `500` step):** fa salire dolcemente il LR da `~0` fino al valore pieno, evitando scossoni iniziali ai pesi pre-addestrati.
2. **Cosine Annealing (dal passo `500` fino alla fine):** fa scendere il LR lungo un coseno fino all'`1%` del valore iniziale (`min_lr_ratio = 0.01`).

### Il loop di ogni epoca
Per ciascuna epoca (`1..epochs`):
1. **`model.train()`** (attiva `BatchNorm` in modalità training).
2. Per ogni batch: aggiorna il LR, sposta i tensori su GPU (`non_blocking=True`), `optimizer.zero_grad(set_to_none=True)`, **Forward** in `bfloat16`, **Backward** (`loss.backward()`), **Gradient Clipping (`1.0`)** e **`optimizer.step()`**.
3. **Valutazione ogni 2 epoche (`eval_every = 2`) e all'ultima epoca (`evaluate_pose_oracle`):**
   - Passa a `model.eval()` con `@torch.no_grad()`.
   - Esegue la predizione su tutto il `val_loader` usando **i bounding box Ground Truth** (valutazione **"oracle"**, così misuriamo la sola qualità dello Stadio 2 senza errori del detector).
   - Applica `predict_heatmaps` (**Flip-Test**), `decode_heatmaps` (**DARK**), `hm_to_original` e `evaluate(...)`.
   - **Checkpointing automatico:** se `pckh@0.1_hf0.6` batte `best_score`, salva `checkpoints/<exp_name>_best.pt` e `outputs/experiments/<exp_name>/metrics_best.json`.
4. **Log e sicurezza:** appende una riga a `history.csv` e salva `last.pt`.

---

## 9. Decoding sub-pixel DARK e Flip-Test (`src/decoding.py`)

Una volta che ViTPose ha prodotto le 16 heatmap `(B, 16, H_hm, W_hm)`, come passiamo alle coordinate `(x, y)` finali nella foto originale?

### 1. `predict_heatmaps` (Inferenza + Flip-Test)
- Esegue `hm = model(images)`.
- Se `flip_test=True`:
  1. Specchia orizzontalmente il batch di ritagli: `torch.flip(images, dims=[3])`.
  2. Li passa al modello ottenendo `hm_f`.
  3. Rispecchia le heatmap predette (`torch.flip(hm_f, dims=[3])`) e **riordina i canali destra/sinistra** con `[:, flip_index()]`.
  4. Fa la media: `hm = 0.5 * (hm + hm_f)`.
- Grazie alla trasformazione **UDP** descritta al punto 5.2, il flip dell'immagine e il flip della heatmap corrispondono al millesimo di pixel, senza bisogno di shift artificiali.

### 2. `decode_heatmaps` (2 metodi a confronto)
Parte sempre da `get_max_preds`, che trova per ogni canale il pixel intero `(px, py)` col valore massimo (`argmax`) e il suo valore `maxval` (usato come punteggio di confidenza del keypoint). Poi sceglie fra:
- **`"argmax"`:** restituisce direttamente `(px, py)` intero. Veloce, ma paga un forte errore di quantizzazione (ogni passo di 1 pixel in una heatmap `64×48` corrisponde a `4` pixel nel ritaglio e spesso molti di più nella foto originale!).
- **`"dark"` (Distribution-Aware Coordinate Representation of Keypoint, CVPR 2020 — il metodo principale del progetto):**
  1. **Modulazione gaussiana (`gaussian_modulation`):** applica un blur gaussiano `11×11` (preservando il massimo originale) per "lisciare" eventuali piccole irregolarità rumorose della heatmap e renderla più simile a una vera campana gaussiana.
  2. **Passaggio al logaritmo:** prende $L(x, y) = \ln(\max(H(x, y), 10^{-10}))$. Perché? Perché il logaritmo di una gaussiana $\exp\big(-\frac{\|p - \mu\|^2}{2\sigma^2}\big)$ è una **parabola quadratica perfetta** il cui vertice coincide esattamente con il vero centro sub-pixel $\mu$!
  3. **Sviluppo di Taylor al 2° ordine (`_taylor`):** nel pixel massimo intero $m = (p_x, p_y)$, calcola il gradiente $\nabla L = [d_x, d_y]^T$ e la matrice Hessiana (derivate seconde) $\mathcal{H} = \begin{pmatrix} d_{xx} & d_{xy} \\ d_{xy} & d_{yy} \end{pmatrix}$ tramite differenze finite sui pixel vicini. Il punto stazionario della parabola è:
     $$\mu = m - \mathcal{H}^{-1} \nabla L$$
     Con una guardia di sicurezza (`|offset| < 1.5`) per ignorare eventuali derivate degenerate dovute al rumore.

### 3. `hm_to_original`
Prende le coordinate sub-pixel nella heatmap `coords_hm` e applica `affine_points(coords_hm[i], inv_mats[i])` usando la matrice inversa `inv_hm` salvata dal dataset. Il risultato sono le coordinate `(x, y)` finali nel sistema di riferimento della foto originale.

---

## 10. Metriche ufficiali: Recall@0.5 e PCKh@0.1 (`src/metrics.py`)

### 1. `box_iou(a, b)`
Calcola in forma vettorizzata la matrice delle **IoU** (*Intersection over Union*) tra tutti gli `N` box Ground Truth e tutti gli `M` box predetti:
$$\text{IoU}(A, B) = \frac{\text{Area}(A \cap B)}{\text{Area}(A) + \text{Area}(B) - \text{Area}(A \cap B)}$$

### 2. `match_boxes(gt_boxes, pred_boxes, iou_thr=0.5)`
Abbina ogni persona vera (GT) a **al massimo una** persona predetta (matching **one-to-one greedy**):
1. Prende tutte le coppie `(gt, pred)` che hanno `IoU >= 0.5`.
2. Le ordina dalla IoU più alta alla più bassa.
3. Scorre la lista: se né quel GT né quella predizione sono già stati abbinati, li abbina definitivamente. In questo modo due box predetti non possono "farsi credito" sulla stessa persona vera.

### 3. `detection_recall`
Calcola su tutto il set di immagini:
- **`recall`** (`Recall@0.5`): $\frac{\text{n° persone GT matchate}}{\text{n° totale persone GT}}$ (sbarramento progetto ≥ `0.80`, target > `0.92`).
- **`precision`** (`Precision@0.5`): $\frac{\text{n° persone GT matchate}}{\text{n° totale box predetti}}$.
- **`boxes_per_img`**: numero medio di persone predette per immagine.

### 4. `head_size` ed `evaluate` (Calcolo di `PCKh@0.1`)
- **`head_size(head_bbox, head_factor=0.6)`:** calcola la diagonale del rettangolo della testa e la moltiplica per `head_factor` (`0.6` nello standard MPII ufficiale; lo script calcola per completezza anche `1.0`):
  $$d_{\text{head}} = 0.6 \cdot \sqrt{(x_2 - x_1)^2 + (y_2 - y_1)^2}$$
- **Formula di `PCKh@0.1` per singola persona (istanza):**
  Per ogni persona GT, considera solo gli `N` keypoint effettivamente annotati (`vis != -1`).
  - Se la persona è stata trovata dal detector, calcola la distanza euclidea $\|\hat{k}_j - k_j\|_2$ tra ogni punto predetto e quello vero; un punto è **corretto** se $\frac{\|\hat{k}_j - k_j\|_2}{d_{\text{head}}} < 0.1$.
  - Se la persona **non** è stata trovata dal detector, tutte le distanze vengono poste a `∞`, quindi quella persona riceve punteggio **`0`** (**modalità strict**).
- **`evaluate` restituisce:**
  1. **`pckh@0.1_hf0.6` (ufficiale, 0.6 × diagonale):** media del punteggio di ogni persona (incluse quelle mancate dal detector, che valgono `0`).
  2. **`pckh@0.1_hf1` (1.0 × diagonale):** stessa formula senza fattore 0.6.
  3. **`per_joint_hf0.6`:** dizionario con l'accuratezza separata di ciascuna delle 16 articolazioni.

---

## 11. Visualizzazione e grafici (`src/visualize.py`)

Le due funzioni richiamate alla fine di `02_train_pipeline.ipynb` sono:

- **`plot_training_curves(exp_dirs, save_path)`:**
  Legge il file `history.csv` di ogni esperimento completato e disegna due grafici affiancati:
  - A sinistra: `train_loss` per epoca (deve scendere progressivamente e stabilizzarsi).
  - A destra: `pckh@0.1_hf0.6` sulla validation (misurato ogni 2 epoche), con due linee tratteggiate orizzontali per **Baseline-1 (`0.34`)** e **Baseline-2 (`0.38`)**.
- **`plot_per_joint_pckh(per_joint, title, save_path)`:**
  Disegna un istogramma con una barra per ciascuno dei 16 keypoint MPII (scala `0.0–1.0` con il numero stampato sopra ogni barra), permettendo di identificare subito le articolazioni più facili (testa, collo, torace) e quelle più difficili (fianchi, bacino, caviglie).

*(Le altre due funzioni del modulo, `draw_pose` e `plot_gt_vs_pred`, servono invece per disegnare gli scheletri colorati — blu lato destro, arancio lato sinistro, verde centro — usati nei notebook 01 e 03.)*

---

## 12. Mappa completa dei file generati

Dopo l'esecuzione del notebook `02_train_pipeline.ipynb` (e del fix sullo Stadio 1), sul disco vengono creati questi file:

```text
data/
├── splits/split_seed42.json              # Split 85/15 anti-leakage per vidx
└── yolo_mpii/                            # Dataset convertito per YOLO (immagini symlink + label)

runs/detect/runs/detector/yolo26m_mpii/   # Log, grafici e pesi di Ultralytics del fine-tuning YOLO26

checkpoints/
├── best_det.pt                           # Miglior detector YOLO26 (Stadio 1)
└── <exp_name>_best.pt                    # Miglior ViTPose per ogni esperimento (es. p1_b256_mse_coco_best.pt)

outputs/
├── detector/
│   ├── zeroshot_summary.json             # Benchmark zero-shot yolo26m/l (nms True vs False)
│   └── sweep_conf_iou.csv                # Tabella completa sweep 18 combinazioni (conf, iou)
├── experiments/<exp_name>/
│   ├── config.json                       # Copia esatta della configurazione usata
│   ├── history.csv                       # Loss, LR e PCKh epoca per epoca
│   ├── metrics_best.json                 # Metriche dettagliate (incluso per articolazione) del best checkpoint
│   └── last.pt                           # Ultimo stato (modello + optimizer) per eventuale resume
└── figures/
    ├── yolo_sweep.png                    # Grafico dello sweep conf/iou
    ├── ablation_curves.png               # Confronto curve loss e PCKh degli esperimenti
    └── per_joint_best.png                # PCKh@0.1 per ciascuna delle 16 articolazioni
```

---

## 13. Glossario rapido dei termini tecnici

| Termine | Significato in parole semplici |
|---|---|
| **Top-Down** | Pipeline a 2 stadi: prima trova le persone (box), poi stima la posa dentro ogni ritaglio. |
| **Bounding Box (`bbox`)** | Rettangolo `[x1, y1, x2, y2]` che racchiude una persona. |
| **Ground Truth (`GT`)** | Le etichette "vere" annotate a mano nel dataset. |
| **IoU** | *Intersection over Union*: misura da `0` a `1` quanto si sovrappongono due rettangoli. |
| **NMS** | *Non-Maximum Suppression*: elimina i rettangoli duplicati troppo sovrapposti attorno alla stessa persona. |
| **Recall@0.5** | Percentuale di persone vere trovate dal detector (con `IoU ≥ 0.5`). |
| **Precision@0.5** | Percentuale di box predetti che corrispondono a una persona annotata. |
| **Zero-Shot** | Provare un modello pre-addestrato su un nuovo dataset senza addestrarlo prima. |
| **Fine-Tuning** | Partire da un modello già pre-addestrato e rifinirlo sul nostro dataset specifico. |
| **Data Leakage** | Errore metodologico in cui dati quasi identici (es. frame dello stesso video) finiscono sia in train sia in val. |
| **UDP** | *Unbiased Data Processing*: convenzione matematica (`W-1`, `H-1`) che elimina lo sfasamento di mezzo pixel nei ritagli e nei flip. |
| **Data Augmentation** | Modifiche casuali alle immagini in training (rotazione, scala, flip, colori, cutout) per evitare l'overfitting. |
| **Heatmap** | Mappa di probabilità 2D (1 per articolazione) con una campana gaussiana centrata sulla posizione del keypoint. |
| **ViT / Patch / Token** | *Vision Transformer*: rete che divide l'immagine in quadratini (*patch*), li trasforma in vettori (*token*) e li mette in relazione con la Self-Attention. |
| **Warmup + Cosine Annealing** | Il LR sale gradualmente all'inizio (500 step) e poi scende dolcemente a forma di coseno fino alla fine. |
| **AMP (`bfloat16`)** | Calcolo a precisione mista a 16 bit su GPU: più veloce e meno VRAM senza perdere stabilità. |
| **Gradient Clipping** | Taglia i gradienti troppo grandi (sopra `1.0`) per mantenere stabile il training. |
| **Gradient Checkpointing** | Scambia un po' di tempo di calcolo per risparmiare molta memoria GPU (usato a `384×288`). |
| **MSE / OHKM** | Funzioni di errore: MSE fa la media su tutti i 16 punti, OHKM solo sugli 8 più difficili. |
| **Flip-Test (TTA)** | Media delle predizioni su immagine normale e immagine specchiata durante la valutazione. |
| **DARK** | Decoding sub-pixel basato su blur gaussiano + logaritmo + sviluppo di Taylor al 2° ordine. |
| **PCKh@0.1** | Percentuale di keypoint predetti entro il `10%` della misura della testa (`0.6 × diagonale`) dal punto vero. |
| **Valutazione Oracle** | Valutazione dello Stadio 2 usando i box perfetti GT (senza errori del detector). |
| **Ablation Study** | Serie di esperimenti in cui si cambia una singola scelta alla volta per misurarne l'effetto reale. |
