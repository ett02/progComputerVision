# Analisi della Traccia e Guida Domanda-Risposta

Documento di confronto tra la traccia ufficiale ([tracciaprogetto2026.pdf](tracciaprogetto2026.pdf)) e la nostra implementazione, seguito da un **repertorio completo di Domande e Risposte** su tutte le scelte progettuali, i parametri, la matematica e gli argomenti di valutazione.

---

## Parte 1 — Confronto: Requisiti della Traccia vs Nostro Progetto

| Requisito / Suggerimento nella traccia (Slide) | Cosa abbiamo realizzato | Stato |
|---|---|---|
| **Task:** Multi-person 2D Pose Estimation combinando *object detection* e *pose estimation* (Slide 2, 11–12) | Pipeline Top-Down a 2 stadi (`PersonDetector` YOLO26m + ponte affine UDP + `VitPoseForPoseEstimation` + DARK + Flip-Test) in `src/pipeline.py` (`TopDownPipeline`). | ✅ Completo |
| **Test set mai usato in training** (Slide 5) | Guardrail espliciti `assert "test" not in str(img_dir)` in `PoseDataset` e `prepare_yolo_dataset`. `test.pkl` viene letto solo in `load_test_annotations_names()` per estrarre i 4.464 nomi file. | ✅ Completo |
| **Keypoint 1-based → 0-based; bbox già 0-based; predizioni 0-based** (Slide 7) | `load_annotations()` in `src/dataset.py` sottrae `1.0` ai soli `keypoints` e lascia invariati i `bbox`. Tutte le predizioni e il JSON finale sono 0-based. | ✅ Completo |
| **Gestione visibilità (`1`, `0`, `-1`/NaN)** (Slide 7) | Coerenza forzata `NaN → vis = -1`. In training `vis == -1` ha peso `0` (nessun gradiente), `vis ∈ {0, 1}` hanno peso `1`. In valutazione `vis == -1` è escluso da `PCKh@0.1`. | ✅ Completo |
| **Split di validation disgiunto per `vidx`** (Slide 8) | `get_split()` usa `GroupShuffleSplit(test_size=0.15, random_state=42)` raggruppato per `vidx` → `1.603` video in train, `284` in val (`0` video/immagini condivisi, verificato da `assert` e `pytest`). | ✅ Completo |
| **Ordine immutabile dei 16 keypoint e connessioni `SKELETON`** (Slide 9–10) | `KEYPOINT_NAMES` e `SKELETON` in `src/constants.py` sono identici alla traccia. | ✅ Completo |
| **Scelta modello, personalizzazione, modelli semplici vs complessi** (Slide 11–14) | Confronto zero-shot `yolo26m` vs `yolo26l` e `nms=True` vs `False`; fine-tuning di `yolo26m` (`freeze=10`); personalizzazione di `VitPoseForPoseEstimation` (COCO 17 → MPII 16, interpolazione `pos_embed` per `384×288`); confronto `P1` (`256×192`) vs `P4` (`384×288`). | ✅ Implementato *(eseguire `P4` sul codice aggiornato)* |
| **«Arricchimento» del dataset di training** (Slide 13–14) | Data Augmentation geometrica + fotometrica in `PoseDataset` (Half-Body, scala, rotazione, flip con scambio destra/sinistra, ColorJitter, CoarseDropout) + Transfer Learning da COCO-pose. | ✅ Completo |
| **Tuning parametri, salvataggio stato, analisi della loss** (Slide 13–14) | Sweep a griglia `(conf, iou)` per YOLO; salvataggio automatico di `<exp>_best.pt` e `last.pt` (con stato optimizer per resume); `pose_mse_loss` mascherata in `float32` + curva `train_loss` in `history.csv`. | ✅ Completo |
| **Analisi qualitativa e degli errori** (Slide 14–15) | Grafico `PCKh@0.1` per singola articolazione nel Notebook 02 + salvataggio automatico delle 6 immagini migliori e 6 peggiori affiancate (GT vs Pred) nel Notebook 03 (`outputs/qualitative/`). | ✅ Implementato *(eseguire Notebook 03 dopo `P4`)* |
| **Metriche ufficiali: `Recall@0.5 ≥ 0.80` e `PCKh@0.1` (`0.34` / `0.38`)** (Slide 17–20) | Stadio 1: `Recall@0.5 = 0.9981` (ampio margine sullo sbarramento `0.80`). Stadio 2: già superato `0.40` con la sola baseline `256×192`; con `P4` (`384×288`) puntiamo ancora più in alto nella fascia bonus `18–20`. | 📌 Completare run `P4` + val end-to-end in Notebook 03 |
| **Deliverable finali:** notebook training + test, sorgenti, dump pesi, `281116_280867.json`, presentazione (Slide 15–16, 21) | Notebook `01`/`02`/`03`, `src/`, `checkpoints/best_det.pt`, validatore schema `validate_predictions`. Da completare prima della consegna: `checkpoints/p4_b384_mse_coco_best.pt`, `outputs/281116_280867.json` (dal Notebook 03) e le slide di presentazione. | 📌 Ultimi 2 step prima della consegna |

---

## Parte 2 — Domande e Risposte per l'Orale

### A. Architettura e Scelta dei Modelli

#### Q1. Perché avete scelto un approccio **Top-Down** invece di un approccio **Bottom-Up** o **Single-Stage** (es. YOLO-Pose)?
**Risposta:**  
Nell'approccio **Top-Down** prima troviamo ogni persona con un detector (`YOLO26`) e poi stimiamo i 16 keypoint dentro il ritaglio di ciascuna persona con una rete dedicata (`ViTPose-Base`).
- **Vantaggio decisivo per questo progetto:** la metrica `PCKh@0.1` ha una soglia severissima (mediana **`7,54 px`** sulla foto intera). Un approccio Bottom-Up o Single-Stage lavora sull'immagine intera, dove una persona lontana può occupare pochi pixel; invece il Top-Down **normalizza ogni persona alla stessa risoluzione alta** (`256×192` o `384×288`), garantendo la massima precisione di localizzazione anche su persone piccole o parzialmente sovrapposte.
- Inoltre, nel dataset MPII le immagini contengono al massimo 1–3 persone annotate (media ~1,3), quindi il costo computazionale del Top-Down (che scala linearmente col numero di persone) resta bassissimo.

#### Q2. Perché avete scelto **YOLO26m** come Object Detector e non `yolo26l` o un detector a due stadi come Faster R-CNN?
**Risposta:**  
- **YOLO26** è un detector moderno a singolo stadio, molto più veloce di Faster R-CNN e con ottima accuratezza sulla classe `person` di COCO.
- Nel benchmark **zero-shot** sul nostro validation set abbiamo confrontato `yolo26m` (medium) e `yolo26l` (large): `yolo26m` con `nms=True` raggiunge già `Recall@0.5 = 0.9962` contro `0.9966` di `yolo26l` (differenza trascurabile di `0.0004`), ma ha meno parametri, occupa meno VRAM ed è più rapido sia nel fine-tuning sia in inferenza.
- Dopo 25 epoche di fine-tuning su MPII, `yolo26m` sale a **`Recall@0.5 = 0.9981`** (trova 2.081 persone su 2.085, mancandone solo 4) riducendo i box medi per immagine da `4.01` a `2.58`.

#### Q3. Cos'è la **NMS** e perché su YOLO26 avete imposto `nms=True` invece del default `nms=False`?
**Risposta:**  
- Quando un detector cerca una persona, genera spesso molti riquadri quasi sovrapposti attorno allo stesso soggetto. La **NMS (*Non-Maximum Suppression*)** ordina i box per confidenza decrescente, tiene il migliore e scarta i duplicati la cui sovrapposizione (**IoU**) supera la soglia `iou_nms`.
- YOLO26 di default utilizza una testa *end-to-end* (`one-to-one`, `nms=False`) pensata per emettere già un solo box per oggetto senza NMS. Tuttavia, nelle scene con persone vicine o parzialmente sovrapposte (tipiche di MPII), la testa *one-to-one* può sopprimere una persona vera abbassando la **Recall**.
- Impostando **`nms=True`** riattiviamo la testa classica `one-to-many` + NMS, che nei nostri test zero-shot ha dato Recall più alta sia su `yolo26m` (`0.9962` vs `0.9928`) sia su `yolo26l` (`0.9966` vs `0.9957`).

#### Q4. Perché avete scelto **ViTPose-Base (`VitPoseForPoseEstimation`)** invece di una CNN classica (es. ResNet / SimpleBaseline o HRNet)?
**Risposta:**  
- **ViTPose-Base** usa una backbone **Vision Transformer (`ViT-B/16`)**: divide il ritaglio in patch `16×16` e applica 12 blocchi di **Self-Attention globale**.
- A differenza delle convoluzioni classiche (che hanno un campo recettivo locale e devono impilare molti strati per vedere l'intero corpo), la Self-Attention mette subito in relazione **tutte le parti del corpo tra loro**: ad esempio, la posizione di spalle, gomiti e ginocchia aiuta a inferire correttamente anche articolazioni parzialmente occluse (`vis == 0`).
- Inoltre, importando direttamente `VitPoseForPoseEstimation` da Hugging Face (`usyd-community/vitpose-base`, con decoder classico `2× ConvTranspose2d + BatchNorm + ReLU + Conv 1×1`), otteniamo una pipeline pulita, standard e facilmente riproducibile, partendo da pesi già pre-addestrati su centinaia di migliaia di pose umane (COCO-pose).

#### Q5. Come avete personalizzato `VitPoseForPoseEstimation` per il dataset MPII?
**Risposta:**  
Tre adattamenti mirati in `src/models.py` (`build_model`):
1. **Transfer Learning parziale dell'ultimo layer (17 → 16 canali):** COCO ha 17 keypoint, MPII ne ha 16 con un ordine diverso. Sostituiamo l'ultimo strato `head.conv` con 16 canali (etichettati con `KEYPOINT_NAMES`) e **copiamo direttamente i pesi dei 12 giunti in comune** (`MPII_FROM_COCO`: caviglie, ginocchia, fianchi, polsi, gomiti, spalle). Solo i 4 giunti centrali specifici di MPII (`Pelvis`, `Thorax`, `Upper neck`, `Head top`) partono da una piccola inizializzazione casuale (`std = 0.001`) e vengono appresi dal fine-tuning.
2. **Adattamento alla risoluzione `384×288` (`P4`):** i pesi COCO sono nativi a `256×192` (griglia `16×12 = 192` patch). Per `384×288` (griglia `24×18 = 432` patch), interpoliamo bicubicamente i `position_embeddings` da `16×12` a `24×18` preservando lo slot `0`.
3. **Gradient Checkpointing in `P4`:** attivato sulla backbone ViT per rientrare comodamente nei 12 GB di VRAM della GPU anche con `432` token.

#### Q6. Perché confrontate `P1` (`256×192`) e `P4` (`384×288`)?
**Risposta:**  
Per valutare il compromesso tra **modello più leggero/veloce** (`P1`: heatmap `64×48`, 192 token, batch 64) e **modello ad alta risoluzione** (`P4`: heatmap `96×72`, 432 token, `2,25×` più dettaglio spaziale). Poiché `PCKh@0.1` penalizza errori superiori a ~7,5 pixel, aumentare la risoluzione delle heatmap riduce drasticamente l'errore di localizzazione fine (scalando coerentemente $\sigma$ da `2.0` a `3.0` e il learning rate da `5e-4` a `3e-4` col batch dimezzato a `32`).

---

### B. Dataset, Preprocessing e Integrità dei Dati

#### Q7. Come avete gestito le coordinate 1-based / 0-based e le etichette di visibilità?
**Risposta:**  
- In `load_annotations()` (`src/dataset.py`), i `keypoints` di `train.pkl` (estratti da MATLAB, 1-based) vengono convertiti in **0-based** sottraendo `1.0` una sola volta al caricamento.
- I `bbox` sono già 0-based (come specificato dalla traccia) e non vengono modificati.
- Per la visibilità: forziamo sempre `visibility = -1` dove una coordinata è `NaN`. In training i punti `vis == 1` (visibili) e `vis == 0` (occlusi ma annotati) hanno peso `1.0`, mentre `vis == -1` ha peso `0.0` (ignorato dalla loss e dalla metrica).
- Anche tutte le predizioni salvate in `281116_280867.json` sono in coordinate **0-based** rispetto all'immagine originale.

#### Q8. Perché avete creato lo split train/validation raggruppando per `vidx`?
**Risposta:**  
Le immagini di MPII sono fotogrammi estratti da video YouTube: fotogrammi dello stesso video (`vidx`) hanno sfondo, illuminazione e persone quasi identiche. Uno split casuale per immagine causerebbe **data leakage temporale**, gonfiando artificialmente le metriche di validation.  
Usando `GroupShuffleSplit(test_size=0.15, random_state=42)` su `vidx` otteniamo `1.603` video in train (`11.728` persone, `9.014` immagini) e `284` video in validation (`2.085` persone, `1.524` immagini) con **zero video e zero immagini in comune** (verificato da `assert` e da un test automatico `pytest`). Lo stesso file `split_seed42.json` è condiviso tra Stadio 1 e Stadio 2.

#### Q9. Come garantite che il test set non venga mai usato in training?
**Risposta:**  
1. `train_detector.py` / `detector.py` e `train_pose.py` caricano esclusivamente `TRAIN_PKL` e `TRAIN_IMG_DIR`.
2. Sia `PoseDataset` (con `train=True`) sia `prepare_yolo_dataset` hanno un `assert "test" not in str(img_dir)` che blocca l'esecuzione se qualcuno provasse a passare la cartella di test.
3. `test.pkl` viene toccato solo alla fine nel Notebook 03 tramite `load_test_annotations_names()`, che estrae unicamente l'elenco ordinato dei 4.464 nomi file da predire.

---

### C. Ponte Stadio 1 → Stadio 2, Heatmap, UDP e DARK

#### Q10. Come passate dal bounding box trovato da YOLO al ritaglio dato in ingresso a ViTPose?
**Risposta:**  
Tramite la funzione condivisa `crop_person()` (usata identica in training e in inferenza):
1. `bbox_to_center_scale()` calcola centro `(cx, cy)` e dimensioni `(w, h)`, allarga il lato corto per mantenere l'**aspect ratio fisso `0.75`** (`192/256` = `288/384`, evitando di deformare la persona) ed espande entrambi i lati del **`+25%` (`padding = 1.25`)** per includere contesto attorno a mani, piedi e testa.
2. `get_affine_transform()` costruisce una matrice affine `2×3` come composizione esplicita $M = T_{\text{dst}} \cdot S \cdot R(\theta) \cdot T_{\text{src}}$ (più eventuale flip).
3. `warp_crop()` applica `cv2.warpAffine` con interpolazione bilineare e padding nero automatico se il `+25%` esce dai bordi della foto.
4. La trasformazione inversa `inv_hm = np.linalg.inv(M_hm)` permette poi di riproiettare con precisione esatta i keypoint dallo spazio della heatmap alla foto originale.

#### Q11. Cos'è **UDP (*Unbiased Data Processing*)** e perché lo usate?
**Risposta:**  
In un'immagine di larghezza `W`, gli indici dei pixel vanno da `0` a `W - 1` (distanza tra primo e ultimo pixel = `W - 1`, centro esatto = `(W - 1) / 2`).  
Le implementazioni classiche usano `W` al posto di `W - 1`, introducendo uno **sfasamento sistematico di 0,5 pixel** tra ritaglio, heatmap e flip orizzontale (costringendo a correggere il Flip-Test con uno shift empirico di 1 pixel).  
Con la formulazione **UDP** (`(out_w - 1) / sw` e centro `(out_w - 1) / 2`), ritaglio, heatmap e riflessione $x \mapsto (W - 1) - x$ sono allineati al centesimo di pixel, e il Flip-Test non richiede alcuno shift.

#### Q12. Perché ViTPose predice **16 heatmap** anziché regredire direttamente le 32 coordinate `(x, y)`?
**Risposta:**  
La regressione diretta di coordinate `(x, y)` è una mappatura fortemente non-lineare dallo spazio visivo allo spazio numerico, più difficile da ottimizzare e meno precisa. Le **heatmap 2D** (una campana gaussiana per ogni keypoint) mantengono la struttura spaziale dell'immagine, forniscono una supervisione densa pixel per pixel e gestiscono naturalmente anche le incertezze/occlusioni.

#### Q13. Come funziona il decoding **DARK** e perché è fondamentale rispetto ad `argmax`?
**Risposta:**  
La heatmap ha risoluzione 4 volte inferiore al ritaglio (`64×48` per `256×192`). Prendere semplicemente il pixel intero massimo (`argmax`) introduce un errore di quantizzazione di circa **4 pixel** sulla foto originale — tantissimo rispetto a una soglia `PCKh@0.1` di `7,5 px`!  
**DARK** (*Distribution-Aware Coordinate Representation*, CVPR 2020) recupera la posizione **sub-pixel** in 3 passi:
1. **Modulazione gaussiana (`gaussian_modulation`):** applica un blur gaussiano `11×11` (preservando il massimo originale) per regolarizzare la forma del picco.
2. **Passaggio al logaritmo:** $L(x, y) = \ln(\max(H, 10^{-10}))$. Il logaritmo di una gaussiana è una **parabola quadratica perfetta**.
3. **Sviluppo di Taylor al 2° ordine (`_taylor`):** nel massimo intero $m = (p_x, p_y)$ calcola gradiente $\nabla L$ e matrice Hessiana $\mathcal{H}$ tramite differenze finite e trova il vertice esatto $\mu = m - \mathcal{H}^{-1}\nabla L$ (con guardia `|offset| < 1.5` contro derivate rumorose).  
Nel Sanity Check del Notebook 01 su 500 persone reali (con heatmap target centrate su coordinate float non arrotondate), `DARK` abbatte l'errore di ricostruzione da **`4,08 px` (`argmax`) a `0,01 px`**.

#### Q14. Cos'è il **Flip-Test (TTA)**?
**Risposta:**  
In validazione e inferenza (`predict_heatmaps`), ogni ritaglio viene passato a ViTPose due volte: normale e specchiato orizzontalmente (`torch.flip`). Le heatmap della versione specchiata vengono rispecchiate, i canali sinistro/destro vengono riordinati con `flip_index()` (`FLIP_PAIRS`), e si fa la media `0.5 * (hm + hm_f)`. Riduce la varianza delle predizioni e aumenta stabilmente `PCKh@0.1` senza dover riaddestrare il modello.

---

### D. Data Augmentation ("Arricchimento del Dataset")

#### Q15. Come avete "arricchito" il dataset di training? Quali Data Augmentation avete scelto e perché?
**Risposta:**  
Oltre al **Transfer Learning** da COCO-pose (che porta la conoscenza di centinaia di migliaia di pose umane), in `PoseDataset` applichiamo online **6 trasformazioni** coerenti tra loro:
1. **Half-Body (`p=0.3`, se ≥8 giunti visibili):** ricentra il ritaglio solo sulla parte superiore o inferiore del corpo (`padding=1.5`), rendendo il modello robusto a mezzi-busti e persone tagliate dal bordo.
2. **Scala casuale (`±30%`):** copre variazioni di distanza e di imperfezione dei box predetti da YOLO.
3. **Rotazione casuale (`±35°`, `p=0.6`):** copre pose inclinate, sport, cadute o movimenti dinamici.
4. **Flip orizzontale (`p=0.5`):** raddoppia virtualmente le pose; è essenziale applicare `flip_joints_order()` per scambiare gli indici destra ↔ sinistra (`FLIP_PAIRS`), altrimenti la rete confonderebbe destra e sinistra!
5. **ColorJitter (`±20%` luminosità/contrasto/saturazione, `p=0.5`):** rende il modello invariante a illuminazione e qualità video YouTube.
6. **CoarseDropout / Cutout (`1–2` buchi casuali 10–30%, `p=0.3`):** simula occlusioni reali (oggetti o altre persone davanti agli arti).

Tutte le trasformazioni geometriche (1–4) sono fuse in un'unica matrice affine, così immagine e keypoint non possono mai disallinearsi.

---

### E. Loss, Ottimizzazione e Scelta dei Parametri

#### Q16. Quale funzione di loss avete usato per lo Stadio 2 e perché?
**Risposta:**  
Usiamo **`pose_mse_loss`** in `src/train_pose.py`: è una **MSE mascherata** sulle 16 heatmap, calcolata sempre in **`float32`** (anche con AMP `bfloat16` per stabilità numerica):
$$\mathcal{L} = \frac{1}{B \cdot K} \sum_{b=1}^{B} \sum_{k=1}^{K} \frac{1}{2} \cdot w_{b,k} \cdot \frac{1}{H_{\text{hm}} W_{\text{hm}}} \sum_{x,y} \big(\hat{H}_{b,k}(x,y) - H_{b,k}(x,y)\big)^2$$
- **Mascheratura (`w_{b,k}`):** vale `0.0` per i keypoint non annotati (`vis == -1`) o usciti fuori dal ritaglio dopo l'augmentation, impedendo che producano gradienti errati.
- **Perché peso uguale (`1.0`) per visibili (`vis=1`) e occlusi (`vis=0`) e MSE uniforme (anziché OHKM)?** Perché la metrica ufficiale `PCKh@0.1` valuta allo stesso modo **tutti** i keypoint annotati (`vis != -1`), inclusi quelli occlusi. La MSE mascherata uniforme è semplice, stabile, priva di rumore sui gradienti e direttamente allineata alla metrica di gara.

#### Q17. Come avete scelto gli iperparametri di addestramento dello Stadio 1 (YOLO26) e dello Stadio 2 (ViTPose)?
**Risposta:**
- **Stadio 1 (`YOLO26m`):**
  - `imgsz = 960`: abbastanza alta per rilevare anche persone lontane/piccole.
  - `freeze = 10`, `epochs = 25`, `lr0 = 1e-3`, `cos_lr = True`, `patience = 10`: blocca i primi 10 blocchi della backbone preservando le feature generali e adatta rapidamente solo la parte alta e la testa a 1 classe (`person`).
  - **Sweep `(conf, iou)` sulla validation:** provando 18 combinazioni (`conf ∈ [0.05..0.30]`, `iou ∈ {0.55, 0.65, 0.75}`), il punto ottimo è **`conf = 0.05`, `iou = 0.65`** (`Recall@0.5 = 0.9981`, `Precision = 0.53`, `2,58 box/immagine`).
- **Stadio 2 (`ViTPose-Base`):**
  - **Ottimizzatore `AdamW`** (`weight_decay = 0.05`) con **learning rate differenziato**: la backbone pre-addestrata usa `0.2 × lr` (aggiornamenti prudenti per non distruggere le rappresentazioni COCO), mentre il decoder usa `1.0 × lr` per apprendere velocemente i 4 nuovi giunti MPII.
  - **Scheduler:** warmup lineare per `500` step (evita scossoni iniziali) + **Cosine Annealing** fino a `0.01 × lr` per una convergenza fine.
  - **Stabilità & velocità:** `AMP bfloat16` nativo su RTX 5070 Ti (stesso range dinamico di `float32`, non richiede `GradScaler`), `grad_clip = 1.0`.
  - **Scala tra `P1` e `P4`:** in `P1` (`256×192`, `sigma=2.0`) usiamo `batch_size=64`, `lr=5e-4`, `60` epoche; in `P4` (`384×288`, `sigma=3.0`) dimezziamo `batch_size=32`, riduciamo proporzionalmente `lr=3e-4`, attiviamo `grad_checkpointing=True` e usiamo `50` epoche.

---

### F. Metriche, Valutazione e Analisi degli Errori

#### Q18. Perché la `Precision@0.5` del detector è intorno al 50% mentre la `Recall@0.5` è al 99,8%? È un difetto?
**Risposta:**  
**No, è una caratteristica nota del dataset MPII.** Molte foto contengono persone sullo sfondo o spettatori che **non sono annotati** nel Ground Truth (MPII annota solo 1–3 persone protagoniste della scena). Quando YOLO trova correttamente anche quelle persone extra, la metrica le conta come "non matchate", abbassando la Precision.  
Nel protocollo del progetto (Slide 18) la metrica di sbarramento dello Stadio 1 è infatti **`Recall@0.5 ≥ 0.80`**, e anche nell'esempio JSON della traccia (Slide 16) compaiono box fino a `scores ≈ 0.096`.

#### Q19. Come funziona esattamente la metrica `PCKh@0.1` e qual è la differenza tra valutazione *oracle* ed *end-to-end*?
**Risposta:**
- Prima si abbinano i box predetti ai box GT tramite **matching greedy one-to-one** per `IoU` decrescente con soglia `IoU ≥ 0.5` (ogni persona GT può essere abbinata al massimo a una predizione).
- Per ogni persona GT si calcola la dimensione normalizzata della testa $d_{\text{head}} = 0.6 \cdot \sqrt{(x_2-x_1)^2 + (y_2-y_1)^2}$ e la percentuale di keypoint annotati (`vis != -1`) che cadono entro $0.1 \cdot d_{\text{head}}$ dal punto vero. Una persona GT **non trovata** dal detector riceve punteggio **`0`** (*modalità strict*).
- **Valutazione oracle (Notebook 02):** durante il training valutiamo ViTPose sui **box GT perfetti** (`Recall = 1.0`) per isolare la qualità del solo Stadio 2 e scegliere il checkpoint migliore.
- **Valutazione end-to-end (Notebook 03):** colleghiamo **YOLO26 + ViTPose** sulla validation; qui eventuali box mancati o leggermente imprecisi di YOLO impattano sul punteggio finale reale, rispecchiando esattamente ciò che accade sul test set.

#### Q20. Dall'analisi degli errori, quali articolazioni risultano più difficili e quali sono i limiti principali del sistema?
**Risposta:**  
- Dal grafico per singola articolazione (`per_joint`):
  - **Più precise (~50–60%):** `Upper neck`, `Thorax`, `Head top`, seguite da gomiti e polsi (~45–47%), perché hanno riferimenti visivi netti e raramente sono coperti.
  - **Più difficili (~17–23%):** `Left hip`, `Right hip` e `Pelvis` — classico risultato su MPII perché fianchi e bacino sono spesso coperti da vestiti larghi, senza contorni anatomici ben definiti, e la soglia `@0.1` (~7,5 px) lascia pochissimo margine.
- **Errori tipici nei casi `worst`:** forti occlusioni (persone sovrapposte una dietro l'altra), pose fortemente inusuali/capovolte, scambi destra/sinistra quando la persona è vista di profilo o di spalle, e sfocatura da movimento tipica dei frame YouTube.
- **Possibili sviluppi futuri:** riaddestramento sul 100% di `train.pkl` (`--full-train`), ensemble multi-scala (`P1` + `P4`) mediando le heatmap riproiettate, oppure backbone più grande (`ViTPose-Large`).

---

### G. Formato JSON, Validazione e Consegna

#### Q21. Come verificate che `outputs/281116_280867.json` rispetti al 100% le specifiche della traccia?
**Risposta:**  
In `src/pipeline.py` abbiamo implementato `validate_predictions(preds, expected_images)` (testata anche da `pytest` con casi negativi). Verifica automaticamente che:
1. Siano presenti **esattamente tutte e 4.464 le immagini** di `test.pkl` (nessuna mancante, nessuna extra; `{}` se nessuna persona è rilevata).
2. Ogni persona abbia chiave stringa numerica `"0"`, `"1"`, ... e contenga i 3 campi obbligatori: `"bbox"` (`4` float finiti con `x2 ≥ x1`, `y2 ≥ y1`), `"scores"` (`float` finito) e `"keypoints"` (esattamente **16 coppie `[x, y]` finite** nell'ordine ufficiale MPII, 0-based sull'immagine originale).

---

## Parte 3 — Scheda Lampo dei Parametri (pronta per le slide e l'orale)

| Componente | Parametro | Valore scelto |
|---|---|---|
| **Dataset & Split** | Split train / val | `85% / 15%` raggruppato per `vidx` (`seed=42`): `11.728` / `2.085` persone |
| **Stadio 1 (YOLO26m)** | Risoluzione / Fine-tuning | `imgsz=960`, `25` epoche, `batch=16`, `lr0=1e-3`, `freeze=10`, `cos_lr=True`, `patience=10` |
| **Stadio 1 (Inferenza)** | Soglie scelte da sweep | `use_nms=True`, `conf=0.05`, `iou=0.65`, `max_det=50` → **`Recall@0.5 = 0.9981`** |
| **Ponte Affine (UDP)** | Aspect ratio & padding | `W/H = 0.75`, `padding = 1.25` (+25%), convenzione `W-1 / H-1` |
| **Data Augmentation** | Trasformazioni (solo train) | Half-Body (`0.3`), Scala (`±30%`), Rotazione (`±35°`, `0.6`), Flip (`0.5`), ColorJitter (`0.5`), CoarseDropout (`0.3`) |
| **Stadio 2 — P1** | `p1_b256_mse_coco` | Input `256×192`, heatmap `64×48`, $\sigma=2.0$, `batch=64`, `lr=5e-4`, `60` epoche |
| **Stadio 2 — P4** | `p4_b384_mse_coco` | Input `384×288`, heatmap `96×72`, $\sigma=3.0$, `batch=32`, `lr=3e-4`, `50` epoche, `grad_checkpointing=True` |
| **Ottimizzazione** | Optimizer, Scheduler, AMP | `AdamW` (`wd=0.05`, backbone `0.2×lr`, head `1×lr`), warmup `500` step + Cosine (`min=0.01×lr`), `grad_clip=1.0`, `bfloat16` |
| **Loss** | Funzione di errore | `pose_mse_loss` (`0.5 × MSE` in `float32`, peso `1` su `vis ∈ {0,1}`, peso `0` su `vis = -1` o fuori crop) |
| **Inferenza Stadio 2** | Decoding & TTA | **Flip-Test** (`flip_test=True`) + **DARK** (`blur_kernel=11`) + riproiezione `inv_hm` |
| **Test automatici** | Suite `pytest` | 17 test: round-trip affine+DARK (`< 0.05 px`), metriche, flip UDP, split anti-leakage, ViTPose, schema JSON |

### Checklist finale prima della consegna (5 giorni prima dell'appello)
- [ ] Addestrare `p4_b384_mse_coco` nel Notebook 02 (`RUN_DETECTOR = False`, `RUN_TRAINING = ["p4_b384_mse_coco"]`).
- [ ] Eseguire il Notebook 03 per ottenere metriche End-to-End, 12 esempi qualitativi (`outputs/qualitative/`) e `outputs/281116_280867.json` validato.
- [ ] Preparare la presentazione con grafici da `outputs/figures/` (`eda_visibility.png`, `yolo_sweep.png`, `ablation_curves.png`, `per_joint_best.png`) ed esempi da `outputs/qualitative/`.
- [ ] Consegnare: notebook (`01`, `02`, `03`) + `src/`, dump modelli (`checkpoints/best_det.pt`, `checkpoints/p4_b384_mse_coco_best.pt`), `outputs/281116_280867.json` e presentazione.
