# Multimodal Emotion Analysis (Video + Cardiac Signals)

Pipeline per l'analisi multimodale continua dello stato emotivo (*Valence* e *Arousal* in $[-1, 1]^2$) in scenari reali di giochi da tavolo, combinando espressioni facciali da video e segnali cardiaci (HR/HRV) da smartwatch.

Il progetto implementa l'architettura di regressione continua basata su **LSTM** con loss $1 - \text{CCC}$ e le strategie di fusione di *Patania et al. (ICIAP 2021)*, estendendo la **Late Fusion** con una pesatura dinamica basata sull'affidabilità del canale visivo $r_{vis}(t)$ per gestire occlusioni e sguardo abbassato (*Sebe et al.*).

---

## Struttura del repository

```text
multimodal-analysis/
├── configs/
│   └── sessions_dropbox.json                # Configurazione sessioni, link video/.fit e timestamp di stop
├── data/
│   └── processed/
│       └── aligned_data.csv                 # Dataset multimodale allineato delle partite (586 finestre da 20s)
├── dataset/
│   ├── build_cardiac_dataset_ceap360vr.py   # Estrazione feature HRV (20s) e target V/A da CEAP-360VR
│   └── build_multimodal_dataset.py          # Pipeline completa di download, allineamento e merge delle partite
├── models/
│   ├── cardiac/
│   │   ├── cardiac_extractor.py             # Pulizia artefatti IBI/HR ed estrazione delle 8 metriche HRV
│   │   └── lstm_regressor.py                # Regressore LSTM (PyTorch, 64 unità, Dropout 0.5, loss 1-CCC)
│   ├── visual/
│   │   ├── geometry_extractor.py            # Estrazione landmark 3D, posa e blendshape (MediaPipe)
│   │   └── visual_extractor.py              # Inferenza YOLO (6 emozioni) + aggregazione geometria per finestra
│   └── fusion_model/
│       ├── late_fusion.py                   # Ponte visivo (Russell), r_vis(t) e Reliability-Aware Late Fusion
│       └── model_fusion.py                  # Model-level Fusion (due LSTM parallele + concatenazione latente)
├── utils/
│   ├── fit2csv.py                           # Conversione file binari smartwatch (.fit) in .csv
│   └── video_utils.py                       # Lettura metadati video e allineamento a ritroso con il battito
├── train.py                                 # Validazione Leave-One-Group-Out (LOGO) e training dei modelli
├── eval.py                                  # Valutazione checkpoint unimodali e riepilogo Late Fusion
└── requirements.txt                         # Dipendenze Python
```

---

## Descrizione dei moduli e delle funzioni principali

### 1. Acquisizione, pulizia e costruzione dei dataset (`utils/`, `dataset/`)
* **`utils/fit2csv.py`**: converte i file `.fit` in `.csv` estraendo `timestamp` (convertito in ora locale), `hr` e `hrv`.
* **`utils/video_utils.py`**:
  * `get_video_info`: calcola durata, FPS e offset cumulativi dei segmenti `.mp4`.
  * `build_aligned_windows`: allinea video e serie cardiaca a ritroso dal timestamp di fine registrazione, partiziona in finestre da 20s e scarta quelle con copertura cardiaca $< 80\%$.
* **`dataset/build_cardiac_dataset_ceap360vr.py`**: applica la stessa estrazione HRV su finestre da 20s ai 32 partecipanti di `CEAP-360VR`, calcola i delta intra-soggetto (`delta_mu_hr`, `delta_rmssd`, `delta_pnn50`, `delta_sd1`) e normalizza `valence` e `arousal` in $[-1, 1]$ (`valence_norm`, `arousal_norm`).
* **`dataset/build_multimodal_dataset.py`**: orchestra il download da Dropbox, la conversione `.fit`, l'allineamento video–cuore, l'estrazione visiva e la normalizzazione rispetto alla baseline neutra del giocatore, generando `data/processed/aligned_data.csv`.

### 2. Estrattori unimodali (`models/cardiac/`, `models/visual/`)
* **`models/cardiac/cardiac_extractor.py`**:
  * `clean_cardiac_timeline`: filtra valori fisiologici (`hr` in $[40, 214]$ bpm, `hrv` in $[280, 1500]$ ms) e interpola gli artefatti da movimento.
  * `get_cardiac_metrics_by_bbi`: calcola 8 metriche HRV (`mu_hr`, `rmssd`, `pnn50`, `hr_range`, `sdnn`, `sd1`, `sd2`, `sd1_sd2`).
* **`models/cardiac/lstm_regressor.py`**: classe `LSTMRegressor` compatibile con `scikit-learn` (`BaseEstimator`, `RegressorMixin`), che avvolge `nn.LSTM(64) -> Dropout(0.5) -> Linear(1)` addestrata con `Adam` su loss $1 - \text{CCC}$.
* **`models/visual/geometry_extractor.py`**: `FacialGeometryExtractor` estrae per frame 10 feature geometriche MediaPipe (`ear`, `mar`, `brow_raise`, `pitch`, `yaw`, `roll`, `bs_smile`, `bs_jaw_open`, `bs_brow_up`, `bs_blink`).
* **`models/visual/visual_extractor.py`**: `VisualEmotionExtractor` esegue inferenza batch con YOLO (4 FPS) sulle 6 emozioni discrete, aggrega probabilità e geometria su ogni finestra da 20s e seleziona il keyframe rappresentativo.

### 3. Strategie di fusione (`models/fusion_model/`)
* **`models/fusion_model/late_fusion.py`**:
  * `compute_visual_va`: proietta le probabilità YOLO in $(V_{vis}, A_{vis}) \in [-1, 1]^2$ tramite i segni del modello circomplesso di Russell.
  * `compute_visual_reliability`: calcola l'affidabilità visiva $r_{vis}(t) = \text{face\_detection\_rate}(t) \cdot \mathbb{I}(\text{landmark validi}) \in [0, 1]$.
  * `predict_cardiac_by_session`: esegue inferenza LSTM azzerando lo stato ricorrente a ogni cambio di `session_id`.
  * `run_late_fusion`: confronta la fusione statica (*context-free*) con la **Reliability-Aware Late Fusion** (pesata per $\text{CCC}_{card}$ e $r_{vis}(t)$, con fallback automatico al ramo cardiaco quando $r_{vis}(t) = 0$) e salva `data/processed/late_fusion_results.csv`.
* **`models/fusion_model/model_fusion.py`**: classe `ModelLevelLSTMRegressor` con due `nn.LSTM` parallele (ramo visivo e ramo cardiaco), concatenazione degli stati nascosti e testa `Dropout(0.5) -> Linear(1)` ottimizzata congiuntamente con loss $1 - \text{CCC}$.

### 4. Training e valutazione (`train.py`, `eval.py`)
* **`train.py`**: valida tutti i modelli tramite `LeaveOneGroupOut` su `participant_id` (evitando *data leakage* grazie a `StandardScaler` dentro `Pipeline`) e salva i checkpoint `.joblib` in `checkpoints/` completi della metrica $\text{CCC}$ di validazione. Include già i preset per:
  * **Unimodale cardiaco** (`cardiac` + `logreg`/`svm`/`rf`/`lstm`);
  * **Feature-level Fusion** (`feature_fusion` + `lstm`, 24 feature concatenate);
  * **Model-level Fusion** (`feature_fusion` + `model_fusion`, 24 feature su due rami paralleli).
* **`eval.py`**: valuta tutti i checkpoint in `checkpoints/` su `aligned_data.csv` e stampa il riepilogo quantitativo della Late Fusion (tasso di fallback, scostamento medio Adaptive vs Static e correlazione di Spearman con `delta_mu_hr`).

---

## Flusso logico di esecuzione

```text
1. Preparazione dati
   ├── python -m dataset.build_cardiac_dataset_ceap360vr   --> data/public/ceap360_20s.csv
   └── python -m dataset.build_multimodal_dataset          --> data/processed/aligned_data.csv

2. Training modelli unimodali cardiaci (CEAP-360VR, LOGO)
   └── python train.py                                     --> checkpoints/cardiac_*.joblib

3. Inferenza e Reliability-Aware Late Fusion sulle partite
   └── python -m models.fusion_model.late_fusion           --> data/processed/late_fusion_results.csv

4. Valutazione e riepilogo metriche
   └── python eval.py
```

> **Nota sulle tre strategie di fusione:** sulle partite reali (`aligned_data.csv`), prive di etichette umane continue $(V, A)$, l'unica strategia applicabile *cross-dataset* è la **Late Fusion**. Le architetture di **Feature-level Fusion** e **Model-level Fusion** sono già implementate e pronte in `train.py` per essere addestrate su un dataset multimodale sincronizzato ed etichettato.