# Multimodal Emotion Analysis (Video + Cardiac Signals)

Pipeline per l'analisi multimodale dello stato emotivo in scenari reali di giochi da tavolo. Combina:
- espressioni e geometria facciale estratte dal **video**;
- segnali cardiaci (HR/HRV) registrati da **smartwatch** Garmin.

Il progetto ha due filoni che condividono lo stesso dataset di finestre allineate da 20 s:

1. **Supervisionato (Valence/Arousal continui in $[-1, 1]^2$)**
   - Regressore **LSTM** con loss $1 - \text{CCC}$, addestrato sul dataset pubblico *CEAP-360VR*.
   - Strategie di fusione di *Patania et al. (ICIAP 2021)*.
   - **Late Fusion** estesa con una pesatura dinamica basata sull'affidabilità del canale visivo $r_{vis}(t)$, per gestire occlusioni e sguardo abbassato (*Sebe et al.*).
2. **Non supervisionato (clustering degli stati)**: sulle partite reali non esistono etichette umane $(V, A)$. Si cercano quindi regimi emotivo-fisiologici ricorrenti su tre livelli di complessità:
   - **L1**: KMeans/GMM sullo spazio 2D $(V_{fused}, A_{fused})$;
   - **L2**: KMeans/GMM su PCA delle feature multimodali;
   - **L3**: un **Bimodal Autoencoder + IDEC**, deep clustering con encoder separati per cuore e volto.

---

## Pipeline in breve

```mermaid
flowchart TD
    subgraph INPUT["Dati grezzi"]
        CFG["configs/*.json<br/>sessioni, video, .fit, stop"]
        CEAP["data/public/ceap360vr<br/>(dataset pubblico)"]
    end

    subgraph PREP["1 - Costruzione dataset"]
        BMD["dataset/build_multimodal_dataset.py<br/>download, .fit to csv, allineamento,<br/>feature cardiache + visive, baseline neutra"]
        BCD["dataset/build_cardiac_dataset_ceap360vr.py<br/>HRV 20s + target V/A"]
    end

    subgraph SUP["2 - Ramo supervisionato"]
        TR["train.py<br/>LOGO su CEAP-360VR"]
        LF["models/fusion_model/late_fusion.py<br/>Reliability-Aware Late Fusion"]
        EV["eval.py<br/>riepilogo metriche"]
    end

    subgraph UNS["3 - Ramo non supervisionato"]
        CL["cluster.py<br/>stage baselines: ablation, L1 2D, L2 PCA<br/>stage deep: L3 Bimodal AE + IDEC"]
    end

    CFG --> BMD --> ALN["data/processed/aligned_*.csv"]
    CEAP --> BCD --> CSV20["data/public/ceap360_20s.csv"]
    CSV20 --> TR --> CK["checkpoints/cardiac_*.joblib"]
    ALN --> LF
    CK --> LF
    LF --> LFO["data/processed/late_fusion_*.csv"]
    LFO --> EV
    LFO --> CL --> CLO["data/processed/clustering/"]
```

Ogni riga dei CSV intermedi è **una finestra da 20 s di un giocatore in una sessione**, identificata da `session_id`, `participant_id`, `match_id` e `window_id`.

---

## Struttura del repository

```text
multimodal-analysis/
├── configs/
│   ├── sessions_dropbox.json                # Sessioni della Partita 1 (link Dropbox a video/.fit + istante di stop)
│   ├── session_personal.json                # Sessioni personali (scacchi, Spooky, ...)
│   └── sessions_all.json                    # Tutte le sessioni (partite + personali) -> dataset completo
├── data/                                    # (non versionata, salvo eccezioni)
│   ├── cardiac/, video/                     # File grezzi locali
│   ├── dropbox_cache/                       # Cache dei file scaricati da Dropbox
│   ├── public/
│   │   ├── ceap360vr/                       # Dataset pubblico CEAP-360VR
│   │   └── ceap360_20s.csv                  # Finestre HRV 20s + target V/A (per il training)
│   └── processed/
│       ├── aligned_*.csv                    # Dataset multimodali allineati (uno per config)
│       ├── late_fusion_*.csv                # Output Late Fusion (input del clustering)
│       └── clustering/                      # Tabelle, report EDA e plot del clustering
├── dataset/
│   ├── build_cardiac_dataset_ceap360vr.py   # Feature HRV (20s) e target V/A da CEAP-360VR
│   └── build_multimodal_dataset.py          # Download, allineamento e merge delle sessioni reali
├── models/
│   ├── cardiac/
│   │   ├── cardiac_extractor.py             # Caricamento .fit/.csv, pulizia BBI, 9 metriche HRV per finestra
│   │   └── lstm_regressor.py                # Regressore LSTM (PyTorch, 64 unità, Dropout 0.5, loss 1-CCC)
│   ├── visual/
│   │   ├── geometry_extractor.py            # Landmark 3D, posa e blendshape (MediaPipe)
│   │   └── visual_extractor.py              # Inferenza YOLO (6 emozioni) + geometria aggregata per finestra
│   ├── fusion_model/
│   │   ├── late_fusion.py                   # Ponte visivo (Russell), r_vis(t), Reliability-Aware Late Fusion
│   │   └── model_fusion.py                  # Model-level Fusion (due LSTM parallele + concatenazione latente)
│   └── clustering/
│       ├── preprocessing.py                 # Selezione feature, imputazione, z-score per partecipante, clipping
│       ├── baselines.py                     # Ablation sullo scaling + baseline KMeans/GMM (L1: 2D, L2: PCA)
│       ├── plots.py                         # Heatmap delle contingenze e pannello riassuntivo dei cluster
│       └── bimodal_idec.py                  # L3: Bimodal Autoencoder + IDEC (deep clustering, PyTorch)
├── utils/
│   ├── fit2csv.py                           # Conversione .fit -> .csv (anche interattiva sui campi)
│   └── video_utils.py                       # Metadati video e allineamento a ritroso con il battito
├── checkpoints/                             # Pesi YOLO, MediaPipe face_landmarker.task, modelli .joblib
├── train.py                                 # Training/validazione Leave-One-Group-Out (CEAP-360VR)
├── eval.py                                  # Valutazione checkpoint + riepilogo Late Fusion
├── cluster.py                               # Entry point della pipeline di clustering
├── test_multimodal_pip.ipynb                # Notebook Colab che esegue la pipeline end-to-end
└── requirements.txt
```

---

## Descrizione dei moduli

### 1. Acquisizione e allineamento (`utils/`, `dataset/`)

**`utils/fit2csv.py`**
- Converte i file `.fit` Garmin in `.csv`: `timestamp` in ora locale, `hr`, `hrv` (BBI), ecc.
- Opzioni:
  - `--folder`: cartella di input;
  - `--overwrite`: sovrascrive i `.csv` già presenti;
  - `--interactive`: scelta da terminale dei campi da esportare.

**`utils/video_utils.py`**
- `get_video_info`: durata, FPS e offset cumulativo di ogni segmento `.mp4` su una timeline continua.
- `build_aligned_windows`:
  - fa coincidere l'istante di stop indicato nel video con la fine della registrazione cardiaca;
  - taglia finestre da 20 s **a ritroso**;
  - scarta le finestre con copertura cardiaca inferiore a `min_hr_coverage` (default 80%).

**`dataset/build_multimodal_dataset.py`**, eseguito per ogni sessione del file JSON:
1. scarica video e `.fit` da Dropbox (con cache), poi converte i `.fit`;
2. allinea video e battito (`build_aligned_windows`);
3. estrae le feature visive (YOLO + MediaPipe) sulle stesse finestre;
4. calcola i delta rispetto alla **baseline neutra** del giocatore (`add_neutral_baseline`: mediana delle finestre con `p_neutral > 0.70`) e produce le colonne `delta_*`;
5. salva il CSV indicato da `--out`. Il logging su W&B è opzionale; `--no-wandb` lo disattiva.

**`dataset/build_cardiac_dataset_ceap360vr.py`**
- Applica la stessa estrazione HRV a finestre da 20 s ai 32 partecipanti di CEAP-360VR.
- Calcola i delta intra-soggetto.
- Normalizza `valence` e `arousal` in $[-1, 1]$ (`valence_norm`, `arousal_norm`).

### 2. Estrattori unimodali (`models/cardiac/`, `models/visual/`)

**`models/cardiac/cardiac_extractor.py`**
- `load_cardiac_folder`: unisce i file di una registrazione in un'unica timeline ordinata. Accetta sia `.fit`/`.csv` nuovi sia il vecchio formato export.
- `clean_cardiac_timeline`: filtra i valori non fisiologici e gli artefatti BBI (deviazione relativa > 20%).
- `get_cardiac_metrics_by_bbi`: calcola 9 metriche HRV:
  - `mu_hr`, `rmssd`, `pnn50`, `pnn20`, `hr_range`;
  - `sdnn`, `sd1`, `sd2`, `sd1_sd2`.
- `cardiac_features`: calcola le metriche per ogni finestra della tabella di allineamento.

**`models/cardiac/lstm_regressor.py`**
- `LSTMRegressor`, compatibile con `scikit-learn`: `nn.LSTM(64) -> Dropout(0.5) -> Linear(1)`, loss $1 - \text{CCC}$.
- Lo stato ricorrente viene azzerato a ogni sequenza (`seq_ids`).

**`models/visual/geometry_extractor.py`**
- `FacialGeometryExtractor` estrae per frame feature geometriche MediaPipe:
  - `ear`, `mar`, `brow_raise`;
  - `pitch`, `yaw`, `roll`;
  - blendshape `bs_*`.

**`models/visual/visual_extractor.py`**
- `VisualEmotionExtractor.extract_windows`:
  - inferenza YOLO a 4 FPS sulle 6 emozioni discrete;
  - aggregazione per finestra di probabilità (media/max/std) e geometria;
  - `face_detection_rate` e keyframe rappresentativo.

### 3. Strategie di fusione (`models/fusion_model/`)

**`models/fusion_model/late_fusion.py`**
- `compute_visual_va`: proietta le probabilità YOLO in $(V_{vis}, A_{vis}) \in [-1, 1]^2$ secondo il modello circomplesso di Russell.
- `compute_visual_reliability`: $r_{vis}(t) = \text{face\_detection\_rate}(t) \cdot \mathbb{I}(\text{landmark validi}) \in [0, 1]$.
- `run_late_fusion`:
  - confronta la fusione statica con la **Reliability-Aware Late Fusion**, pesata per $\text{CCC}_{card}$ e $r_{vis}(t)$;
  - quando $r_{vis}(t) = 0$ ricade sul solo ramo cardiaco;
  - aggiunge `V_card`, `A_card`, `V_fused`, `A_fused` al CSV.

**`models/fusion_model/model_fusion.py`**
- `ModelLevelLSTMRegressor`: due LSTM parallele (visivo e cardiaco), concatenazione degli stati nascosti, testa `Dropout(0.5) -> Linear(1)`.

### 4. Training e valutazione (`train.py`, `eval.py`)

**`train.py`**
- `LeaveOneGroupOut` su `participant_id`, con `StandardScaler` dentro la `Pipeline` per evitare leakage.
- Salva in `checkpoints/` i `.joblib` insieme alla metrica di validazione.
- Preset disponibili:
  - **Unimodale cardiaco**: classificatori `logreg`/`svm`/`rf` su `high_arousal`/`high_valence`, LSTM su `arousal_norm`/`valence_norm`;
  - **Feature-level Fusion**: `feature_fusion` (12 visive + 14 cardiache) con `lstm`;
  - **Model-level Fusion**: `feature_fusion` con `model_fusion`.

**`eval.py`**
- Valuta i checkpoint sul CSV allineato.
- Riassume la Late Fusion: tasso di fallback, scostamento Adaptive vs Static, correlazione di Spearman con `delta_mu_hr`.

### 5. Clustering non supervisionato (`models/clustering/`, `cluster.py`)

**Input:** `data/processed/late_fusion_all.csv`, cioè il dataset completo dopo la Late Fusion: 691 finestre, 6 sessioni, 4 partecipanti, 4 partite. Il sottoinsieme della Partita 1 (`match_id == "match_01"`) ha 586 finestre.

**`models/clustering/preprocessing.py`**, con `prepare_cluster_dataset`:

1. **Feature (18)**:
   - 6 cardiache (`CARDIAC_COLS`): `delta_mu_hr`, `delta_rmssd`, `delta_pnn20`, `delta_pnn50`, `hr_range`, `sd1_sd2`;
   - 12 visive (`VISUAL_COLS`): geometria MediaPipe, `std_p_neutral`, `face_detection_rate`.

   Le colonne di contesto (`META_COLS`: id, `r_vis`, `V/A_card`, `V/A_fused`) restano a parte, in `meta_df`.
2. **Imputazione senza eliminare finestre**:
   - `delta_*`, `std_p_neutral` e `face_detection_rate` → 0;
   - le altre colonne → mediana di sessione, poi mediana globale;
   - flag `has_cardiac_hrv` e `has_visual_geom` in `meta_df`.
3. **z-score per partecipante** (`within_participant=True`) su tutte le feature tranne `std_p_neutral`: toglie la "firma" individuale, per evitare che i cluster separino solo le persone.
4. **Clipping** al 1°–99° percentile contro gli artefatti isolati.
5. `VarianceThreshold` + `StandardScaler` finale.

Restituisce `X`, `meta_df`, le colonne tenute e gli indici `cardiac_idx` / `visual_idx`. Questi indici servono al Bimodal AE per dividere `X` nei due rami.

È disponibile anche `prepare_eda_profile_report`, che genera il report EDA HTML.

**`models/clustering/baselines.py`**
- `evaluate_partition`: misura ogni partizione con:
  - Silhouette, Davies-Bouldin, Calinski-Harabasz;
  - **NMI con `participant_id`**: più è basso, meno i cluster coincidono con l'identità del giocatore.
- `run_scaling_ablation` (**Ablation 0**): confronta lo scaling globale con quello within-participant (PCA d=6, KMeans k ∈ {3, 4}) e produce le contingenze partecipante × cluster.
- `run_classical_baselines`, KMeans e GMM con k ∈ {2…5}:
  - **L1 (2D Late Fusion)** sullo spazio $(V_{fused}, A_{fused})$;
  - **L2 (PCA)** sulle 18 feature ridotte a d ∈ {4, 6}.

**`models/clustering/bimodal_idec.py`**: livello **L3**, deep clustering bimodale in PyTorch (usa la GPU se disponibile).

- **`BimodalAE`**: autoencoder con un encoder per ogni modalità, che si fondono in un unico spazio latente.

  ```text
  x_card (6)  -> Linear 12 -> LayerNorm -> GELU -> Dropout -> Linear 8 -> GELU ─┐
                                                                                ├─ concat (16) -> Linear -> z (latent_dim)
  x_vis  (12) -> Linear 16 -> LayerNorm -> GELU -> Dropout -> Linear 8 -> GELU ─┘

  z -> Linear 16 -> GELU ─┬─> dec_card: 16 -> 12 -> 6   (ricostruzione cardiaca)
                          └─> dec_vis : 16 -> 16 -> 12  (ricostruzione visiva)
  ```

  I due encoder hanno la stessa larghezza in uscita (8 + 8). Così il ramo visivo, che ha il doppio delle feature, non domina lo spazio latente.
- **`BimodalIDEC`**: aggiunge all'AE i centroidi apprendibili $\mu_j$.
  - Assegnazione soft con kernel Student-t ($\alpha = 1$): $q_{ij} \propto (1 + \lVert z_i - \mu_j \rVert^2/\alpha)^{-\frac{\alpha+1}{2}}$.
  - Distribuzione target: $p_{ij} \propto q_{ij}^2 / \sum_i q_{ij}$ (`target_distribution`).
- **`train_bimodal_idec`**, in tre fasi:
  1. **Pretraining dell'AE**: 150 epoche, AdamW (lr 1e-3, weight decay 1e-4), loss $\text{MSE}_{card} + \text{MSE}_{vis}$.
  2. **Inizializzazione**: KMeans (`n_init=30`) sul latente pre-addestrato $z_{pre}$ fornisce i centroidi iniziali.
  3. **Fine-tuning IDEC**: fino a 100 epoche (lr 5e-4).
     - Loss: $\mathcal{L} = \mathcal{L}_{rec} + \gamma \cdot \text{KL}(P \Vert Q)$ con $\gamma = 0.1$. Il termine di ricostruzione impedisce che il latente collassi, come in IDEC rispetto a DEC.
     - $P$ viene ricalcolata ogni 5 epoche.
     - Early stop se meno dell'1% delle etichette cambia tra due aggiornamenti.

  Restituisce `z_pre`, `labels_pre`, `z_idec`, `labels_idec`, `q_idec` e il modello.
- **`run_bimodal_idec_experiments`**: per ogni `latent_dim` ∈ {4, 6} e k ∈ {2…5} produce due righe, valutate con `evaluate_partition` sul rispettivo latente:
  - `L3_BimodalAE` / `KMeans`: KMeans sul latente dopo il solo pretraining (ablation senza IDEC);
  - `L3_BimodalAE_IDEC` / `IDEC`: partizione finale dopo il fine-tuning.

**`models/clustering/plots.py`**
- `plot_ablation0`: heatmap delle contingenze, globale vs within-participant.
- `plot_clustering_summary`: pannello 2×2 con
  - scatter per cluster;
  - scatter per partecipante;
  - profilo medio delle feature (cardiache sopra, visive sotto);
  - composizione delle sessioni.

  Se lo spazio `Z` ha più di 2 dimensioni, gli scatter mostrano le prime due componenti PCA di `Z`. I cluster sono ordinati (`C0`, `C1`, …) in modo coerente tra i pannelli.

**`cluster.py`**, entry point con `--stage baselines | deep | all` (default `baselines`):

| Stage | Passi |
|---|---|
| `baselines` | 1. Ablation 0<br>2. baseline L1/L2 su `all_691` e `partita1_586`<br>3. composizione per sessione e plot della configurazione di riferimento (L2 PCA, KMeans, d=6, k=3) |
| `deep` | 1. Bimodal AE + IDEC su `all_691` e `partita1_586`, con dimensioni latenti prese da `--pca-dims`<br>2. composizione per sessione e plot per IDEC con d ∈ {4, 6}, k=3 |
| `all` | Entrambi, in sequenza |

> **Confronto tra livelli:** Silhouette, DB e CH sono calcolati nello spazio in cui avviene il clustering (2D, PCA o latente dell'AE). Il confronto L1/L2/L3 va quindi letto insieme a NMI con `participant_id` e alla composizione delle sessioni, non solo sui valori assoluti.

---

## Flusso di esecuzione

I comandi vanno lanciati dalla **root del progetto**. Il notebook `test_multimodal_pip.ipynb` esegue gli stessi passi su Colab.

```text
1. Dataset multimodale delle sessioni reali
   └── python dataset/build_multimodal_dataset.py --config configs/sessions_all.json \
                                                  --out data/processed/aligned_all.csv [--no-wandb]
                                                       --> data/processed/aligned_all.csv

2. Dataset cardiaco pubblico + training (CEAP-360VR, LOGO)
   ├── python dataset/build_cardiac_dataset_ceap360vr.py --> data/public/ceap360_20s.csv
   └── python train.py                                   --> checkpoints/cardiac_*.joblib

3. Reliability-Aware Late Fusion sulle sessioni reali
   └── python models/fusion_model/late_fusion.py --csv data/processed/aligned_all.csv \
                                                 --out data/processed/late_fusion_all.csv

4. Valutazione
   └── python eval.py --csv data/processed/aligned_all.csv \
                      --fusion-csv data/processed/late_fusion_all.csv

5. Clustering non supervisionato
   └── python cluster.py --stage {baselines,deep,all} \
                         [--csv data/processed/late_fusion_all.csv] \
                         [--pca-dims 4 6] [--k-range 2 3 4 5] [--seed 42]
                                                       --> data/processed/clustering/
```

`--pca-dims` vale sia per la PCA (stage `baselines`) sia come dimensioni latenti dell'AE (stage `deep`).

Per lavorare su un sottoinsieme di sessioni basta cambiare il config: per esempio `configs/session_personal.json` con `--out data/processed/aligned_personal.csv`, e poi `late_fusion_personal.csv`.

### Output del clustering (`data/processed/clustering/`)

| File | Stage | Contenuto |
|---|---|---|
| `ablation0_scaling.csv` | baselines | Metriche globale vs within-participant (PCA d=6, k=3/4) |
| `contingency_{global,within_participant}_k{3,4}.csv` | baselines | Distribuzione partecipante × cluster |
| `baselines_l1_l2.csv` | baselines | Metriche di tutte le baseline L1/L2 su `all_691` e `partita1_586` |
| `baseline_pca_d6_k3_sessions.csv` | baselines | Composizione per sessione di L2 PCA (d=6, k=3) |
| `plots/ablation0_k3.png`, `plots/pca_d6_k3_summary.png` | baselines | Figure riassuntive L2 |
| `deep_bimodal_idec.csv` | deep | Metriche L3 (`L3_BimodalAE` vs `L3_BimodalAE_IDEC`) su `all_691` e `partita1_586` |
| `idec_d{4,6}_k3_sessions.csv` | deep | Composizione per sessione di IDEC (k=3) |
| `plots/idec_d{4,6}_k3_summary.png` | deep | Figure riassuntive L3 |
| `eda_report*.html` | — | Report EDA (generati a parte con `prepare_eda_profile_report`) |

Per confrontare tutti i livelli basta unire `baselines_l1_l2.csv` e `deep_bimodal_idec.csv`: hanno le stesse colonne (`dataset, level, algo, latent_dim, k, silhouette, davies_bouldin, calinski_harabasz, nmi_participant`).

> **Nota sulle strategie di fusione:** sulle partite reali, prive di etichette umane continue $(V, A)$, l'unica strategia supervisionata applicabile *cross-dataset* è la **Late Fusion**. **Feature-level** e **Model-level Fusion** sono già implementate in `train.py`, pronte per un dataset multimodale sincronizzato ed etichettato. Il clustering permette invece di sfruttare tutte le 18 feature delle partite reali senza etichette.

> **Dipendenze extra:**
> - il clustering usa anche `seaborn`;
> - il report EDA usa `data_profiling.ProfileReport`;
> - il logging del dataset usa `wandb`.
>
> Installale se non sono già nell'ambiente.