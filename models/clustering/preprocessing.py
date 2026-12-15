import os
import sys
import numpy as np
import pandas as pd
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

DEFAULT_CSV_PATH = os.path.join(
    PROJECT_ROOT, "data", "processed", "late_fusion_all.csv"
)

CARDIAC_COLS = [
    "delta_mu_hr",
    "delta_rmssd",
    "delta_pnn20",
    "delta_pnn50",
    "hr_range",
    "sd1_sd2",
]

VISUAL_COLS = [
    "ear_mean",
    "ear_std",
    "mar_mean",
    "brow_raise_mean",
    "pitch_std",
    "yaw_std",
    "roll_std",
    "bs_smile_mean",
    "bs_jaw_open_max",
    "bs_brow_up_mean",
    "std_p_neutral",
    "face_detection_rate",
]

# Z-score per partecipante su tutte le feature tranne std_p_neutral
# (gia' allineata tra soggetti ma informativa sul regime di gioco)
WITHIN_PARTICIPANT_COLS = CARDIAC_COLS + [
    c for c in VISUAL_COLS if c != "std_p_neutral"
]

META_COLS = [
    "session_id",
    "participant_id",
    "match_id",
    "window_id",
    "keyframe_video_idx",
    "keyframe_local_idx",
    "r_vis",
    "V_card",
    "A_card",
    "V_fused",
    "A_fused",
]


def prepare_eda_profile_report(
    df: pd.DataFrame | None = None,
    csv_path: str = DEFAULT_CSV_PATH,
    out_path: str = os.path.join(
        PROJECT_ROOT, "data", "processed", "clustering", "eda_report.html"
    ),
    title: str = "Multimodal Dataset EDA (691 finestre)",
) -> None:
    from data_profiling import ProfileReport

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    target_df = pd.read_csv(csv_path) if df is None else df

    ProfileReport(
        target_df,
        title=title,
        interactions={"continuous": False},
    ).to_file(out_path)


def prepare_cluster_dataset(
    df: pd.DataFrame,
    within_participant: bool = True,
    clip_quantiles: tuple[float, float] = (0.01, 0.99),
) -> tuple[
    np.ndarray,
    pd.DataFrame,
    list[str],
    list[int],
    list[int],
    StandardScaler,
]:
    """
    Prepara la matrice multimodale X per baseline e Bimodal AE + IDEC:
    1. Imputa i NaN senza eliminare finestre dalla sequenza temporale
    2. Applica clipping morbido (1°-99° percentile) contro artefatti isolati
    3. Applica z-score per partecipante (se within_participant=True)
    4. Filtra colonne a varianza quasi nulla e applica StandardScaler finale
    """
    data = df.copy().reset_index(drop=True)
    available_meta = [c for c in META_COLS if c in data.columns]
    meta_df = data[available_meta].copy()
    if "rmssd" in data.columns:
        meta_df["has_cardiac_hrv"] = data["rmssd"].notna().to_numpy()
    if "ear_mean" in data.columns:
        meta_df["has_visual_geom"] = data["ear_mean"].notna().to_numpy()

    # Imputazione mirata dei NaN
    for col in CARDIAC_COLS:
        if col.startswith("delta_"):
            data[col] = data[col].fillna(0.0)
        else:
            sess_med = data.groupby("session_id")[col].transform("median")
            data[col] = data[col].fillna(sess_med).fillna(data[col].median())

    zero_fill_visual = {"std_p_neutral", "face_detection_rate"}
    for col in VISUAL_COLS:
        if col in zero_fill_visual:
            data[col] = data[col].fillna(0.0)
        else:
            sess_med = data.groupby("session_id")[col].transform("median")
            data[col] = data[col].fillna(sess_med).fillna(data[col].median())

    feature_cols = CARDIAC_COLS + VISUAL_COLS

    # Normalizzazione within-participant
    if within_participant and "participant_id" in data.columns:
        z_cols = [c for c in WITHIN_PARTICIPANT_COLS if c in feature_cols]
        for _, idx in data.groupby("participant_id").groups.items():
            sub = data.loc[idx, z_cols]
            mu = sub.mean()
            sd = sub.std().replace(0.0, 1.0)
            data.loc[idx, z_cols] = (sub - mu) / sd

    # Clipping agli estremi (1°-99° percentile)
    q_lo, q_hi = clip_quantiles
    for col in feature_cols:
        lo = float(data[col].quantile(q_lo))
        hi = float(data[col].quantile(q_hi))
        if hi > lo:
            data[col] = data[col].clip(lower=lo, upper=hi)

    # Filtro varianza quasi nulla + StandardScaler finale
    vt = VarianceThreshold(threshold=1e-6)
    vt.fit(data[feature_cols])
    kept_cols = [c for c, keep in zip(feature_cols, vt.get_support()) if keep]

    cardiac_idx = [kept_cols.index(c) for c in CARDIAC_COLS if c in kept_cols]
    visual_idx = [kept_cols.index(c) for c in VISUAL_COLS if c in kept_cols]

    scaler = StandardScaler()
    X = scaler.fit_transform(data[kept_cols]).astype(np.float32)

    return X, meta_df, kept_cols, cardiac_idx, visual_idx, scaler


def get_cluster_dataset(
    path: str = DEFAULT_CSV_PATH,
    within_participant: bool = True,
    sessions: list[str] | None = None,
) -> tuple[
    np.ndarray,
    pd.DataFrame,
    list[str],
    list[int],
    list[int],
    StandardScaler,
]:
    df = pd.read_csv(path)
    if sessions is not None:
        df = df[df["session_id"].isin(sessions)].reset_index(drop=True)
    return prepare_cluster_dataset(df, within_participant=within_participant)


if __name__ == "__main__":
    for wp in (False, True):
        X, meta, kept, c_idx, v_idx, _ = get_cluster_dataset(
            within_participant=wp
        )
        print(
            f"\n[within_participant={wp}] X={X.shape} | NaN={np.isnan(X).sum()} |"
            f" card_idx={c_idx} | visual_idx={len(v_idx)} cols"
        )
        check = pd.DataFrame({
            "participant_id": meta["participant_id"],
            "ear_mean": X[:, kept.index("ear_mean")],
            "brow_raise_mean": X[:, kept.index("brow_raise_mean")],
        })
        print(check.groupby("participant_id").mean().round(4))

    # Profiling del dataset processato (within_participant=True) + ID di controllo
    processed_df = pd.concat(
        [
            pd.DataFrame(X, columns=kept),
            meta[["participant_id", "session_id", "match_id"]],
        ],
        axis=1,
    )
    out_processed = os.path.join(
        PROJECT_ROOT, "data", "processed", "clustering", "eda_report_processed.html"
    )
    prepare_eda_profile_report(
        df=processed_df,
        out_path=out_processed,
        title="Processed Multimodal Dataset EDA (691 x 18, within-participant)",
    )
    print(f"\n[OK] Report processato salvato in: {out_processed}")