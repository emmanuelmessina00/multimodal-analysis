import joblib
import numpy as np
import pandas as pd

EMOTION_COLS = ["p_angry", "p_happy", "p_sad", "p_surprise", "p_neutral", "p_fear"]

# Coordinate (Valence, Arousal) in [-1, 1]^2 sul piano circomplesso di Russell
RUSSELL_V = np.array([-0.70, 1.00, -0.70, 0.10, 0.00, -0.80], dtype=np.float64)
RUSSELL_A = np.array([0.80, 0.60, -0.50, 0.90, 0.00, 0.80], dtype=np.float64)

#Serve a mappare le probabilità di YOLO in [-1,1]
def compute_visual_va(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["V_vis"] = out["p_happy"] - (out["p_angry"] + out["p_sad"] + out["p_fear"])
    out["A_vis"] = (out["p_angry"] + out["p_happy"] + out["p_surprise"] + out["p_fear"]) - out["p_sad"]
    return out

#Calcola l'affidabilita' del ramo visivo r_vis in [0, 1]
def compute_visual_reliability(df: pd.DataFrame) -> pd.DataFrame:

    out = df.copy()
    has_geom = out["ear_mean"].notna().astype(np.float64)
    det_rate = out["face_detection_rate"].fillna(0.0).clip(0.0, 1.0).to_numpy(dtype=np.float64)

    out["r_vis"] = det_rate * has_geom.to_numpy(dtype=np.float64)
    out["u_vis"] = 1.0 - out["r_vis"]  # incertezza visiva per Sparsification Curve
    return out

def _predict_cardiac_by_session(df: pd.DataFrame, ckpt: dict) -> np.ndarray:
    """
    Esegue l'inferenza della LSTM cardiaca separatamente per ogni session_id
    (ordinato per window_id) per azzerare lo stato ricorrente tra sessioni diverse.
    """
    model = ckpt["model"]
    features = ckpt["features"]
    preds = np.full(len(df), np.nan, dtype=np.float64)

    if "session_id" in df.columns:
        groups = df.groupby("session_id", sort=False)
    else:
        groups = [("all", df)]

    for _, grp in groups:
        grp_sorted = grp.sort_values("window_id") if "window_id" in grp.columns else grp
        valid = grp_sorted[features].notna().all(axis=1)
        if valid.any():
            X = grp_sorted.loc[valid, features].to_numpy()
            y_hat = np.clip(model.predict(X), -1.0, 1.0)
            preds[grp_sorted.index[valid]] = y_hat

    return preds


def run_late_fusion(
    csv_path: str = "data/processed/aligned_data.csv",
    ckpt_valence_path: str = "checkpoints/cardiac_lstm_valence_norm.joblib",
    ckpt_arousal_path: str = "checkpoints/cardiac_lstm_arousal_norm.joblib",
    out_csv_path: str | None = "data/processed/late_fusion_results.csv",
) -> pd.DataFrame:
    """
    Esegue la Late Fusion (Patania et al., Sec. 4.5, Fig. 6) combinando il ponte
    visivo-geometrico e il regressore LSTM cardiaco tramite CCC-Weighted Mean,
    sia in versione statica (context-free) sia modulata da r_vis (Sebe et al., Sec. 3.2).
    """
    df = pd.read_csv(csv_path)
    df = compute_visual_va(df)
    df = compute_visual_reliability(df)

    ckpt_v = joblib.load(ckpt_valence_path)
    ckpt_a = joblib.load(ckpt_arousal_path)

    df["V_card"] = _predict_cardiac_by_session(df, ckpt_v)
    df["A_card"] = _predict_cardiac_by_session(df, ckpt_a)

    w_card_v = max(0.0, float(ckpt_v.get("ccc") or 0.0))
    w_card_a = max(0.0, float(ckpt_a.get("ccc") or 0.0))
    r_vis = df["r_vis"].to_numpy(dtype=np.float64)

    # 1) Late Fusion statica / context-free (w_vis = 1.0)
    df["V_fused_static"] = (1.0 * df["V_vis"] + w_card_v * df["V_card"]) / (1.0 + w_card_v + 1e-8)
    df["A_fused_static"] = (1.0 * df["A_vis"] + w_card_a * df["A_card"]) / (1.0 + w_card_a + 1e-8)

    # 2) Reliability-Aware Late Fusion (w_vis(t) = r_vis(t))
    df["V_fused"] = (r_vis * df["V_vis"] + w_card_v * df["V_card"]) / (r_vis + w_card_v + 1e-8)
    df["A_fused"] = (r_vis * df["A_vis"] + w_card_a * df["A_card"]) / (r_vis + w_card_a + 1e-8)

    if out_csv_path is not None:
        df.to_csv(out_csv_path, index=False)

    return df


if __name__ == "__main__":
    res = run_late_fusion()
    n_fallback = int((res["r_vis"] == 0.0).sum())
    print(f"[LateFusion] Elaborate {len(res)} finestre | Fallback solo-cardiaco (r_vis=0): {n_fallback}")
    print(
        res[
            [
                "session_id", "window_id", "r_vis",
                "V_vis", "V_card", "V_fused",
                "A_vis", "A_card", "A_fused",
            ]
        ].head(10)
    )