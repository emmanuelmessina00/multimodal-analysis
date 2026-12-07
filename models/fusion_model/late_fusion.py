import os
import joblib
import numpy as np
import pandas as pd


# Serve a mappare le probabilita' di YOLO in [-1, 1]
def compute_visual_va(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["V_vis"] = out["p_happy"] - (out["p_angry"] + out["p_sad"] + out["p_fear"])
    out["A_vis"] = (out["p_angry"] + out["p_happy"] + out["p_surprise"] + out["p_fear"]) - out["p_sad"]
    return out


# Calcola l'affidabilita' del ramo visivo r_vis in [0, 1]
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
    preds = pd.Series(np.nan, index=df.index, dtype=np.float64)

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
            preds.loc[grp_sorted.index[valid]] = y_hat

    return preds.to_numpy()


def _weighted_fuse(v_vis: np.ndarray, v_card: np.ndarray, w_vis: np.ndarray, w_card: float) -> np.ndarray:
    """Combina due stime con degradazione sicura se uno dei due rami e' NaN."""
    has_card = ~np.isnan(v_card)
    w_c = np.where(has_card, w_card, 0.0)
    card_safe = np.where(has_card, v_card, 0.0)

    denom = w_vis + w_c
    out = np.full_like(v_vis, np.nan, dtype=np.float64)
    valid = denom > 0.0
    out[valid] = (w_vis[valid] * v_vis[valid] + w_c[valid] * card_safe[valid]) / denom[valid]
    return out


def run_late_fusion(
    csv_path: str = "data/processed/aligned_data.csv",
    ckpt_valence_path: str = "checkpoints/cardiac_lstm_valence_norm.joblib",
    ckpt_arousal_path: str = "checkpoints/cardiac_lstm_arousal_norm.joblib",
    out_csv_path: str | None = "data/processed/late_fusion_results.csv",
    w_vis_prior: float = 1.0,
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
    w_vis_static = np.full(len(df), w_vis_prior, dtype=np.float64)
    w_vis_adapt = w_vis_prior * r_vis

    v_vis = df["V_vis"].to_numpy(dtype=np.float64)
    a_vis = df["A_vis"].to_numpy(dtype=np.float64)
    v_card = df["V_card"].to_numpy(dtype=np.float64)
    a_card = df["A_card"].to_numpy(dtype=np.float64)

    # 1) Late Fusion statica / context-free (w_vis = w_vis_prior)
    df["V_fused_static"] = _weighted_fuse(v_vis, v_card, w_vis_static, w_card_v)
    df["A_fused_static"] = _weighted_fuse(a_vis, a_card, w_vis_static, w_card_a)

    # 2) Reliability-Aware Late Fusion (w_vis(t) = w_vis_prior * r_vis(t))
    df["V_fused"] = _weighted_fuse(v_vis, v_card, w_vis_adapt, w_card_v)
    df["A_fused"] = _weighted_fuse(a_vis, a_card, w_vis_adapt, w_card_a)

    if out_csv_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(out_csv_path)), exist_ok=True)
        df.to_csv(out_csv_path, index=False)

    return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Esegue la Late Fusion multimodale.")
    parser.add_argument("--csv", default="data/processed/aligned_data.csv", help="CSV multimodale in ingresso.")
    parser.add_argument("--out", default="data/processed/late_fusion_results.csv", help="CSV di output della fusione.")
    parser.add_argument("--ckpt-valence", default="checkpoints/cardiac_lstm_valence_norm.joblib")
    parser.add_argument("--ckpt-arousal", default="checkpoints/cardiac_lstm_arousal_norm.joblib")
    parser.add_argument("--w-vis-prior", type=float, default=1.0, help="Peso base del ramo visivo (default 1.0).")
    args = parser.parse_args()

    res = run_late_fusion(
        csv_path=args.csv,
        ckpt_valence_path=args.ckpt_valence,
        ckpt_arousal_path=args.ckpt_arousal,
        out_csv_path=args.out,
        w_vis_prior=args.w_vis_prior,
    )
    n_fallback = int((res["r_vis"] == 0.0).sum())
    print(f"[LateFusion] Elaborate {len(res)} finestre -> {args.out} | Fallback solo-cardiaco (r_vis=0): {n_fallback}")
    cols = [
        c for c in [
            "session_id", "window_id", "r_vis",
            "V_vis", "V_card", "V_fused",
            "A_vis", "A_card", "A_fused",
        ]
        if c in res.columns
    ]
    print(res[cols].head(10))