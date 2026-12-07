import os
import glob
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score
from train import compute_ccc
from models.fusion_model.late_fusion import _predict_cardiac_by_session


def _build_seq_ids(df: pd.DataFrame) -> np.ndarray | None:
    if {"participant_id", "video_id"} <= set(df.columns):
        return (df["participant_id"].astype(str) + "_" + df["video_id"].astype(str)).to_numpy()
    if "session_id" in df.columns:
        return df["session_id"].astype(str).to_numpy()
    return None


def _predict_regressor(df: pd.DataFrame, ckpt: dict, valid: pd.Series) -> np.ndarray:
    model = ckpt["model"]
    features = ckpt["features"]

    if hasattr(model, "named_steps") and "scaler" in model.named_steps and "reg" in model.named_steps:
        preds = np.full(len(df), np.nan, dtype=np.float64)
        if valid.any():
            X_scaled = model.named_steps["scaler"].transform(df.loc[valid, features].to_numpy())
            seq_ids = _build_seq_ids(df)
            seq_ids_valid = seq_ids[valid.to_numpy()] if seq_ids is not None else None
            y_hat = np.clip(model.named_steps["reg"].predict(X_scaled, seq_ids=seq_ids_valid), -1.0, 1.0)
            preds[valid.to_numpy()] = y_hat
        return preds

    return _predict_cardiac_by_session(df, ckpt)


def evaluate(
    ckpt_path: str = "checkpoints/model.joblib",
    csv_path: str = "data/processed/aligned_data.csv",
    df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    print(f"\n=== {os.path.basename(ckpt_path)} ===")
    ckpt = joblib.load(ckpt_path)
    model = ckpt["model"]
    features = ckpt["features"]
    target = ckpt["target"]
    is_regression = ckpt.get("ccc") is not None or not hasattr(model, "predict_proba")

    data = pd.read_csv(csv_path) if df is None else df.copy()
    if target == "valence_norm" and target not in data.columns and "valence" in data.columns:
        data[target] = (data["valence"] - 5.0) / 4.0
    if target == "arousal_norm" and target not in data.columns and "arousal" in data.columns:
        data[target] = (data["arousal"] - 5.0) / 4.0

    valid = data[features].notna().all(axis=1)

    if is_regression:
        data[f"pred_{target}"] = _predict_regressor(data, ckpt, valid)
        if ckpt.get("ccc") is not None:
            print(f"CCC validazione LOGO (training): {ckpt['ccc']:.4f}")
        if target in data.columns:
            ccc = compute_ccc(data.loc[valid, target].to_numpy(), data.loc[valid, f"pred_{target}"].to_numpy())
            print(f"CCC su {csv_path}: {ccc:.4f}")
        else:
            print(data[["window_id", f"pred_{target}"]].head(10))
    else:
        X = data.loc[valid, features].to_numpy()
        preds = model.predict(X)
        probs = model.predict_proba(X)
        data.loc[valid, f"pred_{target}"] = preds
        data.loc[valid, f"prob_{target}"] = probs[:, 1]
        if target in data.columns:
            acc = accuracy_score(data.loc[valid, target], preds)
            print(f"Accuracy su {csv_path}: {acc:.3f}")
        else:
            print(data[["window_id", f"pred_{target}", f"prob_{target}"]].head(10))

    return data


def evaluate_late_fusion(fusion_csv_path: str = "data/processed/late_fusion_results.csv") -> None:
    df = pd.read_csv(fusion_csv_path)
    fb = df[df["r_vis"] == 0.0]

    print(f"\n=== LATE FUSION SUMMARY: {os.path.basename(fusion_csv_path)} ({len(df)} finestre) ===")
    print(f"r_vis medio: {df['r_vis'].mean():.3f} | Fallback solo-cardiaco (r_vis=0): {len(fb)} ({len(fb)/len(df):.1%})")
    if len(fb) > 0:
        dv = np.abs(fb["V_fused"] - fb["V_fused_static"]).mean()
        da = np.abs(fb["A_fused"] - fb["A_fused_static"]).mean()
        print(f"Scostamento medio Adaptive vs Static sui fallback | Valence: {dv:.3f}, Arousal: {da:.3f}")

    for col in ["A_vis", "A_card", "A_fused_static", "A_fused"]:
        rho, p = spearmanr(df[col], df["delta_mu_hr"], nan_policy="omit")
        print(f"Spearman({col}, delta_mu_hr): rho={rho:+.3f} (p={p:.4f})")

    if "session_id" in df.columns:
        print("\n--- Riepilogo per sessione (medie) ---")
        cols = [c for c in ["r_vis", "V_vis", "V_card", "V_fused", "A_vis", "A_card", "A_fused"] if c in df.columns]
        print(df.groupby("session_id")[cols].mean().round(3).to_string())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/processed/aligned_data.csv", help="CSV multimodale da valutare.")
    parser.add_argument("--fusion-csv", default="data/processed/late_fusion_results.csv", help="CSV output di late_fusion.py.")
    args = parser.parse_args()

    df_input = pd.read_csv(args.csv)
    for ckpt_path in sorted(glob.glob("checkpoints/cardiac_*.joblib")):
        evaluate(ckpt_path=ckpt_path, csv_path=args.csv, df=df_input)

    if os.path.exists(args.fusion_csv):
        evaluate_late_fusion(args.fusion_csv)
    else:
        print(f"\nFile non trovato: {args.fusion_csv} (lancia prima late_fusion.py su {args.csv})")