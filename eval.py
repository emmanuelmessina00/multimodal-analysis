import os
import glob
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score
from train import compute_ccc
from models.fusion_model.late_fusion import _predict_cardiac_by_session


def evaluate(ckpt_path="checkpoints/model.joblib", csv_path="data/processed/aligned_data.csv"):
    print(f"\n=== {os.path.basename(ckpt_path)} ===")
    ckpt = joblib.load(ckpt_path)
    model = ckpt["model"]
    features = ckpt["features"]
    target = ckpt["target"]
    is_regression = ckpt.get("ccc") is not None or not hasattr(model, "predict_proba")

    df = pd.read_csv(csv_path)
    if target == "valence_norm" and target not in df.columns and "valence" in df.columns:
        df[target] = (df["valence"] - 5.0) / 4.0
    if target == "arousal_norm" and target not in df.columns and "arousal" in df.columns:
        df[target] = (df["arousal"] - 5.0) / 4.0

    valid = df[features].notna().all(axis=1)

    if is_regression:
        df[f"pred_{target}"] = _predict_cardiac_by_session(df, ckpt)
        if ckpt.get("ccc") is not None:
            print(f"CCC validazione LOGO (training): {ckpt['ccc']:.4f}")
        if target in df.columns:
            ccc = compute_ccc(df.loc[valid, target].to_numpy(), df.loc[valid, f"pred_{target}"].to_numpy())
            print(f"CCC su {csv_path}: {ccc:.4f}")
        else:
            print(df[["window_id", f"pred_{target}"]].head(10))
    else:
        X = df.loc[valid, features].to_numpy()
        preds = model.predict(X)
        probs = model.predict_proba(X)
        df.loc[valid, f"pred_{target}"] = preds
        df.loc[valid, f"prob_{target}"] = probs[:, 1]
        if target in df.columns:
            acc = accuracy_score(df.loc[valid, target], preds)
            print(f"Accuracy su {csv_path}: {acc:.3f}")
        else:
            print(df[["window_id", f"pred_{target}", f"prob_{target}"]].head(10))

    return df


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

    for ckpt_path in sorted(glob.glob("checkpoints/cardiac_*.joblib")):
        evaluate(ckpt_path=ckpt_path, csv_path=args.csv)

    if os.path.exists(args.fusion_csv):
        evaluate_late_fusion(args.fusion_csv)
    else:
        print(f"\nFile non trovato: {args.fusion_csv} (lancia prima late_fusion.py su {args.csv})")