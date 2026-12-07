import os
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.metrics import accuracy_score
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.base import clone

from models.cardiac.lstm_regressor import LSTMRegressor
from models.fusion_model.model_fusion import ModelLevelLSTMRegressor

FEATURE_SETS = {
    "cardiac": [
        "mu_hr", "rmssd", "pnn50", "pnn20", "hr_range", "sdnn", "sd1", "sd2", "sd1_sd2",
        "delta_mu_hr", "delta_rmssd", "delta_pnn50", "delta_pnn20", "delta_sd1",
    ],
    "visual": [
        "ear_mean", "ear_std", "mar_mean", "mar_max", "brow_raise_mean", "head_motion_std",
        "pitch_std", "yaw_std", "roll_std", "bs_smile_mean", "bs_jaw_open_max", "bs_brow_up_mean",
    ],
}
FEATURE_SETS["feature_fusion"] = FEATURE_SETS["visual"] + FEATURE_SETS["cardiac"]

CLASSIFIERS = {
    "logreg": Pipeline([("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=1000))]),
    "svm": Pipeline([("scaler", StandardScaler()), ("clf", SVC(probability=True))]),
    "rf": RandomForestClassifier(n_estimators=200, max_depth=5, random_state=42),
}

REGRESSORS = {
    "lstm": Pipeline([("scaler", StandardScaler()), ("reg", LSTMRegressor(hidden_size=64, dropout=0.5))]),
    "model_fusion": Pipeline([
        ("scaler", StandardScaler()),
        ("reg", ModelLevelLSTMRegressor(
            n_vis_features=len(FEATURE_SETS["visual"]),
            hidden_vis=64,
            hidden_card=64,
            dropout=0.5,
        )), #provare gru, minlstm, mingru
    ]),
}


def compute_ccc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    x = np.asarray(y_true, dtype=np.float64)
    y = np.asarray(y_pred, dtype=np.float64)
    mu_x, mu_y = np.mean(x), np.mean(y)
    var_x, var_y = np.var(x), np.var(y)
    cov_xy = np.mean((x - mu_x) * (y - mu_y))
    denom = var_x + var_y + (mu_x - mu_y) ** 2
    return float((2.0 * cov_xy) / denom) if denom > 0.0 else 0.0


def train(csv_path, feature_key="cardiac", target="high_arousal", model_key="rf", out_path="checkpoints/model.joblib"):
    features = FEATURE_SETS[feature_key]
    df = pd.read_csv(csv_path)

    # Normalizzazione [1, 9] -> [-1, 1] se non ancora presente nel CSV
    if target == "valence_norm" and target not in df.columns and "valence" in df.columns:
        df[target] = (df["valence"] - 5.0) / 4.0
    if target == "arousal_norm" and target not in df.columns and "arousal" in df.columns:
        df[target] = (df["arousal"] - 5.0) / 4.0

    df = df.dropna(subset=features + [target])
    X = df[features].to_numpy()
    y = df[target].to_numpy()

    is_regression = model_key in REGRESSORS
    model = REGRESSORS[model_key] if is_regression else CLASSIFIERS[model_key]

    if {"participant_id", "video_id"} <= set(df.columns):
        seq_ids = (df["participant_id"].astype(str) + "_" + df["video_id"].astype(str)).to_numpy()
    elif "session_id" in df.columns:
        seq_ids = df["session_id"].astype(str).to_numpy()
    else:
        seq_ids = None

    if is_regression and "participant_id" in df.columns:
        logo = LeaveOneGroupOut()
        y_pred = np.zeros(len(y), dtype=np.float64)
        for tr_idx, te_idx in logo.split(X, y, groups=df["participant_id"]):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr_idx])
            X_te = scaler.transform(X[te_idx])
            reg = clone(model.named_steps["reg"])
            reg.fit(X_tr, y[tr_idx], seq_ids=seq_ids[tr_idx] if seq_ids is not None else None)
            y_pred[te_idx] = reg.predict(X_te, seq_ids=seq_ids[te_idx] if seq_ids is not None else None)

        # Fit finale su tutto il dataset passando seq_ids allo step 'reg'
        model.fit(X, y, reg__seq_ids=seq_ids)
    else:
        if "participant_id" in df.columns:
            y_pred = cross_val_predict(model, X, y, cv=LeaveOneGroupOut(), groups=df["participant_id"])
        else:
            y_pred = cross_val_predict(model, X, y, cv=5)
        model.fit(X, y)
    ccc_score = None
    if is_regression:
        ccc_score = compute_ccc(y, y_pred)
        print(f"[{feature_key} | {model_key} -> {target}] CCC: {ccc_score:.4f}")
    else:
        acc = accuracy_score(y, y_pred)
        print(f"[{feature_key} | {model_key} -> {target}] Accuracy: {acc:.3f}")

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    joblib.dump({"model": model, "features": features, "target": target, "ccc": ccc_score}, out_path)

if __name__ == "__main__":
    for target in ["high_arousal", "high_valence"]:
        for model_key in CLASSIFIERS:
            out_path = f"checkpoints/cardiac_{model_key}_{target}.joblib"
            train(
                "data/public/ceap360_20s.csv",
                feature_key="cardiac",
                target=target,
                model_key=model_key,
                out_path=out_path,
            )

    for target in ["arousal_norm", "valence_norm"]:
        out_path = f"checkpoints/cardiac_lstm_{target}.joblib"
        train(
            "data/public/ceap360_20s.csv",
            feature_key="cardiac",
            target=target,
            model_key="lstm",
            out_path=out_path,
        )