import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import LeaveOneGroupOut

from train import FEATURE_SETS, compute_ccc

df = pd.read_csv("data/public/ceap360_20s.csv")
feat_cols = FEATURE_SETS["cardiac"]
group_col = "participant_id" if "participant_id" in df.columns else "subject"

df = df.dropna(subset=feat_cols + ["arousal_norm", "valence_norm"])
print("Shape dopo dropna:", df.shape)
print(f"Numero feature usate ({len(feat_cols)}):", feat_cols)

for col in ["high_arousal", "high_valence"]:
    if col in df.columns:
        print(f"\n{col}:\n", df[col].value_counts(normalize=True).round(3))

logo = LeaveOneGroupOut()
for target in ["arousal_norm", "valence_norm"]:
    X = df[feat_cols].values
    y = df[target].values
    groups = df[group_col].values

    preds, trues = [], []
    for tr, te in logo.split(X, y, groups):
        model = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
        model.fit(X[tr], y[tr])
        preds.extend(model.predict(X[te]))
        trues.extend(y[te])

    print(f"[Ridge LOGO -> {target}] CCC: {compute_ccc(trues, preds):.4f}")