import os
import matplotlib
from sklearn.decomposition import PCA

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def plot_ablation0(contingencies: dict, out_dir: str, k: int = 3) -> None:
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, tag in zip(axes, ("global", "within_participant")):
        sns.heatmap(contingencies[(tag, k)], annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1, ax=ax)
        ax.set_title(f"{tag} (k={k})")
    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"ablation0_k{k}.png"), dpi=200)
    plt.close(fig)


def plot_clustering_summary(Z, labels, meta_df, X, kept_cols, out_dir: str, name: str = "pca_d6_k3") -> None:
    os.makedirs(out_dir, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    c_labs = pd.Series([f"C{c}" for c in labels], name="Cluster")
    c_order = sorted(c_labs.unique())

    Z_2d = PCA(n_components=2, random_state=42).fit_transform(Z) if Z.shape[1] > 2 else Z
    sns.scatterplot(x=Z_2d[:, 0], y=Z_2d[:, 1], hue=c_labs, hue_order=c_order, s=30, ax=axes[0, 0])
    axes[0, 0].set(title=f"{name} - Cluster", xlabel="PC1 (di Z)", ylabel="PC2 (di Z)")

    sns.scatterplot(x=Z_2d[:, 0], y=Z_2d[:, 1], hue=meta_df["participant_id"].to_numpy(), s=30, ax=axes[0, 1])
    axes[0, 1].set(title=f"{name} - Partecipanti", xlabel="PC1 (di Z)", ylabel="PC2 (di Z)")

    prof = pd.DataFrame(X, columns=kept_cols).groupby(c_labs).mean().T
    sns.heatmap(prof, annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=axes[1, 0])
    axes[1, 0].axhline(6, color="black", lw=2)
    axes[1, 0].set_title("Profilo medio feature (sopra: cardiac | sotto: visual)")

    sess = pd.crosstab(meta_df["session_id"].to_numpy(), c_labs, rownames=["Sessione"], normalize="index")
    sns.heatmap(sess, annot=True, fmt=".2f", cmap="YlGnBu", vmin=0, vmax=1, ax=axes[1, 1]).set_title("Composizione sessioni")

    plt.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{name}_summary.png"), dpi=200)
    plt.close(fig)