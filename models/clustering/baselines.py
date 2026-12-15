import os

import sklearn
import sklearn.metrics as skm

import numpy as np
import pandas as pd
import sklearn.metrics as skm
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from models.clustering.preprocessing import prepare_cluster_dataset, DEFAULT_CSV_PATH


def evaluate_partition(Z: np.ndarray,labels: np.ndarray,meta_df: pd.DataFrame,) -> dict[str, float]:
  n_unique = len(np.unique(labels))
  if n_unique < 2 or n_unique >= len(Z):
    sil, db, ch = np.nan, np.nan, np.nan
  else:
    sil = float(skm.silhouette_score(Z, labels, metric="euclidean"))
    db = float(skm.davies_bouldin_score(Z, labels))
    ch = float(skm.calinski_harabasz_score(Z, labels))

  nmi_pid = float(
      skm.normalized_mutual_info_score(meta_df["participant_id"], labels)
  )

  return {
      "silhouette": sil,
      "davies_bouldin": db,
      "calinski_harabasz": ch,
      "nmi_participant": nmi_pid,
  }

def run_scaling_ablation(
    df: pd.DataFrame,
    pca_dim: int = 6,
    k_range: list[int] = [3, 4],
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[tuple[str, int], pd.DataFrame]]:
  rows = []
  contingencies = {}

  for wp in (False, True):
    tag = "within_participant" if wp else "global"
    X, meta_df, _, _, _, _ = prepare_cluster_dataset(df, within_participant=wp)
    X_pca = PCA(n_components=pca_dim, random_state=seed).fit_transform(X)

    for k in k_range:
      labels = KMeans(n_clusters=k, n_init=30, random_state=seed).fit_predict(X_pca)
      metrics = evaluate_partition(X_pca, labels, meta_df)

      rows.append({
          "scaling": tag,
          "pca_dim": pca_dim,
          "k": k,
          **metrics,
      })
      contingencies[(tag, k)] = pd.crosstab(
          meta_df["participant_id"], labels, normalize="index"
      )

  return pd.DataFrame(rows), contingencies

def run_classical_baselines(df: pd.DataFrame, dataset_name: str = "all_691",pca_dims: list[int] = [4, 6]
                            ,k_range: list[int] = [2, 3, 4, 5],
                            within_participant: bool = True,
                            seed: int = 42):
    X,meta_df,_,_,_,_=prepare_cluster_dataset(df, within_participant=within_participant)
    Z_2d = StandardScaler().fit_transform(meta_df[["V_fused", "A_fused"]].fillna(0.0).to_numpy())

    rows = []
    partitions = {}

    for k in k_range:
        # Livello 1: 2D Late Fusion (V_fused, A_fused)
        km_2d = KMeans(n_clusters=k, n_init=30, random_state=seed).fit(Z_2d)
        rows.append({
            "dataset": dataset_name,
            "level": "L1_2D_LateFusion",
            "algo": "KMeans",
            "latent_dim": 2,
            "k": k,
            **evaluate_partition(Z_2d, km_2d.labels_, meta_df),
        })
        partitions[("L1_2D_LateFusion", "KMeans", 2, k)] = (Z_2d, km_2d.labels_, meta_df)

        gmm_2d = GaussianMixture(n_components=k, n_init=10, random_state=seed).fit(Z_2d)
        gmm_2d_labs = gmm_2d.predict(Z_2d)
        rows.append({
            "dataset": dataset_name,
            "level": "L1_2D_LateFusion",
            "algo": "GMM",
            "latent_dim": 2,
            "k": k,
            **evaluate_partition(Z_2d, gmm_2d_labs, meta_df),
        })

        # Livello 2, facciamo la stessa cosa ma con la PCA
        for d in pca_dims:
            Z_pca = PCA(n_components=d, random_state=seed).fit_transform(X)
            km_pca = KMeans(n_clusters=k, n_init=30, random_state=seed).fit(Z_pca)
            rows.append({
                "dataset": dataset_name,
                "level": "L2_PCA",
                "algo": "KMeans",
                "latent_dim": d,
                "k": k,
                **evaluate_partition(Z_pca, km_pca.labels_, meta_df),
            })
            partitions[("L2_PCA", "KMeans", d, k)] = (Z_pca, km_pca.labels_, meta_df)

            gmm_pca = GaussianMixture(n_components=k, n_init=10, random_state=seed).fit(Z_pca)
            gmm_pca_labs = gmm_pca.predict(Z_pca)
            rows.append({
                "dataset": dataset_name,
                "level": "L2_PCA",
                "algo": "GMM",
                "latent_dim": d,
                "k": k,
                **evaluate_partition(Z_pca, gmm_pca_labs, meta_df),
            })

    return pd.DataFrame(rows), partitions

if __name__ == "__main__":
    pass