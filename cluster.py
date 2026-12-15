import argparse
import os
import sys

from models.clustering.plots import plot_ablation0, plot_clustering_summary

PROJECT_ROOT = os.path.abspath(os.path.dirname(__file__))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import pandas as pd
from models.clustering import (
    DEFAULT_CSV_PATH,
    run_classical_baselines,
    run_scaling_ablation, prepare_cluster_dataset,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Pipeline di Clustering Multimodale")
    parser.add_argument("--csv", default=DEFAULT_CSV_PATH, help="Percorso a late_fusion_all.csv")
    parser.add_argument(
        "--out-dir",
        default=os.path.join(PROJECT_ROOT, "data", "processed", "clustering"),
        help="Cartella di output per tabelle e risultati",
    )
    parser.add_argument(
        "--stage",
        choices=["baselines"],
        default="baselines",
        help="Fase da eseguire (baselines in Blocco 1; deep nel Blocco 2)",
    )
    parser.add_argument("--pca-dims", type=int, nargs="+", default=[4, 6])
    parser.add_argument("--k-range", type=int, nargs="+", default=[2, 3, 4, 5])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.csv)

    if args.stage == "baselines":
        # 1. Ablation 0: Global vs Within-Participant
        ab0_df, contingencies = run_scaling_ablation(df, pca_dim=6, k_range=[3, 4], seed=args.seed)
        ab0_df.to_csv(os.path.join(args.out_dir, "ablation0_scaling.csv"), index=False)

        print("\n=== ABLATION 0: SCALING GLOBALE VS WITHIN-PARTICIPANT (PCA d=6) ===")
        print(ab0_df.round(3).to_string(index=False))

        for (tag, k), ct in contingencies.items():
            ct.to_csv(os.path.join(args.out_dir, f"contingency_{tag}_k{k}.csv"))
        print("\nDistribuzione participant_id x cluster (k=3, global):")
        print(contingencies[("global", 3)].round(3).to_string())
        print("\nDistribuzione participant_id x cluster (k=3, within_participant):")
        print(contingencies[("within_participant", 3)].round(3).to_string())

        # 2. Baseline L1 (2D) e L2 (PCA) su dataset completo (691) e sola Partita 1 (586)
        base_all, parts_all = run_classical_baselines(
            df,
            dataset_name="all_691",
            pca_dims=args.pca_dims,
            k_range=args.k_range,
            within_participant=True,
            seed=args.seed,
        )
        df_p1 = df[df["match_id"] == "match_01"].reset_index(drop=True)
        base_p1, _ = run_classical_baselines(
            df_p1,
            dataset_name="partita1_586",
            pca_dims=args.pca_dims,
            k_range=args.k_range,
            within_participant=True,
            seed=args.seed,
        )

        baselines_df = pd.concat([base_all, base_p1], ignore_index=True)
        baselines_df.to_csv(os.path.join(args.out_dir, "baselines_l1_l2.csv"), index=False)

        print("\n=== BASELINE L1 (2D) VS L2 (PCA) — ALL (691) ===")
        print(base_all.round(3).to_string(index=False))

        # Verifica distribuzione per sessione su PCA (d=6, k=3)
        _, pca_labs, meta_all = parts_all[("L2_PCA", "KMeans", 6, 3)]
        sess_ct = pd.crosstab(meta_all["session_id"], pca_labs, normalize="index")
        sess_ct.to_csv(os.path.join(args.out_dir, "baseline_pca_d6_k3_sessions.csv"))
        print("\n=== DISTRIBUZIONE PER SESSIONE (L2_PCA KMeans, d=6, k=3) ===")
        print(sess_ct.round(3).to_string())

        plots_dir = os.path.join(args.out_dir, "plots")
        X, _, kept_cols, _, _, _ = prepare_cluster_dataset(df, within_participant=True)
        Z_pca, pca_labs, meta_all = parts_all[("L2_PCA", "KMeans", 6, 3)]

        plot_ablation0(contingencies, plots_dir, k=3)
        plot_clustering_summary(Z_pca, pca_labs, meta_all, X, kept_cols, plots_dir, name="pca_d6_k3")


if __name__ == "__main__":
    main()