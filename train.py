"""
Main training script — runs all phases end-to-end.

Usage:
    python train.py [--epochs 10] [--factors 64] [--skip-dowhy] [--skip-dr]

Outputs:
    - models/baseline_mf.pt
    - models/ips_mf.pt
    - results/metrics.csv
    - results/causal_eval.png
    - results/training_curves.png
    - results/metric_comparison.png
"""

import argparse
import os
import json

import numpy as np
import pandas as pd
import torch

from src.data_loader import build_dataset
from src.models import MatrixFactorization
from src.trainer import train_baseline, train_ips
from src.causal_model import (
    fit_propensity_model,
    add_propensity_scores,
    fit_dr_learner,
    compute_cate,
    build_full_catalog_cate,
)
from src.evaluation import (
    generate_recommendations_mf,
    generate_recommendations_cate,
    generate_recommendations_hybrid,
    evaluate_all,
    plot_cate_analysis,
    plot_training_curves,
    plot_metric_comparison,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",     type=int,   default=10)
    p.add_argument("--factors",    type=int,   default=64)
    p.add_argument("--batch-size", type=int,   default=2048)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--top-k",      type=int,   default=10)
    p.add_argument("--skip-dowhy", action="store_true",
                   help="Skip DoWhy DAG identification (requires graphviz)")
    p.add_argument("--skip-dr",    action="store_true",
                   help="Skip DR learner (saves ~2 min)")
    p.add_argument("--device",     default="cpu")
    return p.parse_args()


def main():
    args = parse_args()
    os.makedirs("models",  exist_ok=True)
    os.makedirs("results", exist_ok=True)

    device = args.device
    print(f"\n{'='*60}")
    print("CAUSAL RECOMMENDATION SYSTEM — FULL PIPELINE")
    print(f"{'='*60}\n")

    # ── Phase 1: Dataset ──────────────────────────────────────────
    print("▶ Phase 1: Loading MovieLens 1M...")
    train_df, test_df, encoders, meta = build_dataset()

    n_users  = meta["n_users"]
    n_movies = meta["n_movies"]
    all_movie_idxs = list(range(n_movies))

    # Build movie_idx → exposure_count lookup (for popularity bias metric)
    movie_idx_to_pop = (
        train_df.drop_duplicates("movie_idx")
        .set_index("movie_idx")["exposure_count"]
        .to_dict()
    )

    # ── Phase 2: Baseline MF ──────────────────────────────────────
    print("\n▶ Phase 2: Training Baseline MF...")
    baseline_model = MatrixFactorization(n_users, n_movies, n_factors=args.factors)
    hist_baseline = train_baseline(
        baseline_model, train_df,
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, device=device,
    )
    torch.save(baseline_model.state_dict(), "models/baseline_mf.pt")
    print("  Saved → models/baseline_mf.pt")

    # ── Phase 3: Causal graph (DoWhy) ─────────────────────────────
    if not args.skip_dowhy:
        print("\n▶ Phase 3: Building Causal DAG with DoWhy...")
        try:
            from src.causal_model import build_dowhy_model
            causal_model_obj, estimand = build_dowhy_model(train_df)
            print("  Causal estimand identified successfully.")
        except Exception as e:
            print(f"  DoWhy skipped: {e}")
    else:
        print("\n▶ Phase 3: Skipping DoWhy (--skip-dowhy).")

    # ── Phase 4a: Propensity model ─────────────────────────────────
    print("\n▶ Phase 4a: Fitting propensity model...")
    prop_model, prop_scaler = fit_propensity_model(train_df)
    train_df = add_propensity_scores(train_df, prop_model, prop_scaler)
    test_df  = add_propensity_scores(test_df,  prop_model, prop_scaler)

    prop_scores = train_df["prop_score_model"].values
    print(f"  Propensity scores — mean: {prop_scores.mean():.3f}  "
          f"std: {prop_scores.std():.3f}")

    # ── Phase 4b: IPS-corrected MF ────────────────────────────────
    print("\n▶ Phase 4b: Training IPS-corrected MF...")
    ips_model = MatrixFactorization(n_users, n_movies, n_factors=args.factors)
    hist_ips = train_ips(
        ips_model, train_df,
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, device=device,
    )
    torch.save(ips_model.state_dict(), "models/ips_mf.pt")
    print("  Saved → models/ips_mf.pt")

    # ── Phase 4c: DR learner → CATE over full catalog ─────────────
    catalog_cate_df = None
    if not args.skip_dr:
        print("\n▶ Phase 4c: Fitting Doubly Robust Learner (EconML)...")
        try:
            dr_learner, dr_scaler, feature_cols = fit_dr_learner(train_df)

            # Score observed interactions (for CATE calibration plots)
            train_df["cate"] = compute_cate(train_df, dr_learner, dr_scaler, feature_cols)
            test_df["cate"]  = compute_cate(test_df,  dr_learner, dr_scaler, feature_cols)
            print(f"  CATE — mean: {train_df['cate'].mean():.4f}  "
                  f"std: {train_df['cate'].std():.4f}")

            # Build FULL catalog scores for fair evaluation
            # (all users × all items, not just observed interactions)
            unique_users = train_df[
                ["user_idx", "age", "occupation", "gender_bin"]
            ].drop_duplicates("user_idx")
            unique_items = train_df[
                ["movie_idx", "genre_idx", "exposure_count"]
            ].drop_duplicates("movie_idx")

            catalog_cate_df = build_full_catalog_cate(
                dr_learner, dr_scaler, feature_cols,
                unique_users, unique_items,
            )
            catalog_cate_df.to_parquet("results/catalog_cate.parquet", index=False)
            print("  Saved → results/catalog_cate.parquet")

            # Also save observed CATE for calibration plots
            train_df[["user_idx", "movie_idx", "cate"]].to_csv(
                "results/cate_train.csv", index=False
            )
            test_df[["user_idx", "movie_idx", "cate"]].to_csv(
                "results/cate_test.csv", index=False
            )
        except Exception as e:
            import traceback
            print(f"  DR learner failed: {e}")
            traceback.print_exc()
            args.skip_dr = True
    else:
        print("\n▶ Phase 4c: Skipping DR Learner (--skip-dr).")
        # Load pre-computed catalog CATE if it exists
        if os.path.exists("results/catalog_cate.parquet"):
            catalog_cate_df = pd.read_parquet("results/catalog_cate.parquet")
            print("  Loaded pre-computed catalog CATE from disk.")

    # ── Phase 5: Evaluation (all methods on full catalog) ─────────
    print(f"\n▶ Phase 5: Generating recommendations (top-{args.top_k})...")

    baseline_recs = generate_recommendations_mf(
        baseline_model, test_df, k=args.top_k, device=device
    )
    ips_recs = generate_recommendations_mf(
        ips_model, test_df, k=args.top_k, device=device
    )

    systems = {
        "Baseline CF":      baseline_recs,
        "IPS-corrected CF": ips_recs,
    }

    if catalog_cate_df is not None:
        # Filter catalog to users in test set for speed
        test_user_idxs = set(test_df["user_idx"].unique())
        catalog_test = catalog_cate_df[
            catalog_cate_df["user_idx"].isin(test_user_idxs)
        ]
        # Pure CATE ranker (shows causal-only ranking)
        dr_recs = generate_recommendations_cate(catalog_test, k=args.top_k)
        systems["DR Causal (CATE only)"] = dr_recs

        # Hybrid: MF collaborative signal + CATE debiasing (the best of both)
        hybrid_recs = generate_recommendations_hybrid(
            ips_model, catalog_test, test_df,
            k=args.top_k, alpha=0.6, device=device,
        )
        systems["IPS-MF + CATE (hybrid)"] = hybrid_recs

    results_df = evaluate_all(
        systems, test_df, all_movie_idxs, movie_idx_to_pop, k=args.top_k
    )
    print("\n" + "─" * 60)
    print(results_df.to_string())
    print("─" * 60)
    results_df.to_csv("results/metrics.csv")
    print("\nSaved → results/metrics.csv")

    # ── Plots ─────────────────────────────────────────────────────
    print("\n▶ Generating plots...")
    plot_training_curves(
        {"Baseline CF": hist_baseline, "IPS-corrected CF": hist_ips},
        save_path="results/training_curves.png",
    )
    if "cate" in train_df.columns:
        plot_cate_analysis(train_df, save_path="results/causal_eval.png")

    plot_metric_comparison(results_df, save_path="results/metric_comparison.png")

    # ── Save run metadata ─────────────────────────────────────────
    meta_out = {
        "n_users":   n_users,
        "n_movies":  n_movies,
        "n_factors": args.factors,
        "top_k":     args.top_k,
        "metrics":   results_df.reset_index().to_dict(orient="records"),
    }
    with open("results/run_meta.json", "w") as f:
        json.dump(meta_out, f, indent=2)

    print("\n✓ Pipeline complete.")

    # Print resume bullet numbers for the hybrid method
    hybrid_key = "IPS-MF + CATE (hybrid)"
    if hybrid_key in results_df.index and "Baseline CF" in results_df.index:
        k = args.top_k
        ndcg_col = f"NDCG@{k}"
        pop_col  = "Avg Popularity"
        if ndcg_col in results_df.columns:
            b_ndcg  = results_df.loc["Baseline CF", ndcg_col]
            h_ndcg  = results_df.loc[hybrid_key,    ndcg_col]
            b_pop   = results_df.loc["Baseline CF", pop_col]
            h_pop   = results_df.loc[hybrid_key,    pop_col]
            ndcg_gain     = (h_ndcg - b_ndcg) / max(b_ndcg, 1e-9) * 100
            pop_reduction = (b_pop - h_pop)   / max(b_pop,  1e-9) * 100
            print(f"\nResume bullet numbers (hybrid IPS-MF + CATE):")
            print(f"  NDCG@{k} improvement:  {ndcg_gain:+.1f}%")
            print(f"  Popularity reduction:  {pop_reduction:+.1f}%")


if __name__ == "__main__":
    main()
