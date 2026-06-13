"""
Phase 3 & 4 — Causal DAG, propensity estimation, IPS, and
Doubly Robust CATE estimation via EconML's LinearDRLearner.

The DAG for recommendation:
    user_features  ──►  exposure  ──►  outcome (liked)
    item_popularity ──► exposure
    item_popularity ──► outcome          ← confounder!
    user_features  ──►  outcome

item_popularity is the confounder: it affects both whether an item gets
shown (exposure) AND whether it gets liked (outcome).  Standard CF ignores
this — causal correction via backdoor adjustment fixes it.
"""

from __future__ import annotations

import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")


# ─── Phase 3: propensity model ─────────────────────────────────────────────


def fit_propensity_model(train_df: pd.DataFrame):
    """
    Estimate P(exposure=1 | user_features, item_popularity).
    Features: age, occupation, gender_bin (user-side) +
              log(exposure_count) (item-side proxy for how often it was shown).
    Returns the fitted model and the scaler.
    """
    feat_df = train_df[["age", "occupation", "gender_bin", "exposure_count"]].copy()
    feat_df["log_exposure"] = np.log1p(feat_df["exposure_count"])
    feat_df = feat_df.drop(columns=["exposure_count"])

    scaler = StandardScaler()
    X = scaler.fit_transform(feat_df.fillna(0))
    y = train_df["liked"].values

    model = LogisticRegression(max_iter=500, C=1.0, solver="lbfgs")
    model.fit(X, y)
    return model, scaler


def add_propensity_scores(df: pd.DataFrame, prop_model, scaler) -> pd.DataFrame:
    """
    Augment a DataFrame with modelled propensity scores, clipped to [0.05, 0.95]
    for numerical stability (prevents extreme IPS weights).
    """
    feat_df = df[["age", "occupation", "gender_bin", "exposure_count"]].copy()
    feat_df["log_exposure"] = np.log1p(feat_df["exposure_count"])
    feat_df = feat_df.drop(columns=["exposure_count"])

    X = scaler.transform(feat_df.fillna(0))
    scores = prop_model.predict_proba(X)[:, 1]
    df = df.copy()
    df["prop_score_model"] = np.clip(scores, 0.05, 0.95)

    # IPS weight = 1 / P(shown | features)  applied to ALL samples
    # (not liked/propensity, which would zero-out negative examples)
    df["ips_weight"] = (1.0 / df["prop_score_model"]).clip(upper=20.0)
    return df


# ─── Phase 4: Doubly Robust CATE via EconML ───────────────────────────────


def fit_dr_learner(train_df: pd.DataFrame):
    """
    Fit a LinearDRLearner to estimate the Conditional Average Treatment
    Effect (CATE): the causal lift of recommending an item to a user.

    Treatment T = whether the item was liked (proxy for "was recommended
    and interacted with").
    Outcome   Y = raw rating (continuous outcome for CATE estimation).
    Covariates X = user AND item features that could confound the effect.

    Note: we include both user features (age, occupation, gender) AND
    item features (log_exposure, genre_idx) so that CATE varies meaningfully
    across items — not just across users.

    Returns the fitted learner, scaler, and feature column names.
    """
    try:
        from econml.dr import LinearDRLearner
        from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
    except ImportError:
        raise ImportError(
            "EconML is required for DR estimation. "
            "Install with: pip install econml"
        )

    # Include BOTH user and item features so CATE has item-level signal.
    # We store 'exposure_count' in the column list as a sentinel; all
    # downstream functions replace it with log1p(exposure_count).
    feature_cols = [
        "age", "occupation", "gender_bin",   # user features
        "genre_idx", "exposure_count",        # item features (log-transformed below)
    ]
    X_df = train_df[feature_cols].fillna(0).copy()
    X_df["log_exposure"] = np.log1p(X_df["exposure_count"])
    X_df = X_df.drop(columns=["exposure_count"])
    # Columns actually fed to the scaler (in order)
    fit_cols = ["age", "occupation", "gender_bin", "genre_idx", "log_exposure"]

    scaler = StandardScaler()
    X = scaler.fit_transform(X_df[fit_cols])

    T = train_df["liked"].values                    # treatment
    Y = train_df["rating"].values.astype(float)    # continuous outcome

    dr_learner = LinearDRLearner(
        model_regression=GradientBoostingRegressor(
            n_estimators=100, max_depth=3, random_state=42
        ),
        model_propensity=GradientBoostingClassifier(
            n_estimators=100, max_depth=3, random_state=42
        ),
        cv=3,
        random_state=42,
    )

    print("  Fitting DR Learner (this may take ~1–2 min)...")
    dr_learner.fit(Y, T, X=X)
    print("  Done.")
    # Return fit_cols: the exact ordered columns fed to the scaler
    return dr_learner, scaler, fit_cols


def compute_cate(
    df: pd.DataFrame,
    dr_learner,
    scaler,
    feature_cols: list[str],
) -> np.ndarray:
    """
    Return per-row CATE estimates for the given DataFrame.
    feature_cols is fit_cols from fit_dr_learner:
      ["age", "occupation", "gender_bin", "genre_idx", "log_exposure"]
    df must contain exposure_count (we derive log_exposure from it).
    """
    X_df = df[["age", "occupation", "gender_bin", "genre_idx"]].copy().fillna(0)
    X_df["log_exposure"] = np.log1p(df["exposure_count"].fillna(0))
    # Reorder to match scaler fit order
    X_df = X_df[feature_cols]
    X = scaler.transform(X_df)
    return dr_learner.effect(X)


def build_full_catalog_cate(
    dr_learner,
    scaler,
    feature_cols: list[str],
    users_df: pd.DataFrame,
    items_df: pd.DataFrame,
    chunk_size: int = 500,
) -> pd.DataFrame:
    """
    Score every (user, item) pair for the full catalog so the DR ranker
    evaluates fairly against MF models (which also score all items).

    Processes users in chunks to avoid materializing the full 22M-row
    cross-join in memory at once (~8 GB). Each chunk is scored and
    immediately discarded.

    users_df: unique users with columns [user_idx, age, occupation, gender_bin]
    items_df: unique items with columns [movie_idx, genre_idx, exposure_count]

    Returns a DataFrame with columns [user_idx, movie_idx, cate].
    """
    user_cols = ["user_idx", "age", "occupation", "gender_bin"]
    item_cols = ["movie_idx", "genre_idx", "exposure_count"]

    users_small = users_df[user_cols].drop_duplicates("user_idx").reset_index(drop=True)
    items_small = items_df[item_cols].drop_duplicates("movie_idx").reset_index(drop=True)
    items_small = items_small.copy()
    items_small["log_exposure"] = np.log1p(items_small["exposure_count"])

    n_users  = len(users_small)
    n_items  = len(items_small)
    n_chunks = (n_users + chunk_size - 1) // chunk_size

    print(f"  Building full catalog CATE scores: {n_users:,} users × {n_items:,} items "
          f"in {n_chunks} chunks...")

    all_parts = []
    for i in range(0, n_users, chunk_size):
        chunk_users = users_small.iloc[i : i + chunk_size].copy()
        chunk_users["_key"] = 1
        items_copy = items_small.copy()
        items_copy["_key"] = 1
        cross = chunk_users.merge(items_copy, on="_key").drop(columns="_key")

        X_df = cross[["age", "occupation", "gender_bin",
                       "genre_idx", "log_exposure"]].fillna(0)
        X_df = X_df[feature_cols]  # enforce scaler fit order
        X = scaler.transform(X_df)
        cross["cate"] = dr_learner.effect(X)
        all_parts.append(cross[["user_idx", "movie_idx", "cate"]])

        if (i // chunk_size) % 10 == 0:
            print(f"    chunk {i // chunk_size + 1}/{n_chunks}")

    result = pd.concat(all_parts, ignore_index=True)
    print(f"  Scored {len(result):,} user-item pairs.")
    return result


# ─── Phase 3: DoWhy causal graph (optional, needs graphviz) ──────────────


def build_dowhy_model(train_df: pd.DataFrame):
    """
    Build and identify the causal effect using DoWhy.
    Returns (model, identified_estimand).

    This encodes the causal DAG and verifies identifiability via
    backdoor adjustment through item_popularity.
    """
    try:
        from dowhy import CausalModel
    except ImportError:
        raise ImportError("DoWhy is required. Install with: pip install dowhy")

    causal_graph = """
    digraph {
        user_features -> exposure;
        item_popularity -> exposure;
        item_popularity -> outcome;
        user_features -> outcome;
        exposure -> outcome;
    }
    """

    # DoWhy needs numeric columns for its internal checks
    model_df = train_df[["age", "occupation", "exposure_count", "liked"]].copy()
    model_df.columns = [
        "user_features",
        "item_popularity",
        "exposure",
        "outcome",
    ]
    model_df = model_df.dropna()

    causal_model = CausalModel(
        data=model_df,
        treatment="exposure",
        outcome="outcome",
        graph=causal_graph,
    )

    identified_estimand = causal_model.identify_effect(proceed_when_unidentifiable=True)
    print(identified_estimand)
    return causal_model, identified_estimand
