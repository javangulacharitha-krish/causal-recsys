"""
Phase 1 — Dataset loading, preprocessing, and propensity estimation.
Downloads MovieLens 1M and engineers the exposure/propensity features
that are the foundation of all causal corrections.
"""

import os
import zipfile
import urllib.request
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

MOVIELENS_URL = "https://files.grouplens.org/datasets/movielens/ml-1m.zip"
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def download_movielens(data_dir: str = DATA_DIR) -> None:
    """Download and extract MovieLens 1M if not already present."""
    ratings_path = os.path.join(data_dir, "ratings.dat")
    if os.path.exists(ratings_path):
        print("Data already downloaded.")
        return

    os.makedirs(data_dir, exist_ok=True)
    zip_path = os.path.join(data_dir, "ml-1m.zip")

    print("Downloading MovieLens 1M (~24 MB)...")
    urllib.request.urlretrieve(MOVIELENS_URL, zip_path)

    print("Extracting...")
    with zipfile.ZipFile(zip_path, "r") as z:
        for member in z.namelist():
            # Flatten: extract only the .dat files into data_dir
            if member.endswith(".dat"):
                filename = os.path.basename(member)
                target_path = os.path.join(data_dir, filename)
                # Read bytes inside the context manager so the file handle
                # is released before we attempt to delete the zip (Windows).
                data = z.read(member)
                with open(target_path, "wb") as target:
                    target.write(data)

    # Zip is fully closed here — safe to remove on Windows
    os.remove(zip_path)
    print("Done.")


def load_raw(data_dir: str = DATA_DIR):
    """Load the three raw .dat files into DataFrames."""
    ratings = pd.read_csv(
        os.path.join(data_dir, "ratings.dat"),
        sep="::",
        names=["user_id", "movie_id", "rating", "timestamp"],
        engine="python",
        encoding="latin-1",
    )
    movies = pd.read_csv(
        os.path.join(data_dir, "movies.dat"),
        sep="::",
        names=["movie_id", "title", "genres"],
        engine="python",
        encoding="latin-1",
    )
    users = pd.read_csv(
        os.path.join(data_dir, "users.dat"),
        sep="::",
        names=["user_id", "gender", "age", "occupation", "zip"],
        engine="python",
        encoding="latin-1",
    )
    return ratings, movies, users


def build_dataset(data_dir: str = DATA_DIR, test_size: float = 0.2, seed: int = 42):
    """
    Full Phase-1 pipeline:
    - Binarise ratings (>=4 → liked)
    - Simulate exposure bias via item popularity
    - Compute raw propensity score (popularity-based)
    - Encode user/item IDs for embedding layers
    Returns: train_df, test_df, encoders dict, metadata dict
    """
    download_movielens(data_dir)
    ratings, movies, users = load_raw(data_dir)

    # --- Binarise outcome ---
    ratings["liked"] = (ratings["rating"] >= 4).astype(int)

    # --- Merge context ---
    df = ratings.merge(users, on="user_id").merge(movies, on="movie_id")

    # --- Exposure / popularity bias simulation ---
    # In a real log, popular items appear more often because they were
    # recommended more — not because they are intrinsically better.
    # We model this with raw exposure count per item.
    movie_pop = (
        df.groupby("movie_id")["liked"]
        .count()
        .rename("exposure_count")
        .reset_index()
    )
    df = df.merge(movie_pop, on="movie_id")

    # Raw propensity: P(shown | item) ≈ relative exposure frequency
    df["propensity"] = df["exposure_count"] / df["exposure_count"].max()

    # Numeric genre encoding (first genre only for simplicity)
    df["genre_first"] = df["genres"].str.split("|").str[0]

    # --- Integer-encode IDs for embedding layers ---
    user_enc = LabelEncoder()
    movie_enc = LabelEncoder()
    genre_enc = LabelEncoder()

    df["user_idx"] = user_enc.fit_transform(df["user_id"])
    df["movie_idx"] = movie_enc.fit_transform(df["movie_id"])
    df["genre_idx"] = genre_enc.fit_transform(df["genre_first"])

    # Gender to binary
    df["gender_bin"] = (df["gender"] == "M").astype(int)

    # --- Train / test split (time-aware: use timestamp) ---
    df = df.sort_values("timestamp")
    train_df, test_df = train_test_split(df, test_size=test_size, random_state=seed)

    n_users = df["user_idx"].nunique()
    n_movies = df["movie_idx"].nunique()

    meta = {
        "n_users": n_users,
        "n_movies": n_movies,
        "n_genres": df["genre_idx"].nunique(),
        "all_movie_ids": df["movie_id"].unique().tolist(),
        "movie_pop": movie_pop.set_index("movie_id")["exposure_count"].to_dict(),
    }
    encoders = {
        "user": user_enc,
        "movie": movie_enc,
        "genre": genre_enc,
    }

    print(f"Train: {len(train_df):,} | Test: {len(test_df):,}")
    print(f"Users: {n_users:,} | Movies: {n_movies:,}")
    return train_df, test_df, encoders, meta
