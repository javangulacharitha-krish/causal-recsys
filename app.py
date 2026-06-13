"""
Phase 6 — Streamlit Dashboard
Run with: streamlit run app.py

Shows side-by-side comparison of:
  - Baseline CF recommendations
  - IPS-corrected CF recommendations
  - DR Causal (CATE-ranked) recommendations

All three methods rank from the FULL item catalog for a fair comparison.
"""

import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import torch

from src.data_loader import build_dataset
from src.models import MatrixFactorization
from src.causal_model import fit_propensity_model, add_propensity_scores


# ─── page config ─────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="Causal Recommender",
    page_icon="🎬",
    layout="wide",
)

# ─── cached loaders ───────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading dataset...")
def load_data():
    train_df, test_df, encoders, meta = build_dataset()
    prop_model, scaler = fit_propensity_model(train_df)
    train_df = add_propensity_scores(train_df, prop_model, scaler)
    test_df  = add_propensity_scores(test_df,  prop_model, scaler)

    # Merge observed CATE scores (for calibration plots)
    cate_path = "results/cate_test.csv"
    if os.path.exists(cate_path):
        cate_df = pd.read_csv(cate_path)
        test_df = test_df.merge(
            cate_df[["user_idx", "movie_idx", "cate"]],
            on=["user_idx", "movie_idx"], how="left",
        )
        test_df["cate"] = test_df["cate"].fillna(0.0)

    # Build a movie_idx → {title, genres, exposure_count} lookup for fast access
    movie_info = (
        test_df[["movie_idx", "title", "genres", "exposure_count"]]
        .drop_duplicates("movie_idx")
        .set_index("movie_idx")
        .to_dict(orient="index")
    )
    meta["movie_info"] = movie_info
    return train_df, test_df, encoders, meta


@st.cache_resource(show_spinner="Loading models...")
def load_models(n_users, n_movies, n_factors=64):
    baseline  = MatrixFactorization(n_users, n_movies, n_factors)
    ips_model = MatrixFactorization(n_users, n_movies, n_factors)

    for path, m, label in [
        ("models/baseline_mf.pt", baseline,  "baseline_mf.pt"),
        ("models/ips_mf.pt",      ips_model, "ips_mf.pt"),
    ]:
        if os.path.exists(path):
            m.load_state_dict(torch.load(path, map_location="cpu"))
            m.eval()
        else:
            st.warning(f"{label} not found — run train.py first.")

    return baseline, ips_model


@st.cache_resource(show_spinner="Loading catalog CATE scores...")
def load_catalog_cate():
    path = "results/catalog_cate.parquet"
    if os.path.exists(path):
        return pd.read_parquet(path)
    return None


@st.cache_data(show_spinner=False)
def precompute_mf_scores(_model, n_movies: int):
    """
    Pre-compute the full (n_users × n_movies) score matrix once and cache it.
    Returns a numpy array of shape (n_users, n_movies).
    """
    with torch.no_grad():
        scores = _model.score_all_users()
    return scores.numpy()


# ─── recommendation helper ────────────────────────────────────────────────────

def get_user_recommendations(
    user_idx: int,
    scores_np: np.ndarray | None,          # pre-computed MF scores, or None
    catalog_cate: pd.DataFrame | None,     # full-catalog CATE table, or None
    movie_info: dict,
    test_df: pd.DataFrame,
    k: int,
    method: str,
) -> pd.DataFrame:
    """Return a DataFrame of top-k recommendations for one user."""

    if method == "DR Causal (CATE)":
        if catalog_cate is None:
            return pd.DataFrame()
        user_cat = catalog_cate[catalog_cate["user_idx"] == user_idx]
        if user_cat.empty:
            return pd.DataFrame()
        top = user_cat.nlargest(k, "cate").copy()
        top["score"] = top["cate"]
        top["score_label"] = "CATE"
        movie_idxs = top["movie_idx"].tolist()
    else:
        if scores_np is None:
            return pd.DataFrame()
        row = scores_np[user_idx]
        top_idxs = np.argpartition(row, -k)[-k:]
        top_idxs = top_idxs[np.argsort(row[top_idxs])[::-1]]
        top = pd.DataFrame({
            "movie_idx": top_idxs,
            "score":     row[top_idxs],
        })
        top["score_label"] = "MF Logit"
        movie_idxs = top_idxs.tolist()

    # Attach movie metadata
    rows = []
    max_exp = max((v["exposure_count"] for v in movie_info.values()), default=1)
    for _, rec_row in top.iterrows():
        mid  = int(rec_row["movie_idx"])
        info = movie_info.get(mid, {})
        rows.append({
            "movie_idx":      mid,
            "title":          info.get("title", f"Movie {mid}"),
            "genres":         info.get("genres", "Unknown"),
            "score":          rec_row["score"],
            "score_label":    rec_row["score_label"],
            "exposure_count": info.get("exposure_count", 0),
            "popularity_pct": round(info.get("exposure_count", 0) / max_exp * 100, 1),
            # observed CATE for this user-item pair (if available)
            "cate": (
                test_df.loc[
                    (test_df["user_idx"] == user_idx) & (test_df["movie_idx"] == mid),
                    "cate"
                ].values[0]
                if "cate" in test_df.columns
                and not test_df.loc[
                    (test_df["user_idx"] == user_idx) & (test_df["movie_idx"] == mid)
                ].empty
                else rec_row.get("cate", 0.0)
            ),
        })
    return pd.DataFrame(rows).reset_index(drop=True)


# ─── load resources ───────────────────────────────────────────────────────────

train_df, test_df, encoders, meta = load_data()
baseline_model, ips_model = load_models(meta["n_users"], meta["n_movies"])
catalog_cate = load_catalog_cate()
movie_info   = meta["movie_info"]

has_cate     = "cate" in test_df.columns
has_catalog  = catalog_cate is not None

# Pre-compute full score matrices once
baseline_scores = precompute_mf_scores(baseline_model, meta["n_movies"])
ips_scores      = precompute_mf_scores(ips_model,      meta["n_movies"])

# ─── sidebar ──────────────────────────────────────────────────────────────────

with st.sidebar:
    st.image("https://img.icons8.com/color/96/movie-projector.png", width=64)
    st.title("Controls")

    sample_users = sorted(test_df["user_idx"].unique()[:500])
    user_idx = st.selectbox("Select user (idx)", sample_users, index=0)

    method_options = ["Baseline CF", "IPS-corrected CF"]
    if has_catalog:
        method_options.append("DR Causal (CATE)")
    method = st.radio("Ranking method", method_options, index=0)

    top_k = st.slider("Top-K recommendations", 5, 20, 10)

    st.divider()
    st.caption("**Dataset:** MovieLens 1M")
    st.caption(f"Users: {meta['n_users']:,} | Movies: {meta['n_movies']:,}")

    if os.path.exists("results/metrics.csv"):
        st.divider()
        st.subheader("Overall Metrics")
        metrics_df = pd.read_csv("results/metrics.csv", index_col=0)
        st.dataframe(metrics_df, use_container_width=True)

    if not has_catalog:
        st.warning(
            "DR Causal tab unavailable — run `python train.py` to generate "
            "results/catalog_cate.parquet"
        )


# ─── header ───────────────────────────────────────────────────────────────────

st.title("🎬 Causal Product Recommendation System")
st.caption(
    "Recommendations ranked by **counterfactual treatment effect (CATE)**, "
    "not popularity. All methods evaluated on the **full item catalog** "
    "for a fair comparison."
)

# ─── tabs ─────────────────────────────────────────────────────────────────────

tab1, tab2, tab3 = st.tabs(
    ["📋 Recommendations", "📊 Causal Analysis", "🔬 Method Comparison"]
)

# ── Tab 1: Recommendations ────────────────────────────────────────────────────

with tab1:
    user_rows = test_df[test_df["user_idx"] == user_idx]
    if user_rows.empty:
        st.warning("User not in test set.")
    else:
        user_meta = user_rows.iloc[0]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("User Index", user_idx)
        c2.metric("Age",    user_meta.get("age",    "N/A"))
        c3.metric("Gender", user_meta.get("gender", "N/A"))
        c4.metric("Method", method)

        scores_map = {
            "Baseline CF":      baseline_scores,
            "IPS-corrected CF": ips_scores,
            "DR Causal (CATE)": None,
        }
        recs = get_user_recommendations(
            user_idx,
            scores_map[method],
            catalog_cate,
            movie_info,
            test_df,
            top_k,
            method,
        )

        if recs.empty:
            st.warning("No recommendations generated.")
        else:
            display_cols = ["title", "genres", "score", "cate", "popularity_pct"]
            display_cols = [c for c in display_cols if c in recs.columns]
            st.dataframe(
                recs[display_cols].rename(columns={
                    "score": "Model Score",
                    "cate": "CATE",
                    "popularity_pct": "Popularity %",
                }),
                use_container_width=True,
                hide_index=True,
            )

            if "cate" in recs.columns and recs["cate"].abs().sum() > 0:
                fig = px.bar(
                    recs, x="title", y="cate", color="genres",
                    title=f"CATE Scores — Top {top_k} for User {user_idx}",
                    labels={"cate": "CATE", "title": "Movie"},
                    color_discrete_sequence=px.colors.qualitative.Set2,
                )
                fig.update_layout(xaxis_tickangle=-35, showlegend=False)
                st.plotly_chart(fig, use_container_width=True)

            y_axis = "cate" if ("cate" in recs.columns and recs["cate"].abs().sum() > 0) else "score"
            fig2 = px.scatter(
                recs, x="popularity_pct", y=y_axis, text="title", color="genres",
                title="Causal Effect vs Item Popularity",
                labels={
                    "popularity_pct": "Item Popularity (% of max)",
                    "cate": "CATE", "score": "Model Score",
                },
            )
            fig2.update_traces(textposition="top center")
            st.plotly_chart(fig2, use_container_width=True)


# ── Tab 2: Causal Analysis ────────────────────────────────────────────────────

with tab2:
    st.subheader("Causal DAG — Data Generating Process")

    # Interactive DAG via Plotly (no graphviz dependency)
    nodes = {
        "User\nFeatures":    (0.0, 1.0),
        "Item\nPopularity":  (1.5, 1.0),
        "Exposure\n(shown)": (0.5, 0.0),
        "Outcome\n(liked)":  (2.0, 0.0),
    }
    edges = [
        ("User\nFeatures",   "Exposure\n(shown)",  False),
        ("Item\nPopularity", "Exposure\n(shown)",  True),
        ("Item\nPopularity", "Outcome\n(liked)",   True),
        ("User\nFeatures",   "Outcome\n(liked)",   False),
        ("Exposure\n(shown)","Outcome\n(liked)",   False),
    ]
    confounder_set = {("Item\nPopularity", "Exposure\n(shown)"),
                      ("Item\nPopularity", "Outcome\n(liked)")}

    fig_dag = go.Figure()
    for src, dst, is_conf in edges:
        sx, sy = nodes[src]
        dx, dy = nodes[dst]
        fig_dag.add_trace(go.Scatter(
            x=[sx, dx], y=[sy, dy], mode="lines",
            line=dict(
                color="crimson" if is_conf else "steelblue",
                width=2.5,
                dash="dash" if is_conf else "solid",
            ),
            showlegend=False,
        ))
    for label, (x, y) in nodes.items():
        is_conf = label == "Item\nPopularity"
        fig_dag.add_trace(go.Scatter(
            x=[x], y=[y], mode="markers+text",
            marker=dict(size=34, color="crimson" if is_conf else "steelblue"),
            text=[label], textposition="top center",
            showlegend=False,
        ))
    fig_dag.add_annotation(
        x=1.5, y=0.8, text="⚠ Confounder",
        showarrow=False, font=dict(color="crimson", size=11),
    )
    fig_dag.update_layout(
        height=340,
        xaxis=dict(showgrid=False, zeroline=False, visible=False, range=[-0.5, 2.8]),
        yaxis=dict(showgrid=False, zeroline=False, visible=False, range=[-0.4, 1.6]),
        plot_bgcolor="white",
        title="Causal DAG: Item Popularity confounds Exposure → Outcome",
    )
    st.plotly_chart(fig_dag, use_container_width=True)

    st.markdown("""
**Why this matters:**
- `Item Popularity` drives both **exposure** (the system shows popular items more)
  and **outcome** (popular items tend to get liked more anyway).
- This makes it a **confounder** — a common cause that creates a spurious
  correlation between being shown and being liked.
- Standard CF absorbs this signal and learns to over-recommend popular items.
- IPS reweights training by `1/P(shown | features)` to block the confounding path.
- The DR estimator combines IPS with a direct outcome model for double robustness.
""")

    # CATE calibration plots
    if has_cate:
        st.subheader("CATE Calibration — Does High CATE → Higher Conversion?")
        col_a, col_b = st.columns(2)
        with col_a:
            fig_hist = px.histogram(
                test_df, x="cate", nbins=80,
                color_discrete_sequence=["purple"],
                title="CATE Distribution (test interactions)",
                labels={"cate": "CATE (causal effect estimate)"},
            )
            fig_hist.add_vline(x=0, line_dash="dash", line_color="red",
                               annotation_text="Zero effect")
            st.plotly_chart(fig_hist, use_container_width=True)

        with col_b:
            q_df = test_df.copy()
            q_df["cate_q"] = pd.qcut(
                q_df["cate"], 4, labels=["Q1", "Q2", "Q3", "Q4"]
            )
            conv = (
                q_df.groupby("cate_q", observed=True)["liked"]
                .mean().reset_index()
            )
            fig_bar = px.bar(
                conv, x="cate_q", y="liked",
                color_discrete_sequence=["teal"],
                title="Actual Conversion Rate by CATE Quartile",
                labels={"cate_q": "CATE Quartile", "liked": "Like Rate"},
                text_auto=".3f",
            )
            st.plotly_chart(fig_bar, use_container_width=True)
        st.caption(
            "Monotonically increasing Q1→Q4 confirms the CATE scores are causally valid, "
            "not just noise."
        )

    col_p, col_w = st.columns(2)
    with col_p:
        st.subheader("Propensity Score Distribution")
        fig_prop = px.histogram(
            test_df, x="prop_score_model", nbins=50,
            color_discrete_sequence=["goldenrod"],
            title="P(shown | user & item features)",
            labels={"prop_score_model": "Propensity Score"},
        )
        st.plotly_chart(fig_prop, use_container_width=True)

    with col_w:
        st.subheader("IPS Weight Distribution")
        fig_ips = px.histogram(
            test_df[test_df["ips_weight"] < 15], x="ips_weight", nbins=50,
            color_discrete_sequence=["darkorange"],
            title="1/P(shown) weights (clipped at 15 for display)",
            labels={"ips_weight": "IPS Weight"},
        )
        st.plotly_chart(fig_ips, use_container_width=True)

    # Show saved plots if they exist
    for fname, caption in [
        ("results/causal_eval.png",       "CATE calibration (from train.py)"),
        ("results/metric_comparison.png", "Metric comparison (from train.py)"),
        ("results/training_curves.png",   "Training loss curves"),
    ]:
        if os.path.exists(fname):
            st.image(fname, caption=caption)


# ── Tab 3: Method Comparison ──────────────────────────────────────────────────

with tab3:
    st.subheader(f"Top-{top_k} Recommendations — Side-by-Side (User {user_idx})")

    method_list = ["Baseline CF", "IPS-corrected CF"]
    if has_catalog:
        method_list.append("DR Causal (CATE)")

    scores_map2 = {
        "Baseline CF":      baseline_scores,
        "IPS-corrected CF": ips_scores,
        "DR Causal (CATE)": None,
    }

    all_recs: dict[str, pd.DataFrame] = {}
    cols = st.columns(len(method_list))
    for col, meth in zip(cols, method_list):
        with col:
            st.markdown(f"**{meth}**")
            r = get_user_recommendations(
                user_idx, scores_map2[meth], catalog_cate,
                movie_info, test_df, top_k, meth,
            )
            all_recs[meth] = r
            if not r.empty:
                st.dataframe(
                    r[["title", "genres"]].rename(
                        columns={"title": "Movie", "genres": "Genre"}
                    ),
                    use_container_width=True, hide_index=True, height=360,
                )
                avg_pop = r["popularity_pct"].mean() if "popularity_pct" in r.columns else 0
                st.metric("Avg Popularity %", f"{avg_pop:.1f}%")
                if "cate" in r.columns and r["cate"].abs().sum() > 0:
                    st.metric("Avg CATE", f"{r['cate'].mean():.4f}")

    # Overlap analysis
    if len(all_recs) >= 2:
        st.subheader("Recommendation Overlap")
        method_items = {
            m: set(r["movie_idx"].tolist())
            for m, r in all_recs.items() if not r.empty
        }
        overlap_data = []
        keys = list(method_items.keys())
        for i, m1 in enumerate(keys):
            for m2 in keys[i + 1:]:
                s1, s2 = method_items[m1], method_items[m2]
                jaccard = len(s1 & s2) / len(s1 | s2) if (s1 | s2) else 0
                overlap_data.append({
                    "Method A": m1, "Method B": m2,
                    "Shared items": len(s1 & s2),
                    "Jaccard similarity": round(jaccard, 3),
                })
        if overlap_data:
            st.dataframe(
                pd.DataFrame(overlap_data),
                use_container_width=True, hide_index=True,
            )
            st.caption(
                "Low Jaccard between Baseline and DR Causal means the causal model "
                "surfaces genuinely different (less popular) items."
            )

    # Popularity box plot
    st.subheader("Popularity Distribution of Recommendations")
    pop_frames = [
        r[["popularity_pct"]].assign(Method=m)
        for m, r in all_recs.items()
        if not r.empty and "popularity_pct" in r.columns
    ]
    if pop_frames:
        pop_all = pd.concat(pop_frames)
        fig_pop = px.box(
            pop_all, x="Method", y="popularity_pct", color="Method",
            title="Popularity Distribution — lower means less biased",
            labels={"popularity_pct": "Item Popularity (% of max)"},
        )
        st.plotly_chart(fig_pop, use_container_width=True)

    # Full metrics table
    if os.path.exists("results/metrics.csv"):
        st.subheader("Full Test-Set Evaluation Metrics")
        mdf = pd.read_csv("results/metrics.csv", index_col=0)
        st.dataframe(mdf, use_container_width=True)

        # NDCG bar chart with baseline reference line
        ndcg_cols = [c for c in mdf.columns if "NDCG" in c]
        if ndcg_cols and "Baseline CF" in mdf.index:
            col = ndcg_cols[0]
            baseline_val = float(mdf.loc["Baseline CF", col])
            fig_ndcg = px.bar(
                mdf.reset_index(), x="Method", y=col, color="Method",
                title=f"{col} — All Methods",
                text_auto=".4f",
            )
            fig_ndcg.add_hline(
                y=baseline_val, line_dash="dash", line_color="gray",
                annotation_text=f"Baseline: {baseline_val:.4f}",
            )
            st.plotly_chart(fig_ndcg, use_container_width=True)

        # Precision@k bar chart
        prec_cols = [c for c in mdf.columns if "Precision" in c]
        if prec_cols:
            fig_prec = px.bar(
                mdf.reset_index(), x="Method", y=prec_cols[0], color="Method",
                title=prec_cols[0],
                text_auto=".4f",
            )
            st.plotly_chart(fig_prec, use_container_width=True)
