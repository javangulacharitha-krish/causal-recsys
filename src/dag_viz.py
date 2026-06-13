"""
Causal DAG visualisation using matplotlib (no graphviz dependency).
Generates dag.png for the README.
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import numpy as np


def draw_dag(save_path: str = "results/dag.png"):
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set_xlim(-0.5, 3.5)
    ax.set_ylim(-0.5, 2.5)
    ax.axis("off")
    ax.set_facecolor("#fafafa")
    fig.patch.set_facecolor("#fafafa")

    # Node positions
    nodes = {
        "User\nFeatures":    (0.0, 2.0),
        "Item\nPopularity":  (1.5, 2.0),
        "Exposure\n(shown)": (0.75, 0.8),
        "Outcome\n(liked)":  (2.25, 0.8),
    }

    node_colors = {
        "User\nFeatures":   "#4C72B0",
        "Item\nPopularity": "#C44E52",   # red = confounder
        "Exposure\n(shown)":"#55A868",
        "Outcome\n(liked)": "#8172B2",
    }

    # Draw nodes
    for label, (x, y) in nodes.items():
        color = node_colors[label]
        circle = plt.Circle((x, y), 0.32, color=color, zorder=3, alpha=0.9)
        ax.add_patch(circle)
        ax.text(x, y, label, ha="center", va="center",
                fontsize=9, fontweight="bold", color="white", zorder=4)

    # Edges
    edges = [
        ("User\nFeatures",   "Exposure\n(shown)",  False),
        ("Item\nPopularity", "Exposure\n(shown)",  True),   # confounder edge
        ("Item\nPopularity", "Outcome\n(liked)",   True),   # confounder edge
        ("User\nFeatures",   "Outcome\n(liked)",   False),
        ("Exposure\n(shown)","Outcome\n(liked)",   False),
    ]

    for (src, dst, is_conf) in edges:
        sx, sy = nodes[src]
        dx, dy = nodes[dst]
        color  = "crimson" if is_conf else "#555555"
        lw     = 2.5       if is_conf else 1.8
        style  = "dashed"  if is_conf else "solid"
        ax.annotate(
            "",
            xy=(dx, dy), xytext=(sx, sy),
            arrowprops=dict(
                arrowstyle="->",
                color=color,
                lw=lw,
                linestyle=style,
                connectionstyle="arc3,rad=0.08",
            ),
            zorder=2,
        )

    # Confounder box annotation
    rect = mpatches.FancyBboxPatch(
        (1.05, 1.55), 0.9, 0.85,
        boxstyle="round,pad=0.05",
        linewidth=2, edgecolor="crimson", facecolor="none",
        linestyle="--", zorder=1,
    )
    ax.add_patch(rect)
    ax.text(2.1, 2.35, "Confounder", color="crimson", fontsize=9,
            style="italic", fontweight="bold")

    # Legend
    legend_items = [
        mpatches.Patch(color="#C44E52", label="Confounder (item_popularity)"),
        mpatches.Patch(color="#4C72B0", label="User features"),
        mpatches.Patch(color="#55A868", label="Treatment (exposure)"),
        mpatches.Patch(color="#8172B2", label="Outcome (liked)"),
    ]
    ax.legend(handles=legend_items, loc="lower left", fontsize=8,
              framealpha=0.8, title="Node type")

    ax.set_title(
        "Causal DAG — Recommendation System\n"
        "item_popularity confounds both exposure and outcome",
        fontsize=12, pad=10,
    )

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved DAG → {save_path}")


if __name__ == "__main__":
    import os
    os.makedirs("results", exist_ok=True)
    draw_dag()
