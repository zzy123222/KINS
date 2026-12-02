from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def save_q_curve(df: pd.DataFrame, out: str | Path, threshold: float = 0.8, title: str | None = None):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(df["checkpoint"], df["q_mean"], marker="o")
    if {"q_low", "q_high"}.issubset(df.columns):
        ax.fill_between(df["checkpoint"], df["q_low"], df["q_high"], alpha=0.2)
    ax.axhline(threshold, linestyle="--")
    ax.set_xlabel("Reasoning checkpoint (tokens)")
    ax.set_ylabel("Forced-stop correctness q(t)")
    if title:
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig(out, dpi=180)
    plt.close(fig)


def save_layer_heatmap(matrix: np.ndarray, out: str | Path, xlabels=None, ylabel="Layer", xlabel="Metric"):
    fig, ax = plt.subplots(figsize=(8, 5))
    im = ax.imshow(matrix, aspect="auto")
    fig.colorbar(im, ax=ax)
    ax.set_ylabel(ylabel); ax.set_xlabel(xlabel)
    if xlabels is not None:
        ax.set_xticks(range(len(xlabels))); ax.set_xticklabels(xlabels, rotation=45, ha="right")
    fig.tight_layout(); fig.savefig(out, dpi=180); plt.close(fig)
