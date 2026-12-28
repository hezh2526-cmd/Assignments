"""Figures created only from downloaded data and measured experiment results."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


plt.rcParams.update({"figure.dpi": 130, "savefig.dpi": 220, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10})
KERNEL_ORDER = ["linear", "rbf", "poly"]
PALETTE = {"linear": "#4263eb", "rbf": "#e8590c", "poly": "#2b8a3e"}


def finish(fig, path: Path):
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_examples(x, y, shape, classes, path, seed):
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(3, len(classes), figsize=(15, 5))
    for j, cls in enumerate(classes):
        idx = np.flatnonzero(y == cls)
        picks = rng.choice(idx, size=3, replace=len(idx) < 3)
        for i, k in enumerate(picks):
            axes[i, j].imshow(x[k].reshape(shape), cmap="gray")
            axes[i, j].axis("off")
            if i == 0:
                axes[i, j].set_title(f"Class {cls}")
    fig.suptitle("Image examples: three per class")
    finish(fig, path)


def plot_class_counts(rows, path):
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 4.6))
    sns.barplot(data=frame, x="class", y="count", hue="split", ax=ax)
    ax.set(title="Class distribution by split", xlabel="Digit", ylabel="Samples")
    finish(fig, path)


def plot_pca_scatter(x, y, seed, path):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(y), min(3500, len(y)), replace=False)
    z = PCA(n_components=2, svd_solver="randomized", random_state=seed).fit_transform(
        StandardScaler().fit_transform(x[idx])
    )
    fig, ax = plt.subplots(figsize=(7.5, 6))
    scatter = ax.scatter(z[:, 0], z[:, 1], c=y[idx].astype(int), s=7, alpha=.55, cmap="tab10")
    fig.colorbar(scatter, ax=ax, ticks=np.arange(10), label="Digit")
    ax.set(title="Training images projected to 2D PCA (visualization only)", xlabel="PC1", ylabel="PC2")
    finish(fig, path)


def plot_tuning(rows, path):
    frame = pd.DataFrame(rows)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2), sharey=True)
    for ax, kernel in zip(axes, KERNEL_ORDER):
        sub = frame[frame.kernel == kernel]
        for gamma, group in sub.groupby("gamma"):
            group = group.sort_values("C")
            ax.plot(group.C, group.OA, marker="o", label=f"gamma={gamma}")
        ax.set(xscale="log", ylim=(0, 1), title=f"{kernel} validation OA", xlabel="C")
        ax.grid(alpha=.2)
        ax.legend(fontsize=8)
    axes[0].set_ylabel("OA")
    finish(fig, path)


def plot_metric_comparison(rows, path):
    frame = pd.DataFrame(rows).melt(id_vars="kernel", value_vars=["OA", "AA", "Kappa"],
                                    var_name="metric", value_name="value")
    fig, ax = plt.subplots(figsize=(8.6, 5))
    sns.barplot(data=frame, x="metric", y="value", hue="kernel", hue_order=KERNEL_ORDER,
                palette=PALETTE, ax=ax)
    ax.set(title="Held-out test metrics", ylim=(0, 1), xlabel="Metric", ylabel="Value")
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=2, fontsize=8)
    finish(fig, path)


def plot_confusion(cm, classes, normalized, path):
    data = cm.astype(float)
    if normalized:
        data = np.divide(data, data.sum(axis=1, keepdims=True), out=np.zeros_like(data),
                         where=data.sum(axis=1, keepdims=True) != 0)
    fig, ax = plt.subplots(figsize=(8, 6.7))
    sns.heatmap(data, annot=True, fmt=".2f" if normalized else ".0f", cmap="Blues", square=True,
                xticklabels=classes, yticklabels=classes, cbar=True, ax=ax)
    ax.set(title="Confusion matrix (row normalized)" if normalized else "Confusion matrix (counts)",
           xlabel="Predicted digit", ylabel="True digit")
    finish(fig, path)


def plot_predictions(x, y, pred, shape, path, seed):
    rng = np.random.default_rng(seed)
    correct = np.flatnonzero(y == pred)
    wrong = np.flatnonzero(y != pred)
    fig, axes = plt.subplots(2, 10, figsize=(15, 3.8))
    for row, pool in enumerate((correct, wrong)):
        picks = rng.choice(pool, size=min(10, len(pool)), replace=False) if len(pool) else []
        for j, ax in enumerate(axes[row]):
            ax.axis("off")
            if j < len(picks):
                k = picks[j]
                ax.imshow(x[k].reshape(shape), cmap="gray")
                ax.set_title(f"T:{y[k]} P:{pred[k]}", fontsize=8)
    axes[0, 0].set_ylabel("Correct", rotation=90)
    axes[1, 0].set_ylabel("Errors", rotation=90)
    fig.suptitle("Representative test predictions (deterministic sample)")
    finish(fig, path)


def plot_mistake_pairs(rows, path):
    frame = pd.DataFrame(rows).sort_values("count", ascending=False).head(15)
    labels = frame.true_class + " → " + frame.predicted_class
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    ax.barh(labels.iloc[::-1], frame["count"].iloc[::-1], color="#d9480f")
    ax.set(title="Most frequent misclassification pairs", xlabel="Count", ylabel="True → predicted")
    finish(fig, path)


def plot_per_class(rows, path):
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.barplot(data=frame, x="class", y="recall", hue="kernel", hue_order=KERNEL_ORDER,
                palette=PALETTE, ax=ax)
    ax.set(title="Test recall by digit", xlabel="Digit", ylabel="Recall", ylim=(0, 1))
    finish(fig, path)


def plot_support_vectors(rows, path):
    frame = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10, 4.8))
    sns.barplot(data=frame, x="class", y="n_support", hue="kernel", hue_order=KERNEL_ORDER,
                palette=PALETTE, ax=ax)
    ax.set(title="Support vector count by class", xlabel="Digit", ylabel="Count")
    finish(fig, path)


def plot_learning_curve(rows, path):
    frame = pd.DataFrame(rows).sort_values("train_count")
    fig, ax = plt.subplots(figsize=(6.8, 4.5))
    for metric in ("OA", "AA", "Kappa"):
        ax.plot(frame.train_count, frame[metric], marker="o", label=metric)
    ax.set(title="Test metrics versus training subset size", xlabel="Training samples", ylabel="Metric", ylim=(0, 1))
    ax.grid(alpha=.2)
    ax.legend()
    finish(fig, path)
