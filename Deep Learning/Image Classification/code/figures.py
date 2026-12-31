"""Standalone PNG figures for later report writing."""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def _save(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def class_distribution(bundle, path):
    counts = [np.bincount(bundle.train_labels[bundle.train_idx], minlength=10),
              np.bincount(bundle.train_labels[bundle.val_idx], minlength=10),
              np.bincount(bundle.test_labels, minlength=10)]
    x = np.arange(10)
    plt.figure(figsize=(11, 4))
    for offset, values, name in zip((-0.25, 0, 0.25), counts, ("Train", "Validation", "Test")):
        plt.bar(x + offset, values, width=0.24, label=name)
    plt.xticks(x, bundle.class_names, rotation=30)
    plt.ylabel("Samples")
    plt.title(f"{bundle.name}: class distribution")
    plt.legend()
    _save(path)


def sample_grid(dataset, class_names, path, per_class=5):
    indices = []
    labels = np.asarray(dataset.labels)[dataset.indices]
    for label in range(10):
        matches = np.flatnonzero(labels == label)[:per_class]
        indices.append(matches)
    fig, axes = plt.subplots(10, per_class, figsize=(per_class * 1.7, 14))
    for label, matches in enumerate(indices):
        for col, pos in enumerate(matches):
            image, _ = dataset[int(pos)]
            axes[label, col].imshow(image.squeeze(0), cmap="gray", vmin=0, vmax=1)
            axes[label, col].set_axis_off()
            if col == 0:
                axes[label, col].set_title(str(class_names[label]), fontsize=9)
    fig.suptitle("Training samples", fontsize=14)
    _save(path)


def learning_curves(histories, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for name, rows in histories.items():
        epoch = [r["epoch"] for r in rows]
        axes[0].plot(epoch, [r["train_loss"] for r in rows], label=f"{name} train", alpha=0.65)
        axes[0].plot(epoch, [r["val_loss"] for r in rows], label=f"{name} val")
        axes[1].plot(epoch, [r["train_accuracy"] for r in rows], label=f"{name} train", alpha=0.65)
        axes[1].plot(epoch, [r["val_accuracy"] for r in rows], label=f"{name} val")
    axes[0].set(xlabel="Epoch", ylabel="Cross-entropy", title="Loss")
    axes[1].set(xlabel="Epoch", ylabel="Accuracy", title="Accuracy", ylim=(0, 1.02))
    for ax in axes:
        ax.grid(alpha=0.2)
        ax.legend(fontsize=7, ncol=2)
    _save(path)


def confusion(cm, class_names, path, normalized=False):
    values = cm.astype(float)
    if normalized:
        values = np.divide(values, values.sum(axis=1, keepdims=True),
                           out=np.zeros_like(values), where=values.sum(axis=1, keepdims=True) != 0)
    plt.figure(figsize=(7, 6))
    plt.imshow(values, cmap="Blues", vmin=0, vmax=1 if normalized else None)
    plt.colorbar(label="Rate" if normalized else "Count")
    plt.xticks(range(10), class_names, rotation=45)
    plt.yticks(range(10), class_names)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("Confusion matrix" + (" (row-normalized)" if normalized else ""))
    for i in range(10):
        for j in range(10):
            value = f"{values[i,j]:.2f}" if normalized else str(int(values[i,j]))
            plt.text(j, i, value, ha="center", va="center", fontsize=7)
    _save(path)


def predictions_grid(dataset, true, pred, class_names, path, mistakes=False, limit=20):
    positions = np.flatnonzero(true != pred) if mistakes else np.arange(len(true))
    positions = positions[:limit]
    if len(positions) == 0:
        plt.figure(figsize=(5, 2))
        plt.text(0.5, 0.5, "No misclassified test samples", ha="center", va="center")
        plt.axis("off")
        _save(path)
        return
    rows = int(np.ceil(len(positions) / 5))
    fig, axes = plt.subplots(rows, 5, figsize=(10, 2.2 * rows), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, pos in zip(axes.flat, positions):
        image, _ = dataset[int(pos)]
        ax.imshow(image.squeeze(0), cmap="gray", vmin=0, vmax=1)
        ax.set_title(f"T:{class_names[true[pos]]} P:{class_names[pred[pos]]}", fontsize=8,
                     color="crimson" if true[pos] != pred[pos] else "darkgreen")
    fig.suptitle("Misclassified examples" if mistakes else "Test predictions")
    _save(path)


def metric_comparison(rows, path):
    names = [r["model"] for r in rows]
    x = np.arange(len(rows))
    plt.figure(figsize=(9, 4))
    for offset, key, label in [(-0.25, "oa", "OA"), (0, "aa", "AA"), (0.25, "macro_f1", "Macro F1")]:
        plt.bar(x + offset, [r[key] for r in rows], width=0.24, label=label)
    plt.xticks(x, names)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Test metrics by model")
    plt.legend()
    _save(path)


def per_class_recall(rows, class_names, path):
    x = np.arange(10)
    plt.figure(figsize=(11, 4))
    width = 0.8 / len(rows)
    for i, (name, recalls) in enumerate(rows.items()):
        plt.bar(x - 0.4 + (i + 0.5) * width, recalls, width=width, label=name)
    plt.xticks(x, class_names, rotation=30)
    plt.ylim(0, 1.05)
    plt.ylabel("Recall")
    plt.title("Per-class test recall")
    plt.legend()
    _save(path)


def complexity(rows, path):
    plt.figure(figsize=(7, 5))
    for r in rows:
        plt.scatter(r["parameters"] / 1e6, r["oa"], s=75)
        plt.annotate(r["model"], (r["parameters"] / 1e6, r["oa"]), xytext=(4, 4), textcoords="offset points")
    plt.xlabel("Parameters (millions)")
    plt.ylabel("Test OA")
    plt.title("Complexity versus accuracy")
    plt.grid(alpha=0.2)
    _save(path)


def ablation(rows, path):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for ax, kind, xlabel in zip(axes, ("depth", "width", "batch"),
                                ("Blocks per stage", "Base channels", "Batch size")):
        group = sorted((r for r in rows if r["study"] == kind), key=lambda r: r["value"])
        ax.plot([r["value"] for r in group], [r["selected_val_accuracy"] for r in group], "o-")
        for r in group:
            ax.annotate(f'{r["parameters"]/1e6:.2f}M',
                        (r["value"], r["selected_val_accuracy"]), xytext=(0, 6),
                        textcoords="offset points", ha="center", fontsize=8)
        ax.set(xlabel=xlabel, ylabel="Accuracy at best validation loss", title=kind.capitalize())
        ax.grid(alpha=0.2)
    _save(path)


def cross_dataset(rows, path):
    datasets = sorted({r["dataset"] for r in rows})
    models = ["mlp", "lenet", "alexnet", "googlenet", "resnet"]
    matrix = np.array([[next((r["oa"] for r in rows if r["dataset"] == d and r["model"] == m), np.nan)
                        for m in models] for d in datasets])
    plt.figure(figsize=(8, 4))
    plt.imshow(matrix, cmap="Blues", vmin=0, vmax=1)
    plt.colorbar(label="Test OA")
    plt.xticks(range(len(models)), models)
    plt.yticks(range(len(datasets)), datasets)
    for i in range(len(datasets)):
        for j in range(len(models)):
            plt.text(j, i, f"{matrix[i,j]:.3f}" if np.isfinite(matrix[i,j]) else "-",
                     ha="center", va="center")
    plt.title("Cross-dataset model comparison")
    _save(path)
