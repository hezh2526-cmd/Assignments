"""Two-image-dataset SVM experiment. Nothing runs when this file is imported."""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from plotting import (
    plot_class_counts,
    plot_confusion,
    plot_examples,
    plot_learning_curve,
    plot_metric_comparison,
    plot_mistake_pairs,
    plot_per_class,
    plot_pca_scatter,
    plot_predictions,
    plot_support_vectors,
    plot_tuning,
)


DATASETS = {
    "usps": {"openml_id": 41082, "shape": (16, 16), "expected_features": 256},
    "mnist": {"openml_id": 554, "shape": (28, 28), "expected_features": 784},
}
KERNELS = ("linear", "rbf", "poly")


@dataclass(frozen=True)
class Settings:
    seed: int = 42
    test_size: float = 0.15
    val_size: float = 0.15
    mnist_max_samples: int = 12000
    pca_components: int = 100
    c_values: tuple[float, ...] = (0.1, 1.0, 10.0)
    gamma_values: tuple[str, ...] = ("scale", "auto")
    poly_degree: int = 3
    learning_fractions: tuple[float, ...] = (0.25, 0.5, 1.0)


def load_dataset(name: str, cache_dir: Path, settings: Settings):
    spec = DATASETS[name]
    x, y = fetch_openml(
        data_id=spec["openml_id"],
        as_frame=False,
        return_X_y=True,
        data_home=cache_dir,
        parser="auto",
    )
    x = np.asarray(x, dtype=np.float32)
    numeric_y = pd.to_numeric(pd.Series(np.asarray(y)), errors="raise").to_numpy()
    if not np.isfinite(numeric_y).all() or not np.equal(numeric_y, np.floor(numeric_y)).all():
        raise ValueError(f"{name}: labels must be finite integer digits")
    y = numeric_y.astype(int).astype(str)
    if x.ndim != 2 or x.shape[1] != spec["expected_features"]:
        raise ValueError(f"{name}: unexpected feature shape {x.shape}")
    if not np.isfinite(x).all():
        raise ValueError(f"{name}: non-finite pixel values")
    # Some USPS distributions encode the zero digit as 10.
    if name == "usps" and set(y) == set(map(str, range(1, 11))):
        y = np.where(y == "10", "0", y)
    classes = [str(i) for i in range(10)]
    if set(y) != set(classes):
        raise ValueError(f"{name}: unexpected class labels {sorted(set(y))}")
    source_indices = np.arange(len(y))
    if name == "mnist" and settings.mnist_max_samples < len(y):
        source_indices, _ = train_test_split(
            source_indices,
            train_size=settings.mnist_max_samples,
            stratify=y,
            random_state=settings.seed,
        )
        source_indices = np.sort(source_indices)
        x, y = x[source_indices], y[source_indices]
    return x, y, source_indices, classes, spec["shape"]


def split_indices(y: np.ndarray, settings: Settings):
    all_idx = np.arange(len(y))
    train_val, test = train_test_split(
        all_idx, test_size=settings.test_size, stratify=y, random_state=settings.seed
    )
    relative_val = settings.val_size / (1.0 - settings.test_size)
    train, val = train_test_split(
        train_val,
        test_size=relative_val,
        stratify=y[train_val],
        random_state=settings.seed + 1,
    )
    return np.sort(train), np.sort(val), np.sort(test)


def make_pipeline(kernel: str, c: float, gamma: str, settings: Settings, n_train: int):
    components = min(settings.pca_components, n_train - 1)
    if components < 2:
        raise ValueError("At least three training samples are required")
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("pca", PCA(n_components=components, svd_solver="randomized", random_state=settings.seed)),
            ("svm", SVC(kernel=kernel, C=c, gamma=gamma, degree=settings.poly_degree, cache_size=1000)),
        ]
    )


def evaluate(y_true, y_pred, classes):
    return {
        "OA": accuracy_score(y_true, y_pred),
        "AA": recall_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
        "Kappa": cohen_kappa_score(y_true, y_pred, labels=classes),
        "Macro_Precision": precision_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
        "Macro_F1": f1_score(y_true, y_pred, labels=classes, average="macro", zero_division=0),
    }


def candidates(settings: Settings):
    for kernel in KERNELS:
        for c in settings.c_values:
            gammas = ("scale",) if kernel == "linear" else settings.gamma_values
            for gamma in gammas:
                yield kernel, c, gamma


def save_csv(rows, path: Path):
    pd.DataFrame(rows).to_csv(path, index=False, encoding="utf-8-sig")


def run_one(name: str, root: Path, settings: Settings, do_learning_curve: bool):
    out = root / "results" / name
    tables, figures = out / "tables", out / "figures"
    for folder in (tables, figures):
        folder.mkdir(parents=True, exist_ok=True)
    x, y, source_indices, classes, shape = load_dataset(name, root / "data" / "openml_cache", settings)
    train, val, test = split_indices(y, settings)
    assert len(set(train) & set(val)) == len(set(train) & set(test)) == len(set(val) & set(test)) == 0

    split_names = np.full(len(y), "", dtype=object)
    split_names[train], split_names[val], split_names[test] = "train", "validation", "test"
    save_csv(
        [{"source_index": int(source_indices[i]), "class": y[i], "split": split_names[i]} for i in range(len(y))],
        tables / "split_manifest.csv",
    )
    split_counts = []
    for split_name, idx in (("train", train), ("validation", val), ("test", test)):
        counts = pd.Series(y[idx]).value_counts()
        split_counts.extend({"split": split_name, "class": cls, "count": int(counts.get(cls, 0))} for cls in classes)
    save_csv(split_counts, tables / "split_class_counts.csv")
    (tables / "dataset_info.json").write_text(
        json.dumps(
            {"dataset": name, "openml_id": DATASETS[name]["openml_id"], "n_samples_used": len(y),
             "n_features": x.shape[1], "image_shape": shape, "n_classes": len(classes),
             "train_count": len(train), "validation_count": len(val), "test_count": len(test),
             "sampling_note": "MNIST stratified subset" if name == "mnist" and len(y) < 70000 else "full downloaded dataset"},
            ensure_ascii=False, indent=2,
        ), encoding="utf-8"
    )
    plot_examples(x, y, shape, classes, figures / "dataset_examples.png", settings.seed)
    plot_class_counts(split_counts, figures / "class_distribution.png")
    plot_pca_scatter(x[train], y[train], settings.seed, figures / "pca_2d_train.png")

    tuning = []
    best_per_kernel = {}
    for kernel, c, gamma in candidates(settings):
        model = make_pipeline(kernel, c, gamma, settings, len(train))
        model.fit(x[train], y[train])
        pred = model.predict(x[val])
        metrics = evaluate(y[val], pred, classes)
        row = {"kernel": kernel, "C": c, "gamma": gamma, "degree": settings.poly_degree if kernel == "poly" else "", **metrics}
        tuning.append(row)
        incumbent = best_per_kernel.get(kernel)
        # Maximize validation OA; AA breaks ties, then prefer the smaller C.
        rank = (metrics["OA"], metrics["AA"], -c, gamma)
        if incumbent is None or rank > incumbent[0]:
            best_per_kernel[kernel] = (rank, c, gamma)
    save_csv(tuning, tables / "validation_grid.csv")
    plot_tuning(tuning, figures / "validation_grid.png")

    train_val = np.sort(np.concatenate([train, val]))
    test_metrics, per_class_rows, support_rows = [], [], []
    for kernel in KERNELS:
        _, c, gamma = best_per_kernel[kernel]
        model = make_pipeline(kernel, c, gamma, settings, len(train_val))
        model.fit(x[train_val], y[train_val])
        pred = model.predict(x[test])
        metrics = evaluate(y[test], pred, classes)
        test_metrics.append({"dataset": name, "kernel": kernel, "C": c, "gamma": gamma, **metrics})
        report = classification_report(y[test], pred, labels=classes, output_dict=True, zero_division=0)
        per_class_rows.extend(
            {"dataset": name, "kernel": kernel, "class": cls, **report[cls]} for cls in classes
        )
        support_rows.extend(
            {"dataset": name, "kernel": kernel, "class": cls, "n_support": int(n)}
            for cls, n in zip(classes, model.named_steps["svm"].n_support_)
        )
        cm = confusion_matrix(y[test], pred, labels=classes)
        save_csv(
            [{"true_class": cls, **{f"pred_{p}": int(cm[i, j]) for j, p in enumerate(classes)}} for i, cls in enumerate(classes)],
            tables / f"confusion_{kernel}.csv",
        )
        save_csv(
            [{"source_index": int(source_indices[i]), "true": y[i], "predicted": p, "correct": bool(y[i] == p)}
             for i, p in zip(test, pred)],
            tables / f"predictions_{kernel}.csv",
        )
        pair_rows = [
            {"true_class": classes[i], "predicted_class": classes[j], "count": int(cm[i, j])}
            for i in range(len(classes)) for j in range(len(classes)) if i != j
        ]
        save_csv(pair_rows, tables / f"mistake_pairs_{kernel}.csv")
        plot_confusion(cm, classes, False, figures / f"confusion_{kernel}_counts.png")
        plot_confusion(cm, classes, True, figures / f"confusion_{kernel}_normalized.png")
        plot_predictions(x[test], y[test], pred, shape, figures / f"predictions_{kernel}.png", settings.seed)
        plot_mistake_pairs(pair_rows, figures / f"mistake_pairs_{kernel}.png")
        if do_learning_curve:
            curve_rows = []
            for fraction in settings.learning_fractions:
                if fraction == 1.0:
                    fit_idx = train_val
                else:
                    fit_idx, _ = train_test_split(
                        train_val, train_size=fraction, stratify=y[train_val], random_state=settings.seed
                    )
                partial_model = make_pipeline(kernel, c, gamma, settings, len(fit_idx))
                partial_model.fit(x[fit_idx], y[fit_idx])
                partial_pred = partial_model.predict(x[test])
                curve_rows.append({"kernel": kernel, "fraction": fraction, "train_count": len(fit_idx),
                                   **evaluate(y[test], partial_pred, classes)})
            save_csv(curve_rows, tables / f"learning_curve_{kernel}.csv")
            plot_learning_curve(curve_rows, figures / f"learning_curve_{kernel}.png")
    save_csv(test_metrics, tables / "test_metrics.csv")
    save_csv(per_class_rows, tables / "per_class_metrics.csv")
    save_csv(support_rows, tables / "support_vectors.csv")
    plot_metric_comparison(test_metrics, figures / "test_metric_comparison.png")
    plot_per_class(per_class_rows, figures / "per_class_recall.png")
    plot_support_vectors(support_rows, figures / "support_vectors.png")
    selected = max(tuning, key=lambda row: (row["OA"], row["AA"], -row["C"], row["kernel"]))
    (tables / "selection.json").write_text(
        json.dumps({"criterion": "validation OA, then AA, then smaller C", "overall_validation_winner": selected,
                    "note": "Test set is evaluated once per kernel after tuning on validation data."}, indent=2),
        encoding="utf-8",
    )
    print(f"{name}: wrote tables and figures to {out}")


def main():
    parser = argparse.ArgumentParser(description="USPS + MNIST SVM kernel comparison")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--datasets", nargs="+", choices=sorted(DATASETS), default=["usps", "mnist"])
    parser.add_argument("--mnist-max-samples", type=int, default=12000)
    parser.add_argument("--learning-curve", action="store_true", help="Additional SVM fits; may be slow")
    args = parser.parse_args()
    if args.mnist_max_samples < 100:
        parser.error("--mnist-max-samples must be at least 100")
    settings = Settings(mnist_max_samples=args.mnist_max_samples)
    root = args.project_root.resolve()
    root.joinpath("results").mkdir(parents=True, exist_ok=True)
    root.joinpath("results", "run_config.json").write_text(
        json.dumps({"settings": asdict(settings), "datasets": args.datasets, "learning_curve": args.learning_curve,
                    "python": platform.python_version(), "sklearn": sklearn.__version__, "numpy": np.__version__},
                   ensure_ascii=False, indent=2), encoding="utf-8"
    )
    for name in args.datasets:
        run_one(name, root, settings, args.learning_curve)
    plt.close("all")


if __name__ == "__main__":
    main()
