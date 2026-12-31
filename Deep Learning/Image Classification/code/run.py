"""Reproducible five-model image-classification experiment. Run --help for options."""
from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import sklearn
import torch
from sklearn.metrics import (accuracy_score, classification_report, cohen_kappa_score,
                             confusion_matrix, f1_score, precision_score, recall_score)
from torch import nn
from torch.utils.data import DataLoader

from data import ImageDataset, load_data
from models import build_model
import figures

PROJECT = Path(__file__).resolve().parents[1]
MODEL_NAMES = ("mlp", "lenet", "alexnet", "googlenet", "resnet")


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def save_csv(path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    if columns is None:
        if not rows:
            return
        columns = list(rows[0])
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def worker_seed(worker_id):
    value = torch.initial_seed() % (2 ** 32)
    np.random.seed(value)
    random.seed(value)


def loader(dataset, batch, shuffle, seed, workers, device):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=workers,
                      pin_memory=device.type == "cuda", worker_init_fn=worker_seed,
                      generator=generator)


def evaluate(model, data_loader, device, criterion):
    model.eval()
    total_loss, total = 0.0, 0
    truths, predictions = [], []
    start = time.perf_counter()
    with torch.inference_mode():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += criterion(logits, labels).item() * len(labels)
            total += len(labels)
            truths.extend(labels.cpu().tolist())
            predictions.extend(logits.argmax(dim=1).cpu().tolist())
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    true = np.asarray(truths, dtype=np.int64)
    pred = np.asarray(predictions, dtype=np.int64)
    return {"loss": total_loss / total, "accuracy": accuracy_score(true, pred),
            "true": true, "pred": pred, "seconds": elapsed}


def fit(model, train_loader, val_loader, device, args, checkpoint):
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.CrossEntropyLoss()
    history = []
    best_loss = float("inf")
    best_epoch = 0
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(labels)
            correct += (logits.argmax(dim=1) == labels).sum().item()
            seen += len(labels)
        validation = evaluate(model, val_loader, device, criterion)
        row = {"epoch": epoch, "train_loss": loss_sum / seen,
               "train_accuracy": correct / seen, "val_loss": validation["loss"],
               "val_accuracy": validation["accuracy"]}
        history.append(row)
        print(f"  epoch {epoch:02d}: train acc={row['train_accuracy']:.4f}, "
              f"val acc={row['val_accuracy']:.4f}, val loss={row['val_loss']:.4f}", flush=True)
        if validation["loss"] < best_loss - 1e-5:
            best_loss, best_epoch = validation["loss"], epoch
            torch.save(model.state_dict(), checkpoint)
        if epoch - best_epoch >= args.patience:
            break
    if device.type == "cuda":
        torch.cuda.synchronize()
    train_seconds = time.perf_counter() - started
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
    return history, best_epoch, train_seconds


def model_metrics(dataset_name, model_name, true, pred, parameters, best_epoch,
                  train_seconds, inference_seconds):
    return {"dataset": dataset_name, "model": model_name, "parameters": parameters,
            "best_epoch": best_epoch, "train_seconds": round(train_seconds, 3),
            "inference_seconds": round(inference_seconds, 3),
            "oa": accuracy_score(true, pred),
            "aa": recall_score(true, pred, labels=list(range(10)), average="macro", zero_division=0),
            "kappa": cohen_kappa_score(true, pred, labels=list(range(10))),
            "macro_precision": precision_score(true, pred, labels=list(range(10)), average="macro", zero_division=0),
            "macro_recall": recall_score(true, pred, labels=list(range(10)), average="macro", zero_division=0),
            "macro_f1": f1_score(true, pred, labels=list(range(10)), average="macro", zero_division=0)}


def dataset_outputs(bundle, root):
    tables, figs = root / "tables", root / "figures"
    tables.mkdir(parents=True, exist_ok=True)
    figs.mkdir(parents=True, exist_ok=True)
    save_json(tables / "dataset_info.json", {
        "name": bundle.name, "source": bundle.source, "class_names": bundle.class_names,
        "n_classes": 10, "input_size": [1, bundle.image_size, bundle.image_size],
        "original_image_sizes": bundle.original_sizes,
        "original_train_count": len(bundle.train_labels), "train_count": len(bundle.train_idx),
        "validation_count": len(bundle.val_idx), "test_count": len(bundle.test_labels)})
    save_csv(tables / "split_manifest.csv",
             ({"original_train_index": i, "label": int(bundle.train_labels[i]), "split": split}
              for split, indices in (("train", bundle.train_idx), ("validation", bundle.val_idx))
              for i in indices))
    save_csv(tables / "class_counts.csv",
             ({"class_id": i, "class_name": bundle.class_names[i],
               "train": int(np.sum(bundle.train_labels[bundle.train_idx] == i)),
               "validation": int(np.sum(bundle.train_labels[bundle.val_idx] == i)),
               "test": int(np.sum(bundle.test_labels == i))} for i in range(10)))
    figures.class_distribution(bundle, figs / "class_distribution.png")
    figures.sample_grid(ImageDataset(bundle.train_images, bundle.train_labels,
                                     bundle.image_size, bundle.train_idx), bundle.class_names,
                        figs / "sample_grid.png")


def run_dataset(bundle, args, device):
    root = args.results / bundle.name
    tables, figs, weights = root / "tables", root / "figures", root / "weights"
    for folder in (tables, figs, weights):
        folder.mkdir(parents=True, exist_ok=True)
    dataset_outputs(bundle, root)
    train_set = ImageDataset(bundle.train_images, bundle.train_labels, bundle.image_size, bundle.train_idx)
    val_set = ImageDataset(bundle.train_images, bundle.train_labels, bundle.image_size, bundle.val_idx)
    if args.ablations_only:
        comparison = tables / "model_comparison.csv"
        if not comparison.is_file():
            raise FileNotFoundError(
                f"Cannot start ablations: missing completed main-model table {comparison}. "
                "Wait for the current run to print '[fashion] Ablation depth_1' before stopping."
            )
        with comparison.open(newline="", encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        if {row["model"] for row in rows} != set(MODEL_NAMES):
            raise ValueError(f"Main-model table is incomplete: {comparison}")
        for row in rows:
            for key in ("oa", "aa", "kappa", "macro_precision", "macro_recall", "macro_f1"):
                row[key] = float(row[key])
        print(f"[{bundle.name}] Reusing five completed main-model results", flush=True)
        run_ablations(bundle, train_set, val_set, args, device, root)
        return rows
    test_set = ImageDataset(bundle.test_images, bundle.test_labels, bundle.image_size)
    criterion = nn.CrossEntropyLoss()
    rows, histories, recalls = [], {}, {}
    test_loader = loader(test_set, args.batch_size, False, args.seed, args.workers, device)
    for name in MODEL_NAMES:
        print(f"[{bundle.name}] Training {name}", flush=True)
        seed_everything(args.seed)
        model = build_model(name, bundle.image_size)
        params = sum(p.numel() for p in model.parameters())
        train_loader = loader(train_set, args.batch_size, True, args.seed, args.workers, device)
        val_loader = loader(val_set, args.batch_size, False, args.seed, args.workers, device)
        history, best_epoch, train_time = fit(model, train_loader, val_loader, device, args,
                                              weights / f"{name}.pt")
        result = evaluate(model, test_loader, device, criterion)
        row = model_metrics(bundle.name, name, result["true"], result["pred"], params,
                            best_epoch, train_time, result["seconds"])
        rows.append(row)
        histories[name] = history
        save_csv(tables / f"history_{name}.csv", history)
        save_csv(tables / f"predictions_{name}.csv",
                 ({"test_index": i, "true": int(t), "predicted": int(p), "correct": int(t == p)}
                  for i, (t, p) in enumerate(zip(result["true"], result["pred"]))))
        report = classification_report(result["true"], result["pred"], labels=list(range(10)),
                                       output_dict=True, zero_division=0)
        per_class = [{"class_id": i, "class_name": bundle.class_names[i],
                      "precision": report[str(i)]["precision"], "recall": report[str(i)]["recall"],
                      "f1": report[str(i)]["f1-score"], "support": report[str(i)]["support"]}
                     for i in range(10)]
        save_csv(tables / f"per_class_{name}.csv", per_class)
        recalls[name] = [r["recall"] for r in per_class]
        cm = confusion_matrix(result["true"], result["pred"], labels=list(range(10)))
        save_csv(tables / f"confusion_{name}.csv",
                 ({"true_class": bundle.class_names[i], **{bundle.class_names[j]: int(cm[i, j])
                   for j in range(10)}} for i in range(10)))
        figures.confusion(cm, bundle.class_names, figs / f"confusion_{name}_counts.png")
        figures.confusion(cm, bundle.class_names, figs / f"confusion_{name}_normalized.png", True)
        figures.predictions_grid(test_set, result["true"], result["pred"], bundle.class_names,
                                 figs / f"predictions_{name}.png")
        figures.predictions_grid(test_set, result["true"], result["pred"], bundle.class_names,
                                 figs / f"errors_{name}.png", mistakes=True)
        print(f"  test OA={row['oa']:.4f}, AA={row['aa']:.4f}, Kappa={row['kappa']:.4f}", flush=True)
    save_csv(tables / "model_comparison.csv", rows)
    figures.learning_curves(histories, figs / "learning_curves.png")
    figures.metric_comparison(rows, figs / "model_metrics.png")
    figures.per_class_recall(recalls, bundle.class_names, figs / "per_class_recall.png")
    figures.complexity(rows, figs / "parameters_vs_accuracy.png")
    if not args.skip_ablations:
        run_ablations(bundle, train_set, val_set, args, device, root)
    return rows


def run_ablations(bundle, train_set, val_set, args, device, root):
    rows = []
    weights = root / "weights" / "ablations"
    weights.mkdir(parents=True, exist_ok=True)
    table = root / "tables" / "ablations.csv"
    previous = {}
    if args.resume_ablations and table.is_file():
        with table.open(newline="", encoding="utf-8-sig") as stream:
            previous = {(row["study"], int(row["value"])): row
                        for row in csv.DictReader(stream)}
    studies = (("depth", (1, 2, 3)), ("width", (16, 24, 32)),
               ("batch", (32, 64, 128)))
    for study, values in studies:
        for value in values:
            blocks = value if study == "depth" else 2
            width = value if study == "width" else 24
            batch = value if study == "batch" else args.batch_size
            label = f"{study}_{value}"
            seed_everything(args.seed)
            model = build_model("resnet", bundle.image_size, blocks=blocks, width=width)
            params = sum(p.numel() for p in model.parameters())
            val_loader = loader(val_set, batch, False, args.seed, args.workers, device)
            history_file = root / "tables" / f"history_{label}.csv"
            checkpoint = weights / f"{label}.pt"
            if args.resume_ablations and history_file.is_file() and checkpoint.is_file():
                with history_file.open(newline="", encoding="utf-8-sig") as stream:
                    history = list(csv.DictReader(stream))
                if not history:
                    raise ValueError(f"Empty history file: {history_file}")
                best_epoch = int(min(history, key=lambda row: float(row["val_loss"]))["epoch"])
                model.to(device)
                model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True))
                seconds = previous.get((study, value), {}).get("train_seconds") or None
                print(f"[{bundle.name}] Reusing completed ablation {label}", flush=True)
            else:
                print(f"[{bundle.name}] Training ablation {label}", flush=True)
                train_loader = loader(train_set, batch, True, args.seed, args.workers, device)
                history, best_epoch, seconds = fit(model, train_loader, val_loader, device, args,
                                                    checkpoint)
                save_csv(history_file, history)
            best = evaluate(model, val_loader, device, nn.CrossEntropyLoss())
            rows.append({"dataset": bundle.name, "study": study, "value": value,
                         "blocks_per_stage": blocks, "width": width, "batch_size": batch,
                         "parameters": params, "best_epoch": best_epoch,
                         "selected_val_accuracy": best["accuracy"], "selected_val_loss": best["loss"],
                         "train_seconds": round(float(seconds), 3) if seconds is not None else None})
            save_csv(table, rows)
    figures.ablation(rows, root / "figures" / "ablations.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=("mnist", "fashion", "hwdb"),
                        default=["mnist", "fashion", "hwdb"])
    parser.add_argument("--data-root", type=Path, default=PROJECT / "data")
    parser.add_argument("--results", type=Path, default=PROJECT / "results")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--offline", action="store_true", help="Do not download MNIST/Fashion-MNIST")
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--ablations-only", action="store_true",
                        help="Reuse completed main-model results and train only ResNet ablations")
    parser.add_argument("--resume-ablations", action="store_true",
                        help="With --ablations-only, skip ablations having both history CSV and weight file")
    args = parser.parse_args()
    if args.ablations_only and args.skip_ablations:
        parser.error("--ablations-only and --skip-ablations cannot be used together")
    if args.resume_ablations and not args.ablations_only:
        parser.error("--resume-ablations requires --ablations-only")
    if not (0 < args.val_fraction < 0.5) or min(args.epochs, args.patience, args.batch_size) < 1:
        parser.error("Invalid validation fraction, epochs, patience or batch size")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          "cpu" if args.device == "auto" else args.device)
    args.results.mkdir(parents=True, exist_ok=True)
    save_json(args.results / "run_config.json", {
        "datasets": args.datasets, "epochs": args.epochs, "patience": args.patience,
        "batch_size": args.batch_size, "lr": args.lr, "weight_decay": args.weight_decay,
        "val_fraction": args.val_fraction, "seed": args.seed, "workers": args.workers,
        "device": str(device), "skip_ablations": args.skip_ablations,
        "python": platform.python_version(), "torch": torch.__version__,
        "numpy": np.__version__, "scikit_learn": sklearn.__version__,
        "machine": platform.platform()})
    all_rows = []
    for name in args.datasets:
        bundle = load_data(name, args.data_root, args.seed, args.val_fraction, not args.offline)
        all_rows.extend(run_dataset(bundle, args, device))
    # Include completed datasets from an earlier run, so resuming with
    # --datasets fashion hwdb retains MNIST in the final comparison.
    for name in ("mnist", "fashion", "hwdb"):
        if name in args.datasets:
            continue
        table = args.results / name / "tables" / "model_comparison.csv"
        if table.is_file():
            with table.open(newline="", encoding="utf-8-sig") as stream:
                for row in csv.DictReader(stream):
                    for key in ("oa", "aa", "kappa", "macro_precision", "macro_recall", "macro_f1"):
                        row[key] = float(row[key])
                    all_rows.append(row)
    summary = args.results / "summary"
    save_csv(summary / "all_models.csv", all_rows)
    figures.cross_dataset(all_rows, summary / "cross_dataset_accuracy.png")
    print(f"Finished. Results: {args.results}")


if __name__ == "__main__":
    main()
