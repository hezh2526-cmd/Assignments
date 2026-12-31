"""Dataset loading. No split is inferred from the test set."""
from __future__ import annotations

from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import struct

import numpy as np
from PIL import Image
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset


@dataclass
class DataBundle:
    name: str
    train_images: list | np.ndarray
    train_labels: np.ndarray
    test_images: list | np.ndarray
    test_labels: np.ndarray
    class_names: list[str]
    image_size: int
    source: str
    original_sizes: dict
    train_idx: np.ndarray | None = None
    val_idx: np.ndarray | None = None


class ImageDataset(Dataset):
    def __init__(self, images, labels, size: int, indices=None):
        self.images = images
        self.labels = np.asarray(labels, dtype=np.int64)
        self.size = size
        self.indices = np.arange(len(labels)) if indices is None else np.asarray(indices)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = int(self.indices[index])
        source = self.images[i]
        if isinstance(source, (str, Path)):
            with Image.open(source) as image:
                image = image.convert("L").resize((self.size, self.size), Image.Resampling.BILINEAR)
                pixels = np.asarray(image, dtype=np.float32)
        else:
            pixels = np.asarray(source, dtype=np.float32)
            if pixels.shape != (self.size, self.size):
                raise ValueError(f"Unexpected image shape {pixels.shape}; expected {(self.size, self.size)}")
        pixels = np.ascontiguousarray(pixels / 255.0)
        return torch.from_numpy(pixels).unsqueeze(0), int(self.labels[i])


def _torchvision_dataset(name: str, root: Path, download: bool):
    from torchvision.datasets import MNIST, FashionMNIST

    if name == "fashion":
        local = root / "fashion-mnist"
        required = ("train-images-idx3-ubyte.gz", "train-labels-idx1-ubyte.gz",
                    "t10k-images-idx3-ubyte.gz", "t10k-labels-idx1-ubyte.gz")
        if all((local / filename).is_file() for filename in required):
            def read_images(path):
                with gzip.open(path, "rb") as stream:
                    magic, count, height, width = struct.unpack(">IIII", stream.read(16))
                    pixels = np.frombuffer(stream.read(), dtype=np.uint8).copy()
                if magic != 2051 or pixels.size != count * height * width:
                    raise ValueError(f"Invalid Fashion-MNIST image file: {path}")
                return pixels.reshape(count, height, width)

            def read_labels(path):
                with gzip.open(path, "rb") as stream:
                    magic, count = struct.unpack(">II", stream.read(8))
                    labels = np.frombuffer(stream.read(), dtype=np.uint8).astype(np.int64)
                if magic != 2049 or labels.size != count:
                    raise ValueError(f"Invalid Fashion-MNIST label file: {path}")
                return labels

            train_x = read_images(local / required[0])
            train_y = read_labels(local / required[1])
            test_x = read_images(local / required[2])
            test_y = read_labels(local / required[3])
            if train_x.shape != (60000, 28, 28) or test_x.shape != (10000, 28, 28):
                raise ValueError("Unexpected Fashion-MNIST image counts or sizes")
            if train_y.size != 60000 or test_y.size != 10000:
                raise ValueError("Unexpected Fashion-MNIST label counts")
            classes = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
                       "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
            return DataBundle(name, train_x, train_y, test_x, test_y, classes, 28,
                              str(local), {"28x28": 70000})
        # The older HTTP S3 host used by torchvision may not resolve. The
        # dataset author's HTTPS GitHub repository hosts the same IDX files.
        FashionMNIST.mirrors = [
            "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/"
        ]
    cls = MNIST if name == "mnist" else FashionMNIST
    try:
        train = cls(root=str(root), train=True, download=download)
        test = cls(root=str(root), train=False, download=download)
    except Exception as exc:
        raise RuntimeError(
            f"Could not obtain {name}. For Fashion-MNIST, manually put the four official "
            f".gz IDX files in {root / 'fashion-mnist'} and rerun with --offline. "
            f"Original error: {exc}"
        ) from exc
    train_x = train.data.numpy()
    test_x = test.data.numpy()
    train_y = train.targets.numpy().astype(np.int64)
    test_y = test.targets.numpy().astype(np.int64)
    if train_x.shape != (60000, 28, 28) or test_x.shape != (10000, 28, 28):
        raise ValueError(f"Unexpected {name} shapes: {train_x.shape}, {test_x.shape}")
    if name == "mnist":
        classes = [str(i) for i in range(10)]
    else:
        classes = list(train.classes)
    return DataBundle(name, train_x, train_y, test_x, test_y, classes, 28,
                      f"torchvision {cls.__name__} download", {"28x28": 70000})


def _manifest(path: Path, root: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing HWDB1 manifest: {path}")
    images, labels = [], []
    for line_no, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            rel, label = line.rsplit(maxsplit=1)
            label = int(label)
        except ValueError as exc:
            raise ValueError(f"Invalid line {line_no} in {path}: {line!r}") from exc
        image_path = (root / rel).resolve()
        if root.resolve() not in image_path.parents or not image_path.is_file():
            raise FileNotFoundError(f"HWDB1 image missing or outside root: {image_path}")
        images.append(image_path)
        labels.append(label)
    if not images:
        raise ValueError(f"No samples in {path}")
    return images, np.asarray(labels, dtype=np.int64)


def _hwdb(root: Path):
    train_x, train_y = _manifest(root / "train.txt", root)
    test_x, test_y = _manifest(root / "test.txt", root)
    unique = sorted(set(train_y) | set(test_y))
    if len(unique) != 10:
        raise ValueError(f"HWDB1 must contain 10 classes; found labels {unique}")
    if set(train_y) != set(test_y):
        raise ValueError("HWDB1 train and test must contain the same classes")
    lookup = {label: i for i, label in enumerate(unique)}
    train_y = np.array([lookup[x] for x in train_y], dtype=np.int64)
    test_y = np.array([lookup[x] for x in test_y], dtype=np.int64)
    sizes = {}
    for image_path in train_x + test_x:
        with Image.open(image_path) as image:
            key = f"{image.width}x{image.height}"
        sizes[key] = sizes.get(key, 0) + 1
    class_names = [str(x) for x in unique]
    metadata_file = root / "subset_metadata.json"
    if metadata_file.is_file() and unique == list(range(10)):
        metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
        if len(metadata.get("classes", [])) == 10:
            class_names = [str(x) for x in metadata["classes"]]
    return DataBundle("hwdb", train_x, train_y, test_x, test_y,
                      class_names, 64, str(root), sizes)


def load_data(name: str, data_root: Path, seed: int, val_fraction: float = 0.1,
              download: bool = True) -> DataBundle:
    if name in {"mnist", "fashion"}:
        bundle = _torchvision_dataset(name, data_root, download)
    elif name == "hwdb":
        bundle = _hwdb(data_root / "HWDB1")
    else:
        raise ValueError(f"Unknown dataset: {name}")
    expected = set(range(10))
    if set(bundle.train_labels) != expected or set(bundle.test_labels) != expected:
        raise ValueError(f"{name} train and test must each contain classes 0..9")
    indices = np.arange(len(bundle.train_labels))
    bundle.train_idx, bundle.val_idx = train_test_split(
        indices, test_size=val_fraction, random_state=seed, stratify=bundle.train_labels
    )
    return bundle
