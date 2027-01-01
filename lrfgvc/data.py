"""Official splits, stable train-only holdout and paired low-resolution views."""

import csv
import hashlib
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps
from torch.utils.data import Dataset

# (classes, train, test) from PCEN Table 1.
COUNTS = {
    "cub": (200, 5994, 5794),
    "nabirds": (555, 23929, 24633),
    "dogs": (120, 12000, 8580),
    "cars": (196, 8144, 8041),
    "rp281": (281, 8295, 4821),
}


def read_birds(root):
    def pairs(file):
        with (root / file).open(encoding="utf-8-sig") as f:
            return dict(line.strip().split(maxsplit=1) for line in f if line.strip())

    names = pairs("images.txt")
    labels = pairs("image_class_labels.txt")
    train = pairs("train_test_split.txt")
    if labels.keys() != names.keys() or train.keys() != names.keys():
        raise ValueError("Bird metadata IDs do not match")
    for k, name in names.items():
        yield "images/" + name, labels[k], {"1": "train", "0": "test"}[train[k]]


def read_dogs(root):
    from scipy.io import loadmat

    for split in ("train", "test"):
        file = split + "_list.mat"
        path = root / file if (root / file).is_file() else root / "lists" / file
        mat = loadmat(path, simplify_cells=True)
        for name, label in zip(
            np.atleast_1d(mat["file_list"]), np.atleast_1d(mat["labels"]), strict=True
        ):
            yield "Images/" + str(name), str(int(label)), split


def read_cars(root):
    from scipy.io import loadmat

    unified = root / "cars_annos.mat"
    if unified.is_file():
        for item in loadmat(unified, simplify_cells=True)["annotations"]:
            yield (
                str(item["relative_im_path"]),
                str(int(item["class"])),
                "test" if item["test"] else "train",
            )
    else:
        for split in ("train", "test"):
            filename = (
                "cars_train_annos.mat" if split == "train" else "cars_test_annos_withlabels.mat"
            )
            path = next(
                (
                    p / filename
                    for p in (root / "devkit", root, root / "cars_devkit")
                    if (p / filename).is_file()
                ),
                None,
            )
            if path is None:
                raise FileNotFoundError(filename)
            for item in loadmat(path, simplify_cells=True)["annotations"]:
                yield "cars_" + split + "/" + str(item["fname"]), str(int(item["class"])), split


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            yield row["path"], row["label"], row["split"]


def records(root, dataset, manifest=None, strict=True):
    root = Path(root).resolve()
    if manifest:
        items = read_manifest(Path(manifest))
    elif dataset in ("cub", "nabirds"):
        items = read_birds(root)
    elif dataset == "dogs":
        items = read_dogs(root)
    elif dataset == "cars":
        items = read_cars(root)
    elif dataset == "rp281":
        items = read_manifest(root / "rp281.csv")
    else:
        raise ValueError(dataset)
    rows, paths = [], set()
    for path, label, split in items:
        path = Path(path)
        if (
            path.is_absolute()
            or ".." in path.parts
            or split not in ("train", "test")
            or not label.strip()
        ):
            raise ValueError(f"Invalid row: {path}, {label}, {split}")
        target = (root / path).resolve()
        if target in paths:
            raise ValueError(f"Duplicate image or split leakage: {path}")
        if not target.is_relative_to(root) or not target.is_file():
            raise FileNotFoundError(path)
        paths.add(target)
        rows.append((path.as_posix(), label, split))
    train = {y for _, y, s in rows if s == "train"}
    test = {y for _, y, s in rows if s == "test"}
    if not train or train != test:
        raise ValueError(f"Expected the same classes in both splits: {train ^ test}")
    classes = sorted(train, key=lambda k: (0, int(k), k) if k.isdigit() else (1, k))
    n = sum(s == "train" for _, _, s in rows)
    count = (len(classes), n, len(rows) - n)
    if strict and count != COUNTS[dataset]:
        raise ValueError(
            f"{dataset} has {count}, expected {COUNTS[dataset]} (classes, train, test)"
        )
    # NABirds has non-contiguous class identifiers.
    lookup = {name: i for i, name in enumerate(classes)}
    return sorted((p, lookup[y], s) for p, y, s in rows), classes


def fingerprint(rows):
    h = hashlib.sha256()
    for r in rows:
        h.update((repr(r) + "\n").encode("utf8"))
    return h.hexdigest()


def partition(rows, fraction=0.1, seed=243):
    """Return development train, validation and untouched official test."""
    if not 0 <= fraction < 1:
        raise ValueError("Holdout fraction must be in [0,1)")
    groups = defaultdict(list)
    test, train, val = [], [], []
    for r in rows:
        if r[2] == "test":
            test.append(r)
        else:
            groups[r[1]].append(r)
    for label in sorted(groups):
        group = sorted(
            groups[label], key=lambda r: hashlib.sha256(f"{seed}:{r[0]}".encode()).digest()
        )
        if fraction and len(group) < 2:
            raise ValueError("Need at least two train images per class for holdout")
        k = min(len(group) - 1, max(1, round(len(group) * fraction))) if fraction else 0
        val.extend(group[:k])
        train.extend(group[k:])
    return train, val, test


def resized_shape(width, height, short):
    return round(width * short / min(width, height)), round(height * short / min(width, height))


def crop(img, size, short, training, rng, *, full_frame=False, flip=True):
    if short < size:
        raise ValueError("Resize shorter side before cropping")
    w, h = resized_shape(*img.size, short)
    # Draw the same crop coordinates even for full frames, so flips stay paired across arms.
    x = rng.randint(0, w - size) if training else (w - size) // 2
    y = rng.randint(0, h - size) if training else (h - size) // 2
    if not full_frame:
        img = img.resize((w, h), Image.Resampling.BILINEAR).crop((x, y, x + size, y + size))
    mirror = training and rng.random() < 0.5
    return ImageOps.mirror(img) if flip and mirror else img


def low_view(img, low, size, phase=(0, 0), method="bilinear", reflect=False):
    """Shift the sampling grid in LR-pixel units, with reflected boundary pixels."""
    if low < 1 or low > size:
        raise ValueError("Expected 1 <= effective resolution <= network input size")
    if method not in ("bilinear", "bicubic"):
        raise ValueError(method)
    filt = getattr(Image.Resampling, method.upper())
    box = None
    if phase != (0, 0) or reflect:
        if max(map(abs, phase)) > 0.5:
            raise ValueError("Shift exceeds half a low-resolution pixel")
        w, h = img.size
        pad = int(max(w, h) / low * 3) + 2
        img = Image.fromarray(
            np.pad(np.asarray(img), ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
        )
        dx, dy = pad + phase[0] * w / low, pad + phase[1] * h / low
        box = (dx, dy, dx + w, dy + h)
    img = img.resize((low, low), filt, box=box).resize((size, size), Image.Resampling.BILINEAR)
    return torch.from_numpy(np.array(img, copy=True)).permute(2, 0, 1).float().div_(127.5).sub_(1)


class LowImages(Dataset):
    """No view is generated from an independently cropped source."""

    def __init__(
        self,
        root,
        rows,
        size=224,
        short=256,
        low=28,
        training=False,
        second=0,
        shift=0.0,
        native=False,
        seed=1,
        method="bilinear",
        phase=(0, 0),
        train_full_frame=False,
        train_flip=True,
    ):
        self.root = Path(root)
        self.rows = rows
        self.size, self.short, self.low = size, short, low
        self.training, self.second, self.shift = training, second, shift
        self.native, self.seed, self.epoch = native, seed, 0
        self.method, self.phase = method, phase
        self.train_full_frame, self.train_flip = train_full_frame, train_flip
        if not 0 <= shift <= 0.5 or size < low or size < second:
            raise ValueError("Bad view resolution or phase")
        if native and (training or second):
            raise ValueError("Native evaluation expects one unaugmented view")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        name, y, _ = self.rows[i]
        rng = random.Random(f"{self.seed}/{self.epoch}/{name}")
        with Image.open(self.root / name) as src:
            image = src.convert("RGB")
        if not self.native:
            image = crop(
                image,
                self.size,
                self.short,
                self.training,
                rng,
                full_frame=self.training and self.train_full_frame,
                flip=self.train_flip,
            )
        x = low_view(image, self.low, self.size, self.phase, self.method)
        if self.second:
            s = self.shift
            shift = rng.choice(((s, 0), (-s, 0), (0, s), (0, -s)))
            return x, y, low_view(image, self.second, self.size, shift, self.method)
        return x, y
