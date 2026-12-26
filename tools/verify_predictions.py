"""Check a repeated evaluation against the predictions saved before a source change."""

import argparse
import json
from pathlib import Path

import numpy as np


def verify(reference, current):
    before, after = [json.loads((d / "evaluation.json").read_text()) for d in (reference, current)]
    for report in (before, after):
        report["config"].setdefault("part_pool", "peak")
        report["config"].setdefault("distill", "off")
    for key in ("config", "data", "source", "epoch", "split", "params", "teacher"):
        if before.get(key) != after.get(key):
            raise ValueError(f"Evaluation metadata differs: {key}")
    with (
        np.load(reference / "predictions.npz", allow_pickle=False) as old,
        np.load(current / "predictions.npz", allow_pickle=False) as new,
    ):
        for key in ("paths", "labels"):
            if not np.array_equal(old[key], new[key]):
                raise ValueError(f"Sample order or identity differs: {key}")
        a, b = old["top5"], new["top5"]
        n = len(old["paths"])
        k = min(5, len(before["data"]["labels"]))
        if n == 0 or k == 0 or a.shape != (n, k) or b.shape != a.shape:
            raise ValueError(f"Inconsistent predictions: {n} paths, shapes {a.shape}, {b.shape}")
        matches = a == b
        top1 = int(matches[:, 0].sum())
        ordered = int(matches.all(axis=1).sum())
        print(f"Top-1 matches {top1}/{n}, ordered top-{k} matches {ordered}/{n}")
        if ordered != n:
            first = int(np.flatnonzero(~matches.all(axis=1))[0])
            raise ValueError(f"First difference: {old['paths'][first]}: {a[first]} vs {b[first]}")

        indices = current / "part_indices.npy"
        if indices.exists():
            parts = np.load(indices, allow_pickle=False)
            if parts.ndim != 2 or parts.shape[0] != n or not parts.shape[1]:
                raise ValueError(f"Inconsistent part indices: {parts.shape}")
            unique = 1 + np.count_nonzero(np.diff(np.sort(parts, axis=1), axis=1), axis=1)
            correct = b[:, 0] == new["labels"]
            for group, mask in (("Correct", correct), ("Incorrect", ~correct)):
                if mask.any():
                    print(
                        f"{group} (n={mask.sum()}): mean distinct patches "
                        f"{unique[mask].mean():.2f} / {parts.shape[1]} heads"
                    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    verify(args.reference, args.current)
