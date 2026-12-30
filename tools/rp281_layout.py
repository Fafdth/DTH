"""Describe a supplied RP-281 split. Never assign images to new splits."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory

from lrfgvc.data import fingerprint, records


def inspect_layout(root, out, readiness):
    """Return diagnostics and, only for one explicit train/test layout, a checked CSV."""
    result = dict(readiness)
    if result["status"] != "pending" or not root.is_dir():
        return result
    root = root.resolve()
    try:
        entries = sorted(root.iterdir())
        result["top_level_count"] = len(entries)
        result["top_level_sample"] = [p.name for p in entries[:40]]
        if (root / "rp281.csv").exists():
            return result  # Surface errors in an existing authoritative manifest.
        candidates = []
        annotations = []
        parents = [root, *(p for p in entries if p.is_dir() and not p.is_symlink())]
        for parent in parents:
            children = list(parent.iterdir())
            annotations.extend(
                str(p.relative_to(root))
                for p in children
                if p.is_file() and p.suffix.lower() in {".csv", ".json", ".txt", ".mat"}
            )
            train = [
                p
                for p in children
                if p.name.lower() == "train" and p.is_dir() and not p.is_symlink()
            ]
            test = [
                p
                for p in children
                if p.name.lower() == "test" and p.is_dir() and not p.is_symlink()
            ]
            candidates.extend((a, b) for a in train for b in test)
        result["annotation_sample"] = sorted(annotations)[:40]
        result["explicit_split_pairs"] = [
            [str(p.relative_to(root)) for p in pair] for pair in candidates
        ]
        if len(candidates) != 1:
            return result
        with TemporaryDirectory(dir=out) as scratch:
            candidate = Path(scratch) / "candidate.csv"
            with candidate.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["path", "label", "split"])
                for split, folder in zip(("train", "test"), candidates[0], strict=True):
                    for path in sorted(folder.rglob("*")):
                        if (
                            path.suffix.lower()
                            not in {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
                            or not path.is_file()
                        ):
                            continue
                        parts = path.relative_to(folder).parts
                        if len(parts) < 2:
                            raise ValueError(f"Class metadata needed for {path.relative_to(root)}")
                        writer.writerow([path.relative_to(root).as_posix(), parts[0], split])
            rows, labels = records(root, "rp281", manifest=candidate, strict=True)
            digest = fingerprint(rows)
            name = f"rp281-candidate-{digest[:12]}.csv"
            candidate.replace(out / name)
            result.update(
                status="candidate_needs_provenance",
                candidate=name,
                classes=len(labels),
                train=sum(r[2] == "train" for r in rows),
                test=sum(r[2] == "test" for r in rows),
                rows_sha256=digest,
            )
    except (OSError, ValueError, csv.Error) as exc:
        result["layout_error"] = str(exc)
    return result
