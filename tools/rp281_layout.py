"""Describe a supplied RP-281 split. Never assign images to new splits."""

import csv
import hashlib
import re
from collections import defaultdict
from itertools import islice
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


def list_rows(root, split, annotation, diagnostics):
    """Resolve paths against only the directories associated with this explicit list."""
    split_dirs = ("train",) if split == "train" else ("test", "val")
    dirs = [root / name for name in split_dirs if (root / name).is_dir()]
    looks_like_image = r".+\.(?:jpe?g|png|bmp|webp|tiff?)"
    by_name = None
    with annotation.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if len(diagnostics) < 3:
                diagnostics.append(line[:300])
            line = line.replace("\\", "/")
            # RP-281 lists use path;label. Also accept space-delimited annotations.
            match = re.fullmatch(rf"({looks_like_image})\s*;\s*([^\s;]+)", line, re.I)
            if match is None:
                match = re.fullmatch(rf"({looks_like_image})\s+(\S+)", line, re.I)
            if match:
                raw, label = match.groups()
            else:
                match = re.fullmatch(f"(\\d+)\\s+({looks_like_image})", line, re.I)
                if match:
                    label, raw = match.groups()
                elif re.fullmatch(looks_like_image, line, re.I):
                    raw, label = line, None
                else:
                    raise ValueError(
                        f"{annotation.name}:{line_no}: expected an image path and optional class label"
                    )
            rel = Path(raw)
            if rel.is_absolute() or ".." in rel.parts:
                raise ValueError(f"{annotation.name}:{line_no}: expected a relative path: {raw}")
            if rel.parts[0] == root.name:
                rel = rel.relative_to(root.name)
            if rel.parts[0] in {"train", "val", "test"}:
                if rel.parts[0] not in split_dirs:
                    raise ValueError(
                        f"{annotation.name}:{line_no}: conflicting split prefix: {raw}"
                    )
                prefix = root / rel.parts[0]
                rel = Path(*rel.parts[1:])
                search = [prefix] if prefix.is_dir() else dirs
            else:
                search = dirs
            matches = [folder / rel for folder in search if (folder / rel).is_file()]
            if not matches and len(rel.parts) == 1:
                if by_name is None:
                    by_name = defaultdict(list)
                    for folder in dirs:
                        for candidate in folder.rglob("*"):
                            if candidate.is_file():
                                by_name[candidate.name].append(candidate)
                matches = [p for p in by_name[rel.name] if any(p.is_relative_to(d) for d in search)]
            if len(matches) != 1:
                raise ValueError(
                    f"{annotation.name}:{line_no}: {len(matches)} matching files for {raw}"
                )
            path = matches[0]
            if label is None and path.parent in dirs:
                raise ValueError(f"{annotation.name}:{line_no}: class label needed for {raw}")
            yield (
                path.relative_to(root).as_posix(),
                label or path.parent.name,
                split,
                label is not None,
            )


def listed_manifest(root, out):
    """Use the provided split lists or an existing manifest and retain a trace of the inputs."""
    root, out = Path(root).resolve(), Path(out)
    result = {"status": "pending", "root": str(root), "list_samples": {}, "source_sha256": {}}
    try:
        original = root / "rp281.csv"
        sources = [root / "datalist" / f"{split}_list.txt" for split in ("train", "test")]
        with TemporaryDirectory(dir=out) as scratch:
            candidate = Path(scratch) / "rp281.csv"
            if any(p.is_file() for p in sources) or not original.is_file():
                styles = set()
                with candidate.open("w", encoding="utf-8", newline="") as stream:
                    writer = csv.writer(stream)
                    writer.writerow(["path", "label", "split"])
                    for split, path in zip(("train", "test"), sources, strict=True):
                        key = path.relative_to(root).as_posix()
                        result["source_sha256"][key] = hashlib.sha256(path.read_bytes()).hexdigest()
                        result["list_samples"][key] = []
                        for name, label, group, explicit in list_rows(
                            root, split, path, result["list_samples"][key]
                        ):
                            styles.add(explicit)
                            writer.writerow([name, label, group])
                if len(styles) != 1:
                    raise ValueError(
                        "Class labels must be explicit throughout or directory-derived throughout"
                    )
                result["label_source"] = "list" if True in styles else "class directory"
            else:
                candidate.write_bytes(original.read_bytes())
            rows, classes = records(root, "rp281", candidate)
            if original.is_file():
                result["source_sha256"][original.name] = hashlib.sha256(
                    original.read_bytes()
                ).hexdigest()
                if records(root, "rp281") != (rows, classes):
                    raise ValueError("rp281.csv disagrees with the supplied train/test lists")
            digest = fingerprint(rows)
            name = f"rp281-split-{digest[:12]}.csv"
            candidate.replace(out / name)
            result.update(
                status="checked",
                candidate=name,
                rows_sha256=digest,
                classes=len(classes),
                train=sum(s == "train" for _, _, s in rows),
                test=sum(s == "test" for _, _, s in rows),
            )
    except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error) as exc:
        result["reason"] = str(exc)
        result["image_path_samples"] = {}
        for name in ("train", "val", "test"):
            folder = root / name
            if folder.is_dir():
                paths = (p.relative_to(root).as_posix() for p in folder.rglob("*") if p.is_file())
                try:
                    result["image_path_samples"][name] = list(islice(paths, 3))
                except OSError as detail:
                    result["image_path_samples"][name] = [str(detail)]
    return result
