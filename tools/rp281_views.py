"""RP-281 training geometry and orientation controls, in queue order."""

from statistics import mean, median

from PIL import Image

from lrfgvc.data import resized_shape

# (use full frame, enable the standard random horizontal flip)
RP_VIEWS = {
    "crop-flip": (False, True),
    "crop-upright": (False, False),
    "full-flip": (True, True),
    "full-upright": (True, False),
}


def crop_geometry(root, training_rows, short, size):
    """Measure the area visible after the baseline crop from training image headers."""
    retained = []
    for path, _, split in training_rows:
        if split != "train":
            raise ValueError("Crop geometry requires development training images")
        with Image.open(root / path) as image:
            w, h = resized_shape(*image.size, short)
        retained.append(size * size / (w * h))
    return {
        "images": len(retained),
        "short": short,
        "crop": size,
        "median_retained_pct": 100 * median(retained),
        "images_retaining_below_half": sum(value < 0.5 for value in retained),
    }


# Full-frame confirmation changes only the sampling geometry of the training views.
RP_FULL_METHODS = {f"full-{arm}": arm for arm in ("peak", "fixed", "logits", "dkd")}


def _evaluated(run):
    return all((run / "test" / name).is_file() for name in ("evaluation.json", "predictions.npz"))


def prior_teacher_controls(round13, seeds):
    """Find the original cropped teacher and its matched full-frame student controls."""
    students = round13 / "rp281"
    found = {}
    for directory in (students, round13.parent / "transfg-round11" / "rp281"):
        run = directory / "teacher-112-test56"
        if _evaluated(run) and (run / "train" / "last.pt").is_file():
            found[1, "teacher"] = directory
            break
    for seed in seeds:
        for mode in ("full-fixed", "full-logits"):
            if mode == "full-logits" and (1, "teacher") not in found:
                continue
            if _evaluated(students / f"student-56-s{seed}-{mode}"):
                found[seed, mode] = students
    return found


def prior_crop_runs(directory, seeds):
    """Locate reusable round-11 artifacts. run_job verifies each match before use."""

    teacher = directory / "teacher-112-test56"
    has_teacher = _evaluated(teacher) and (teacher / "train" / "last.pt").is_file()
    found = {(1, "teacher"): directory} if has_teacher else {}
    for seed in seeds:
        for arm in RP_FULL_METHODS.values():
            if arm in ("dkd", "logits") and not has_teacher:
                continue
            if _evaluated(directory / f"student-56-s{seed}-{arm}"):
                found[seed, arm] = directory
    return found


def full_frame_summary(rows, seeds):
    scores = {(r["mode"], r["seed"]): r["top1"] for r in rows if r["status"] == "completed"}
    lines = [
        "",
        "RP-281 official test · 56→224 · final checkpoint · primary comparison: peak",
        "| Student | Crop mean Top-1 | Full mean Top-1 | "
        + " | ".join(f"Δ seed {s}" for s in seeds)
        + " | Mean Δ (pp) |",
        "|---|---:|---:|" + "---:|" * (len(seeds) + 1),
    ]
    for full, arm in RP_FULL_METHODS.items():
        if any((name, s) not in scores for s in seeds for name in (full, arm)):
            lines.append(f"| {arm} | incomplete |" + " — |" * (len(seeds) + 2))
            continue
        crop_scores = [scores[arm, s] for s in seeds]
        full_scores = [scores[full, s] for s in seeds]
        gains = [a - b for a, b in zip(full_scores, crop_scores, strict=True)]
        lines.append(
            f"| {arm} | {mean(crop_scores):.2f}% | {mean(full_scores):.2f}% | "
            + " | ".join(f"{v:+.2f}" for v in gains)
            + f" | {mean(gains):+.2f} |"
        )
    return lines
