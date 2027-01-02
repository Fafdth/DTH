"""Queue one TransFG teacher and paired student ablations at 28→224."""

import argparse
import csv
import hashlib
import subprocess
from pathlib import Path
from statistics import mean
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from lrfgvc.config import FEATURE_DISTILLATION, Config, config
from lrfgvc.data import fingerprint, records
from lrfgvc.engine import prepare, write_json

from .compare import compare
from .rp281_layout import inspect_layout, listed_manifest
from .rp281_views import (
    RP_FULL_METHODS,
    RP_VIEWS,
    crop_geometry,
    full_frame_summary,
    prior_crop_runs,
    prior_teacher_controls,
)
from .transfg_round2 import CONFIG, read_json, run_job

PLAN = [(1, "teacher"), (2, "logits"), (2, "parts"), (2, "shuffled"), (3, "logits"), (3, "parts")]
CUB_FOLLOWUP = [(1, "teacher"), (3, "logits"), (3, "parts"), (3, "shuffled")]
DOGS_FOLLOWUP = [(1, "teacher"), (1, "logits"), (1, "parts"), (1, "shuffled")]
DOGS_REPEAT = DOGS_FOLLOWUP + [
    (seed, mode) for seed in (2, 3) for mode in ("fixed", "logits", "parts", "shuffled")
]
POOL_SEEDS = {"cub": (2, 3), "dogs": (1, 2, 3)}
TRANSFER_SEEDS = {"cars": (1, 2), "nabirds": (1, 2)}


def paired_comparisons(rows, seeds_by_dataset, target, controls):
    """Report paired Top-1 changes; require every planned seed for a dataset mean."""
    scores = {
        (r["dataset"], r["seed"], r["mode"]): r["top1"] for r in rows if r["status"] == "completed"
    }
    heading = " | ".join(f"vs {control}" for control in controls)
    lines = [
        "",
        f"| {target} · Δ Top-1 (pp) | Seed | {heading} |",
        "|---|---|" + "---:|" * len(controls),
    ]
    for dataset, seeds in seeds_by_dataset.items():
        gains = {control: [] for control in controls}
        for seed in seeds:
            row = [dataset, str(seed)]
            score = scores.get((dataset, seed, target))
            for control, values in gains.items():
                baseline = scores.get((dataset, seed, control))
                if score is None or baseline is None:
                    row.append("—")
                else:
                    values.append(score - baseline)
                    row.append(f"{values[-1]:+.2f}")
            lines.append("| " + " | ".join(row) + " |")
        means = [
            f"{sum(v) / len(seeds):+.2f}" if len(v) == len(seeds) else "incomplete"
            for v in gains.values()
        ]
        lines.append("| " + " | ".join([dataset, "mean", *means]) + " |")
    return lines


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_rp281(root):
    """Check the supplied manifest and file layout without opening test images."""
    try:
        rows, labels = records(root, "rp281")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, csv.Error) as exc:
        return {"status": "pending", "reason": str(exc)}
    train = sum(split == "train" for _, _, split in rows)
    return {
        "status": "manifest_checked",
        "classes": len(labels),
        "train": train,
        "test": len(rows) - train,
        "rows_sha256": fingerprint(rows),
    }


def base_score(path, expected):
    if not path.is_file():
        return None
    report = read_json(path)
    student_config = {**expected["config"], "distill": "off", "second": 0}
    if (
        report["split"] == "val"
        and report["data"] == expected["data"]
        and report["source"] == expected["source"]
        and vars(Config(**report["config"])) == student_config
    ):
        return report["metrics"]["top1"]
    print(f"  Existing baseline differs in protocol | {path}")
    return None


def bundle(
    out,
    rows,
    files,
    *,
    summarize_seeds=False,
    extra_lines=(),
    official=False,
    final_validation=False,
):
    summary = out / "summary.md"
    columns = [
        (key, title)
        for key, title in (
            ("delta_fixed", "Δ vs fixed"),
            ("delta_logits", "Δ vs logits KD"),
            ("delta_shuffled", "Parts − shuffled"),
        )
        if any(row.get(key) is not None for row in rows)
    ]
    epoch_label = "Final epoch (test)" if official else "Best epoch"
    if final_validation:
        epoch_label = "Final epoch (validation)"
    lines = [
        f"| Dataset | Run | Seed | Status | {epoch_label} | Top-1 | Top-5 |"
        + "".join(f" {title} |" for _, title in columns),
        "|---|---|---:|---|---:|---:|---:|" + "---:|" * len(columns),
    ]

    def delta(row, key):
        value = row.get(key)
        return "—" if value is None else f"{value:+.2f} pp"

    for row in rows:
        status = "reused" if row.get("reused") else row["status"]
        label = f"| {row['dataset']} | {row['run']} | {row['seed']} | {status}"
        if row["status"] == "completed":
            numbers = f"{row['epoch']} | {row['top1']:.2f}% | {row['top5']:.2f}%"
            extra = "".join(f" {delta(row, key)} |" for key, _ in columns)
            lines.append(f"{label} | {numbers} |{extra}")
        else:
            lines.append(f"{label} |" + " — |" * (3 + len(columns)))
    if summarize_seeds:
        parts = {
            r["seed"]: r for r in rows if r.get("mode") == "parts" and r["status"] == "completed"
        }
        lines.extend(
            ["", "| Dog-S · parts Top-1 | Mean paired gain | Positive seeds |", "|---|---:|---:|"]
        )
        for name, key in (
            ("vs fixed", "delta_fixed"),
            ("vs logits KD", "delta_logits"),
            ("vs shuffled", "delta_shuffled"),
        ):
            if all(key in parts.get(seed, {}) for seed in (1, 2, 3)):
                gains = [parts[seed][key] for seed in (1, 2, 3)]
                lines.append(
                    f"| {name} | {sum(gains) / 3:+.2f} pp | {sum(g > 0 for g in gains)}/3 |"
                )
            else:
                lines.append(f"| {name} | incomplete | — |")
    lines.extend(extra_lines)
    summary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    manifest = out / "summary.json"
    write_json(manifest, rows)
    temporary = out / "results.zip.tmp"
    with ZipFile(temporary, "w", compression=ZIP_DEFLATED) as archive:
        for path, name in [
            (summary, summary.name),
            (manifest, manifest.name),
            *files,
        ]:
            if path.is_file():
                archive.write(path, name)
    final = out / "results.zip"
    temporary.replace(final)
    print(f"\n{summary.read_text(encoding='utf-8')}\nResults ZIP | {final}")


def run_suite(
    args,
    dataset,
    root,
    plan,
    out,
    previous_runs=None,
    *,
    official=False,
    view_batch=False,
    teacher_view=None,
):
    args.root = root
    previous_runs = previous_runs or {}
    student_low = 56 if dataset == "rp281" else 28
    teacher_low = 2 * student_low
    options = [f"dataset={dataset}", f"low={student_low}"]
    split = "test" if official else "val"
    final_validation = teacher_view is not None and not official
    if view_batch or final_validation:
        options.extend(["val_full_frame=true", "val_fraction=0.1"])
    if official:
        options.append("val_fraction=0.0")
    try:
        cfg = config(CONFIG, options)
        train, val, _, data = prepare(args, cfg)
        if view_batch and not args.dry_run:
            out.mkdir(parents=True, exist_ok=True)
            geometry = crop_geometry(root, train, cfg.short, cfg.size)
            write_json(out / "crop-geometry.json", geometry)
            print(
                f"Median crop area retained on development train: {geometry['median_retained_pct']:.1f}%",
                flush=True,
            )
        if not official and not val:
            raise ValueError("The batch requires a development validation split")
    except (OSError, ValueError) as exc:
        print(f"{dataset} | data unavailable | {root} | {exc}", flush=True)
        return [
            {
                "dataset": dataset,
                "run": "data check",
                "seed": "—",
                "status": "failed",
                "reason": str(exc),
            }
        ], []
    print(
        f"{dataset} | train={data['train']} | {split}={data[split]} | weights={args.source}",
        flush=True,
    )
    jobs = []
    for step, (seed, mode) in enumerate(plan, 1):
        low = teacher_low if mode == "teacher" else student_low
        label = (
            f"teacher-{teacher_low}"
            if mode == "teacher"
            else f"student-{student_low}-s{seed}-{mode}"
        )
        if dataset == "rp281" and mode == "teacher":
            label += "-val112" if final_validation else "-test56"
        directory = previous_runs.get((seed, mode), out) / label
        reuse = (seed, mode) in previous_runs or (directory / split / "evaluation.json").is_file()
        jobs.append((seed, mode, label, directory, reuse))
        print(
            f"Queue {step}/{len(plan)} | {label} | train {low}→224 | "
            f"{'reuse' if reuse else 'train'}",
            flush=True,
        )
    if args.dry_run:
        return [], []
    rows, files, scores = [], [], {}
    bundled_baselines = set()
    teacher_path = teacher_record = None
    grouped = (
        args.follow_up
        or args.repeat_dogs
        or args.pool_targets
        or args.transfer
        or args.decouple
        or args.repeat_dkd
    )
    namespace = f"{dataset}/" if grouped or official or view_batch else ""
    if view_batch:
        files.append((out / "crop-geometry.json", f"{namespace}crop-geometry.json"))
    for step, (seed, mode, label, directory, reuse) in enumerate(jobs, 1):
        is_teacher = mode == "teacher"
        method = RP_FULL_METHODS.get(mode, mode)
        uses_teacher = method in ("logits", "dkd", *FEATURE_DISTILLATION)
        row = {"dataset": dataset, "run": label, "mode": mode, "seed": seed}
        rows.append(row)
        if uses_teacher and teacher_path is None:
            row.update(status="skipped", reason="Teacher unavailable")
            continue
        print(f"\n[{step}/{len(plan)}] {dataset} | {label} | seed={seed}", flush=True)
        pool = "peak" if method == "peak" or view_batch else "fixed"
        settings = [*options, f"part_pool={pool}", f"seed={seed}"]
        if mode in RP_FULL_METHODS:
            settings.extend(["train_full_frame=true", "train_flip=true"])
        if view_batch:
            full_frame, flip = RP_VIEWS[mode]
            settings.extend([f"train_full_frame={full_frame}", f"train_flip={flip}"])
        if is_teacher:
            field = "teacher_train_low" if dataset == "rp281" else "low"
            settings.append(f"{field}={teacher_low}")
            if teacher_view is not None:
                settings.append(f"train_full_frame={teacher_view == 'full'}")
            if final_validation:
                settings.append("validate_at_teacher_resolution=true")
        elif uses_teacher:
            settings.extend([f"second={teacher_low}", f"distill={method}"])
        cfg = config(CONFIG, settings)
        expected = {"config": vars(cfg), "data": data, "source": args.source}
        if uses_teacher:
            expected["teacher"] = teacher_record
        try:
            if reuse and not (directory / split / "evaluation.json").is_file():
                raise FileNotFoundError(f"Expected a completed prior run at {directory}")
            report = run_job(
                args,
                directory,
                root,
                settings,
                expected,
                teacher=teacher_path if uses_teacher else None,
                final_validation=final_validation,
            )
            if is_teacher:
                path = (
                    directory / "train" / ("last.pt" if official or final_validation else "best.pt")
                )
                teacher_record = {
                    "sha256": file_hash(path),
                    "epoch": report["epoch"],
                    "low": teacher_low,
                }
                teacher_path = path
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            row.update(status="failed", reason=str(exc))
            files.extend(
                (path, f"{namespace}{label}/{path.name}")
                for path in sorted(directory.glob("*.log"))
            )
            print(f"  FAILED | {directory} | {exc}", flush=True)
            continue

        metrics = report["metrics"]
        top1 = metrics["top1"]
        correct = round(top1 * metrics["n"] / 100)
        row.update(
            status="completed",
            reused=reuse,
            epoch=report["epoch"],
            n=metrics["n"],
            correct=correct,
            top1=top1,
            top5=metrics["top5"],
        )
        scores[seed, mode] = top1
        if not official and not final_validation and uses_teacher and (seed, "fixed") not in plan:
            previous = args.baseline / f"{dataset}-28-s{seed}-fixed" / "val"
            fixed = base_score(previous / "evaluation.json", expected)
            if fixed is not None:
                row["delta_fixed"] = top1 - fixed
                if seed not in bundled_baselines:
                    for name in ("evaluation.json", "predictions.npz"):
                        files.append((previous / name, f"{namespace}baseline/fixed-s{seed}/{name}"))
                    bundled_baselines.add(seed)

        artifacts = [directory / split / name for name in ("evaluation.json", "predictions.npz")]
        artifacts += sorted((directory / "train").glob("epoch-*.json"))
        files.extend(
            (path, f"{namespace}{label}/{path.relative_to(directory)}") for path in artifacts
        )
        action = "REUSED" if reuse else ("FINAL TEST" if official else "BEST")
        if final_validation and not reuse:
            action = "FINAL VALIDATION"
        print(
            f"  {action} | epoch={report['epoch']:02d} | Top-1={top1:.2f}% ({correct}/{metrics['n']})"
            f" | Top-5={metrics['top5']:.2f}%",
            flush=True,
        )
    for row in rows:
        mode, seed = row["mode"], row["seed"]
        prefix = "full-" if mode in RP_FULL_METHODS else ""
        fixed, logits = (seed, prefix + "fixed"), (seed, prefix + "logits")
        if row["status"] == "completed" and mode != "teacher" and fixed in scores:
            row["delta_fixed"] = row["top1"] - scores[fixed]
        if row["status"] == "completed" and RP_FULL_METHODS.get(mode, mode) in (
            "dkd",
            *FEATURE_DISTILLATION,
        ):
            if logits in scores:
                row["delta_logits"] = row["top1"] - scores[logits]
            if mode == "parts" and (seed, "shuffled") in scores:
                row["delta_shuffled"] = row["top1"] - scores[seed, "shuffled"]
    return rows, files


def run_official(args, out, *, rp281=False, confirm_views=False):
    roots = {
        "cub": args.root,
        "dogs": args.dogs_root,
        "cars": args.cars_root,
        "nabirds": args.nabirds_root,
    }
    seeds = (1, 2, 3)
    if rp281:
        roots = {"rp281": args.rp281_root}
    arms = ("peak", "fixed", "logits", "dkd") if rp281 else ("peak", "logits", "dkd")
    paper_arms = arms
    prior = {}
    if confirm_views:
        paper_arms = tuple(RP_FULL_METHODS)
        arms = (*arms, *paper_arms)
        prior = prior_crop_runs((args.previous or Path("runs/transfg-round11")) / "rp281", seeds)
        print(
            f"RP-281 confirmation | primary: full-peak vs peak | {len(prior)}/13 prior controls found | 12 full-frame students",
            flush=True,
        )
    plan = [(1, "teacher")] + [(s, arm) for s in seeds for arm in arms]
    rows, files = [], []
    for name, root in roots.items():
        subset, artifacts = run_suite(args, name, root, plan, out / name, prior, official=True)
        rows.extend(subset)
        files.extend(artifacts)
        for arm in paper_arms:
            done = [r for r in subset if r.get("mode") == arm and r["status"] == "completed"]
            if len(done) != len(seeds):
                continue
            rep = [read_json(out / name / r["run"] / "test" / "evaluation.json") for r in done]
            path = out / name / f"{arm}-published.md"
            try:
                table = compare(rep)
            except ValueError as exc:
                rows.append(
                    {
                        "dataset": name,
                        "run": f"{arm} paper comparison",
                        "seed": "—",
                        "status": "failed",
                        "reason": str(exc),
                    }
                )
                print(f"{name} | {arm} | paper comparison failed | {exc}", flush=True)
                continue
            path.write_text(table, encoding="utf-8")
            files.append((path, f"{name}/{path.name}"))
    if confirm_views:
        gaps = full_frame_summary(rows, seeds)
        gaps += paired_comparisons(
            rows, {"rp281": seeds}, "full-dkd", ("full-logits", "full-fixed")
        )
        return rows, files, gaps
    controls = ("logits", "fixed", "peak") if rp281 else ("logits", "peak")
    gaps = paired_comparisons(rows, dict.fromkeys(roots, seeds), "dkd", controls)
    return rows, files, gaps


def run_rp_views(args, out):
    seeds = (1, 2, 3)
    plan = [(seed, mode) for seed in seeds for mode in RP_VIEWS]
    rows, files = run_suite(args, "rp281", args.rp281_root, plan, out / "rp281", view_batch=True)
    comparisons = [
        "",
        "RP-281 · train-only validation · three seeds",
        "| Training view | Mean Top-1 | Mean Top-5 |",
        "|---|---:|---:|",
    ]
    for mode in RP_VIEWS:
        done = [r for r in rows if r.get("mode") == mode and r["status"] == "completed"]
        if {r["seed"] for r in done} == set(seeds):
            comparisons.append(
                f"| {mode} | {mean(r['top1'] for r in done):.2f}% | {mean(r['top5'] for r in done):.2f}% |"
            )
        else:
            comparisons.append(f"| {mode} | incomplete | — |")
    for target, controls in (
        ("full-flip", ("crop-flip",)),
        ("crop-upright", ("crop-flip",)),
        ("full-upright", ("crop-upright", "full-flip", "crop-flip")),
    ):
        comparisons.extend(paired_comparisons(rows, {"rp281": seeds}, target, controls))
    return rows, files, comparisons


def run_rp_teachers(args, out, *, official=False):
    seeds = (1, 2, 3)
    rows, files = [], []
    prior = {}
    losses = ("logits",) if official else ("logits", "dkd")
    if official:
        prior = prior_teacher_controls(args.previous or Path("runs/transfg-round13"), seeds)
        print(
            f"RP-281 | final test | primary: full/logits vs no-kd | {len(prior)}/7 prior controls found | 4 full-teacher jobs",
            flush=True,
        )
    else:
        print(
            "RP-281 | 2 teachers at 112 | 15 students at 56 | development holdout | final epoch",
            flush=True,
        )
    for view in ("crop", "full"):
        # Undistilled students serve as controls for both teacher groups.
        arms = ["full-fixed"] if view == "crop" else []
        arms.extend(f"full-{loss}" for loss in losses)
        plan = [(1, "teacher")] + [(s, arm) for s in seeds for arm in arms]
        group = f"teacher-{view}"
        print(f"Training group | {group} | full-frame student views", flush=True)
        chunk, artifacts = run_suite(
            args,
            "rp281",
            args.rp281_root,
            plan,
            out / group,
            previous_runs=prior if view == "crop" else None,
            teacher_view=view,
            official=official,
        )
        for row in chunk:
            row["run"] = f"{group}/{row['run']}"
            mode = row.get("mode")
            if mode == "full-fixed":
                row["mode"] = "no-kd"
            elif mode is not None:
                row["mode"] = f"{view}/{mode.removeprefix('full-')}"
            row.pop("delta_fixed", None)
            row.pop("delta_logits", None)
        rows.extend(chunk)
        files.extend((path, f"{group}/{name.removeprefix('rp281/')}") for path, name in artifacts)
    comparisons = [
        "",
        "RP-281 · final test · primary: full/logits vs no-kd"
        if official
        else "RP-281 · final validation · primary: full/logits vs crop/logits",
        "| Student group | 3-seed mean Top-1 | 3-seed mean Top-5 |",
        "|---|---:|---:|",
    ]
    student_modes = ["no-kd"] + [f"{view}/{loss}" for loss in losses for view in ("crop", "full")]
    for mode in student_modes:
        complete = [r for r in rows if r.get("mode") == mode and r["status"] == "completed"]
        if {r["seed"] for r in complete} == set(seeds):
            top1 = mean(r["top1"] for r in complete)
            top5 = mean(r["top5"] for r in complete)
            comparisons.append(f"| {mode} | {top1:.2f}% | {top5:.2f}% |")
        else:
            comparisons.append(f"| {mode} | incomplete | — |")
    controls = ("no-kd", "crop/logits") if official else ("crop/logits", "no-kd")
    comparisons.extend(paired_comparisons(rows, {"rp281": seeds}, "full/logits", controls))
    if not official:
        comparisons.extend(
            paired_comparisons(
                rows, {"rp281": seeds}, "full/dkd", ("crop/dkd", "full/logits", "no-kd")
            )
        )
    elif not args.dry_run:
        done = [r for r in rows if r.get("mode") == "full/logits" and r["status"] == "completed"]
        if {r["seed"] for r in done} == set(seeds):
            reports = [read_json(out / r["run"] / "test" / "evaluation.json") for r in done]
            table = out / "full-teacher-logits-published.md"
            try:
                table.write_text(compare(reports), encoding="utf-8")
                files.append((table, table.name))
            except (ValueError, OSError) as exc:
                rows.append(
                    dict(
                        dataset="rp281",
                        run="paper comparison",
                        seed="—",
                        status="failed",
                        reason=str(exc),
                    )
                )
                comparisons.append(f"Paper comparison failed | {exc}")
    return rows, files, comparisons


def run_cub_dogs(args, out):
    history = args.previous or Path("runs")
    roots = {"cub": args.root, "dogs": args.dogs_root}
    rows, files = [], []
    for dataset, seeds in POOL_SEEDS.items():
        teacher = (
            history / "transfg-round3" if dataset == "cub" else history / "transfg-round4" / "dogs"
        )
        reused = {(1, "teacher"): teacher}
        plan = list(reused)
        for seed in seeds:
            in_round5 = dataset == "dogs" and seed != 1
            previous = history / "transfg-round5" / "dogs" if in_round5 else teacher
            controls = ("fixed", "logits", "parts") if in_round5 else ("logits", "parts")
            for mode in controls:
                reused[seed, mode] = previous
                plan.append((seed, mode))
            plan.append((seed, "pooled-grid"))
            if args.repeat_dkd:
                reused[seed, "pooled-grid"] = history / "transfg-round6" / dataset
                plan.extend([(seed, "dkd"), (seed, "pooled-grid-dkd")])
            else:
                plan.append((seed, "pooled-parts"))
        subset, artifacts = run_suite(args, dataset, roots[dataset], plan, out / dataset, reused)
        rows.extend(subset)
        files.extend(artifacts)
    return rows, files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("dataset/CUB_200_2011"))
    parser.add_argument("--dogs-root", type=Path, default=Path("dataset/dog"))
    parser.add_argument("--cars-root", type=Path, default=Path("dataset/car"))
    parser.add_argument("--nabirds-root", type=Path, default=Path("dataset/nabirds"))
    parser.add_argument(
        "--rp281-root", type=Path, help="Also check the RP-281 manifest and image paths"
    )
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("runs/transfg-round2"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--previous", type=Path, help="Prior batch directory for reused runs")
    batch = parser.add_mutually_exclusive_group()
    batch.add_argument(
        "--official",
        action="store_true",
        help="Four datasets, full training split, final-epoch official tests",
    )
    batch.add_argument(
        "--rp281", action="store_true", help="RP-281 real 56→224, four paired arms and one teacher"
    )
    batch.add_argument(
        "--rp281-views", action="store_true", help="RP-281 crop × flip on a train-only holdout"
    )
    batch.add_argument(
        "--rp281-confirm",
        action="store_true",
        help="Full training, fixed final epoch: RP-281 full-frame vs cropped training",
    )
    batch.add_argument(
        "--rp281-teachers",
        action="store_true",
        help="Compare cropped and full-frame teacher training on the RP-281 development holdout",
    )
    batch.add_argument(
        "--rp281-kl-confirm",
        action="store_true",
        help="Confirm full-teacher KL against full-frame controls on the RP-281 official test split",
    )
    batch.add_argument("--follow-up", action="store_true", help="CUB shuffle plus Dog-S ablations")
    batch.add_argument(
        "--repeat-dogs", action="store_true", help="Repeat four Dog-S arms at seeds 2 and 3"
    )
    batch.add_argument(
        "--pool-targets",
        action="store_true",
        help="Pooled regions vs all patches on CUB-S and Dog-S",
    )
    batch.add_argument(
        "--transfer",
        action="store_true",
        help="Evaluate peak, fixed, pooled-grid and parts on Car-S and Nabird-S",
    )
    batch.add_argument(
        "--decouple",
        action="store_true",
        help="Compare standard and decoupled logits KD with and without grid supervision",
    )
    batch.add_argument(
        "--repeat-dkd",
        action="store_true",
        help="Repeat matched DKD comparisons on CUB-S and Dog-S",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    rp_official = args.rp281 or args.rp281_confirm or args.rp281_kl_confirm
    rp_batch = rp_official or args.rp281_views or args.rp281_teachers
    if rp_batch and args.rp281_root is None:
        args.rp281_root = Path("dataset/RP_281")
    args.manifest, args.custom = None, False
    args.source = "google-npz:" + file_hash(args.weights)
    if not args.dry_run and args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Run on a GPU node with your training environment.")
    cub_root = args.root
    comparisons = []
    readiness = (
        check_rp281(args.rp281_root) if args.rp281_root is not None and not rp_batch else None
    )
    if readiness is not None:
        print(
            f"RP-281 metadata | {readiness['status']} | {readiness.get('reason', args.rp281_root)}",
            flush=True,
        )
    if rp_batch:
        round_number = 13 if args.rp281_confirm else (12 if args.rp281_views else 11)
        if args.rp281_teachers:
            round_number = 14
        if args.rp281_kl_confirm:
            round_number = 15
        out = args.out or Path(f"runs/transfg-round{round_number}")
        out.mkdir(parents=True, exist_ok=True)
        readiness = listed_manifest(args.rp281_root, out)
        report = out / "rp281-manifest.json"
        write_json(report, readiness)
        print(
            f"RP-281 split | {readiness['status']} | {readiness.get('reason', report)}", flush=True
        )
        if readiness["status"] != "checked":
            reason = readiness["reason"]
            rows = [
                dict(dataset="rp281", run="split check", seed="—", status="failed", reason=reason)
            ]
            bundle(
                out,
                rows,
                [(report, report.name)],
                extra_lines=[f"RP-281 split check failed | {reason}"],
                official=rp_official,
            )
            raise SystemExit(1)
        args.manifest = out / readiness["candidate"]
        if args.rp281_teachers or args.rp281_kl_confirm:
            rows, files, comparisons = run_rp_teachers(args, out, official=args.rp281_kl_confirm)
        elif args.rp281_views:
            rows, files, comparisons = run_rp_views(args, out)
        else:
            rows, files, comparisons = run_official(
                args, out, rp281=True, confirm_views=args.rp281_confirm
            )
    elif args.official:
        out = args.out or Path("runs/transfg-round10")
        if readiness is not None and not args.dry_run:
            out.mkdir(parents=True, exist_ok=True)
            readiness = inspect_layout(args.rp281_root, out, readiness)
            write_json(out / "rp281-manifest.json", readiness)
            print(
                f"RP-281 layout | {readiness['status']} | {out / 'rp281-manifest.json'}", flush=True
            )
        rows, files, comparisons = run_official(args, out)
    elif args.transfer or args.decouple:
        out = args.out or Path("runs/transfg-round8" if args.decouple else "runs/transfg-round7")
        roots = {"cars": args.cars_root, "nabirds": args.nabirds_root}
        rows, files = [], []
        reference_modes = ("peak", "fixed", "pooled-grid", "parts")
        for dataset, seeds in TRANSFER_SEEDS.items():
            references = [(1, "teacher")] + [
                (seed, mode) for seed in seeds for mode in reference_modes
            ]
            plan = list(references)
            reused = {}
            if args.decouple:
                previous = (args.previous or Path("runs/transfg-round7")) / dataset
                reused = {job: previous for job in references}
                plan.extend(
                    (seed, mode) for seed in seeds for mode in ("logits", "dkd", "pooled-grid-dkd")
                )
            subset, artifacts = run_suite(
                args, dataset, roots[dataset], plan, out / dataset, reused
            )
            rows.extend(subset)
            files.extend(artifacts)
        if args.decouple:
            comparisons = paired_comparisons(
                rows, TRANSFER_SEEDS, "pooled-grid-dkd", ("pooled-grid", "dkd", "parts")
            )
            comparisons += paired_comparisons(rows, TRANSFER_SEEDS, "dkd", ("logits",))
        else:
            comparisons = paired_comparisons(
                rows, TRANSFER_SEEDS, "parts", ("pooled-grid", "fixed", "peak")
            )
    elif args.pool_targets or args.repeat_dkd:
        out = args.out or Path("runs/transfg-round9" if args.repeat_dkd else "runs/transfg-round6")
        rows, files = run_cub_dogs(args, out)
        if args.repeat_dkd:
            comparisons = paired_comparisons(
                rows, POOL_SEEDS, "dkd", ("logits", "parts", "pooled-grid")
            )
            comparisons += paired_comparisons(
                rows, POOL_SEEDS, "pooled-grid-dkd", ("pooled-grid", "dkd")
            )
        else:
            comparisons = paired_comparisons(
                rows, POOL_SEEDS, "pooled-parts", ("pooled-grid", "parts", "logits")
            )
    elif args.repeat_dogs:
        previous = (args.previous or Path("runs/transfg-round4")) / "dogs"
        checkpoint = previous / "teacher-56" / "train" / "best.pt"
        if not checkpoint.is_file():
            parser.error(f"Round 4 Dog-S teacher checkpoint required at {checkpoint}")
        out = args.out or Path("runs/transfg-round5")
        reused = {job: previous for job in DOGS_FOLLOWUP}
        rows, files = run_suite(args, "dogs", args.dogs_root, DOGS_REPEAT, out / "dogs", reused)
    elif args.follow_up:
        out = args.out or Path("runs/transfg-round4")
        previous = args.previous or Path("runs/transfg-round3")
        reused = {job: previous for job in CUB_FOLLOWUP if job[1] != "shuffled"}
        rows, files = run_suite(args, "cub", cub_root, CUB_FOLLOWUP, out / "cub", reused)
        dog_rows, dog_files = run_suite(args, "dogs", args.dogs_root, DOGS_FOLLOWUP, out / "dogs")
        rows.extend(dog_rows)
        files.extend(dog_files)
    else:
        out = args.out or Path("runs/transfg-round3")
        rows, files = run_suite(args, "cub", cub_root, PLAN, out)
    if args.dry_run:
        if any(row["status"] == "failed" for row in rows):
            raise SystemExit(1)
        return
    out.mkdir(parents=True, exist_ok=True)
    if readiness is not None:
        report = out / "rp281-manifest.json"
        write_json(report, readiness)
        files.append((report, report.name))
        if readiness.get("candidate"):
            name = readiness["candidate"]
            files.append((out / name, name))
        comparisons.extend(["", f"RP-281 metadata | {readiness['status']} | {report.name}"])
    bundle(
        out,
        rows,
        files,
        summarize_seeds=args.repeat_dogs,
        extra_lines=comparisons,
        official=args.official or rp_official,
        final_validation=args.rp281_teachers,
    )
    if any(row["status"] != "completed" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
