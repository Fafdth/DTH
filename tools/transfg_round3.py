"""Queue one TransFG teacher and paired student ablations at 28→224."""

import argparse
import hashlib
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import torch

from lrfgvc.config import Config, config
from lrfgvc.engine import prepare, write_json

from .transfg_round2 import CONFIG, read_json, run_job

PLAN = [(1, "teacher"), (2, "logits"), (2, "parts"), (2, "shuffled"), (3, "logits"), (3, "parts")]


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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


def bundle(out, rows, files):
    summary = out / "summary.md"
    lines = [
        "| Run | Seed | Status | Best epoch | Top-1 | Top-5 | Δ vs fixed | Δ vs logits KD |",
        "|---|---:|---|---:|---:|---:|---:|---:|",
    ]

    def delta(row, key):
        value = row.get(key)
        return "—" if value is None else f"{value:+.2f} pp"

    for row in rows:
        label = f"| {row['run']} | {row['seed']} | {row['status']}"
        if row["status"] == "completed":
            numbers = f"{row['epoch']} | {row['top1']:.2f}% | {row['top5']:.2f}%"
            extra = f"{delta(row, 'delta_fixed')} | {delta(row, 'delta_logits')}"
            lines.append(f"{label} | {numbers} | {extra} |")
        else:
            lines.append(f"{label} | — | — | — | — | — |")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("dataset/CUB_200_2011"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, default=Path("runs/transfg-round2"))
    parser.add_argument("--out", type=Path, default=Path("runs/transfg-round3"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    args.manifest, args.custom = None, False

    _, val, _, data = prepare(args, config(CONFIG, []))
    if not val:
        parser.error("The batch requires a development validation split")
    source = "google-npz:" + file_hash(args.weights)
    print(f"CUB-S | val={len(val)} | weights={source}")
    for step, (seed, mode) in enumerate(PLAN, 1):
        low = 56 if mode == "teacher" else 28
        print(f"Queue {step}/{len(PLAN)} | {mode} | seed={seed} | {low}→224")
    if args.dry_run:
        return
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Run on a GPU node with your training environment.")

    args.out.mkdir(parents=True, exist_ok=True)
    rows, files, logits = [], [], {}
    teacher_path = teacher_record = None
    for step, (seed, mode) in enumerate(PLAN, 1):
        is_teacher = mode == "teacher"
        label = "teacher-56" if is_teacher else f"student-28-s{seed}-{mode}"
        directory = args.out / label
        row = {"run": label, "seed": seed}
        rows.append(row)
        if not is_teacher and teacher_path is None:
            row.update(status="skipped", reason="Teacher unavailable")
            continue
        print(f"\n[{step}/{len(PLAN)}] {label} | seed={seed}", flush=True)
        overrides = ["part_pool=fixed", f"seed={seed}"]
        overrides += ["low=56"] if is_teacher else ["second=56", f"distill={mode}"]
        cfg = config(CONFIG, overrides)
        expected = {"config": vars(cfg), "data": data, "source": source}
        if not is_teacher:
            expected["teacher"] = teacher_record
        try:
            report = run_job(args, directory, args.root, overrides, expected, teacher=teacher_path)
            if is_teacher:
                path = directory / "train" / "best.pt"
                teacher_record = {"sha256": file_hash(path), "epoch": report["epoch"], "low": 56}
                teacher_path = path
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            row.update(status="failed", reason=str(exc))
            interim = sorted(directory.glob("*.log"))
            files.extend((path, path.relative_to(args.out)) for path in interim)
            print(f"  FAILED | {directory} | {exc}", flush=True)
            continue

        metrics = report["metrics"]
        top1 = metrics["top1"]
        correct = round(top1 * metrics["n"] / 100)
        row.update(
            status="completed",
            epoch=report["epoch"],
            n=metrics["n"],
            correct=correct,
            top1=top1,
            top5=metrics["top5"],
        )
        if not is_teacher:
            previous = args.baseline / f"cub-28-s{seed}-fixed" / "val"
            fixed = base_score(previous / "evaluation.json", expected)
            if fixed is not None:
                row["delta_fixed"] = top1 - fixed
                if mode == "logits":
                    for name in ("evaluation.json", "predictions.npz"):
                        files.append((previous / name, f"baseline/fixed-s{seed}/{name}"))
            if mode == "logits":
                logits[seed] = top1
            elif seed in logits:
                row["delta_logits"] = top1 - logits[seed]

        artifacts = [directory / "val" / name for name in ("evaluation.json", "predictions.npz")]
        artifacts += sorted((directory / "train").glob("epoch-*.json"))
        files.extend((path, path.relative_to(args.out)) for path in artifacts)
        print(
            f"  BEST | epoch={report['epoch']:02d} | Top-1={top1:.2f}% ({correct}/{metrics['n']})"
            f" | Top-5={metrics['top5']:.2f}%",
            flush=True,
        )
    bundle(args.out, rows, files)
    if any(row["status"] != "completed" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
