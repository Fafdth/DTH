"""Run paired TransFG development experiments and bundle their evaluation reports."""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from lrfgvc.config import Config, config
from lrfgvc.data import fingerprint
from lrfgvc.engine import prepare

PLAN = [
    ("cub", 2, "peak"),
    ("cub", 2, "fixed"),
    ("cub", 2, "attention"),
    ("cub", 3, "peak"),
    ("cub", 3, "fixed"),
    ("dogs", 1, "peak"),
    ("dogs", 1, "fixed"),
]
CONFIG = "configs/transfg.yaml"


def read_json(path):
    return json.loads(path.read_text())


def run_job(args, directory, root, overrides, expected, *, teacher=None, final_validation=False):
    official = expected["config"]["val_fraction"] == 0
    split = "test" if official else "val"
    use_last = official or final_validation
    train, evaluation = directory / "train", directory / split
    report = evaluation / "evaluation.json"
    directory.mkdir(parents=True, exist_ok=True)
    common = [
        "--root",
        str(root),
        "--device",
        args.device,
        "--workers",
        str(args.workers),
    ]

    if getattr(args, "manifest", None) is not None:
        common.extend(["--manifest", str(args.manifest)])

    def launch(command, options):
        log = directory / f"{command}.log"
        print(f"  {command} | log {log}", flush=True)
        cmd = [sys.executable, "-u", "-m", "lrfgvc", command, *common, *options]
        with (
            log.open("a", encoding="utf-8", buffering=1) as stream,
            subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as p,
        ):
            for line in p.stdout:
                stream.write(line)
                if command == "train" and line.startswith('{"epoch":'):
                    record = json.loads(line)
                    epoch = record["epoch"]
                    if epoch == 1 or epoch % 5 == 0 or epoch == expected["config"]["epochs"]:
                        phase = "train" if official else "val"
                        score = record[phase]["top1"]
                        print(f"  epoch {epoch:02d} | {phase} Top-1 {score:.2f}%", flush=True)
            if p.wait():
                raise subprocess.CalledProcessError(p.returncode, cmd)

    def check_identity(record):
        record["config"] = vars(Config(**record["config"]))
        for key, value in expected.items():
            if record[key] != value:
                raise ValueError(f"{directory}: mismatched {key}. Use a new --out directory.")

    def checked_report():
        saved = read_json(report)
        check_identity(saved)
        if not (evaluation / "predictions.npz").is_file() or saved["split"] != split:
            raise ValueError(f"{directory}: incomplete {split} artifacts")
        if use_last and (
            saved["epoch"] != expected["config"]["epochs"]
            or saved["metrics"]["n"] != expected["data"][split]
        ):
            raise ValueError(f"{directory}: expected final epoch and complete {split} split")
        if use_last:
            with np.load(evaluation / "predictions.npz", allow_pickle=False) as arrays:
                paths, labels, top5 = (arrays[k] for k in ("paths", "labels", "top5"))
            n = saved["metrics"]["n"]
            if (
                paths.shape != (n,)
                or labels.shape != (n,)
                or top5.shape != (n, min(5, len(saved["data"]["labels"])))
            ):
                raise ValueError(f"{directory}: mismatched {split} prediction dimensions")
            source_split = "test" if official else "train"
            rows = [
                (p, label, source_split)
                for p, label in zip(paths.tolist(), labels.tolist(), strict=True)
            ]
            if fingerprint(rows) != saved["data"][f"{split}_sha256"]:
                raise ValueError(
                    f"{directory}: prediction paths or labels differ from the {split} split"
                )
            hits = top5 == labels[:, None]
            if not np.allclose(
                [100 * hits[:, 0].mean(), 100 * hits.any(1).mean()],
                [saved["metrics"]["top1"], saved["metrics"]["top5"]],
                atol=1e-8,
                rtol=0,
            ):
                raise ValueError(
                    f"{directory}: prediction accuracy differs from the {split} report"
                )
        return saved

    if report.is_file():
        return checked_report()
    metadata = train / "metadata.json"
    if metadata.is_file():
        check_identity(read_json(metadata))
    final_epoch = train / f"epoch-{expected['config']['epochs']:04d}.json"
    if not final_epoch.is_file():
        options = ["--out", str(train)]
        if (train / "last.pt").is_file():
            if not metadata.is_file():
                raise ValueError(f"{directory}: missing training metadata")
            options += ["--resume"]
        else:
            if (
                train.is_dir()
                and any(train.iterdir())
                and all(
                    p.name in {"metadata.tmp", "metadata.json", "last.tmp"} for p in train.iterdir()
                )
            ):
                # Preserve a first-epoch interruption before any recoverable checkpoint.
                backup = Path(mkdtemp(prefix="before-first-checkpoint-", dir=directory))
                train.rename(backup / "train")
            options += ["--config", CONFIG, "--weights", str(args.weights), "--set", *overrides]
        if teacher is not None:
            options += ["--teacher", str(teacher)]
        launch("train", options)
    with TemporaryDirectory(prefix=".eval-", dir=directory) as temporary:
        result = Path(temporary) / split
        checkpoint = train / ("last.pt" if use_last else "best.pt")
        launch("eval", ["--split", split, "--checkpoint", str(checkpoint), "--out", str(result)])
        result.rename(evaluation)
    return checked_report()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cub-root", type=Path, default=Path("dataset/CUB_200_2011"))
    parser.add_argument("--dogs-root", type=Path, default=Path("dataset/dog"))
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/transfg-round2"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cub-only", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Check data and print the queue")
    args = parser.parse_args()
    args.manifest, args.custom = None, False
    roots = {"cub": args.cub_root, "dogs": args.dogs_root}
    plan = [row for row in PLAN if not args.cub_only or row[0] == "cub"]
    data = {}
    unavailable = {}
    for name in dict.fromkeys(row[0] for row in plan):
        args.root = roots[name]
        try:
            _, _, _, data[name] = prepare(args, config(CONFIG, [f"dataset={name}"]))
        except (OSError, ValueError) as exc:
            unavailable[name] = str(exc)
            print(f"Data unavailable | {name} | {roots[name]} | {exc}", flush=True)
    with args.weights.open("rb") as stream:
        source = "google-npz:" + hashlib.file_digest(stream, "sha256").hexdigest()
    print(f"Weights | {source}")
    for i, (name, seed, pool) in enumerate(plan, 1):
        flag = "ready" if name in data else "skip"
        print(f"Queue {i}/{len(plan)} | {name} 28→224 | seed={seed} | {pool} | {flag}")
    if args.dry_run:
        return

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA is unavailable. Run on a GPU node with your training environment.")
    args.out.mkdir(parents=True, exist_ok=True)
    baseline = {}
    rows = []
    files = []
    for i, (name, seed, pool) in enumerate(plan, 1):
        directory = args.out / f"{name}-28-s{seed}-{pool}"
        row = {"dataset": name, "seed": seed, "part_pool": pool}
        rows.append(row)
        if name in unavailable:
            row.update(status="skipped", reason=unavailable[name])
            continue
        print(f"\n[{i}/{len(plan)}] {name} 28→224 | seed={seed} | {pool}", flush=True)
        overrides = [f"dataset={name}", f"seed={seed}", f"part_pool={pool}"]
        cfg = config(CONFIG, overrides)
        expected = {"config": vars(cfg), "data": data[name], "source": source}
        try:
            report = run_job(args, directory, roots[name], overrides, expected)
        except (OSError, ValueError, subprocess.CalledProcessError) as exc:
            row.update(status="failed", reason=str(exc))
            print(f"  FAILED | {directory} | {exc}", flush=True)
            files.extend(sorted(directory.glob("*.log")))
            continue
        metrics = report["metrics"]
        top1 = metrics["top1"]
        key = (name, seed)
        if pool == "peak":
            baseline[key] = top1
        delta = top1 - baseline[key] if key in baseline else None
        correct = round(top1 * metrics["n"] / 100)
        row.update(
            status="completed",
            epoch=report["epoch"],
            n=metrics["n"],
            correct=correct,
            top1=top1,
            top5=metrics["top5"],
            delta_pp=delta,
        )
        files.extend([directory / "val" / file for file in ("evaluation.json", "predictions.npz")])
        files.extend(sorted((directory / "train").glob("epoch-*.json")))
        files.append(directory / "train" / "metadata.json")
        print(
            f"  BEST | epoch={report['epoch']} | Top-1={top1:.2f}% ({correct}/{metrics['n']})"
            f" | Top-5={metrics['top5']:.2f}%"
            + (f" | baseline {delta:+.2f} pp" if delta is not None else ""),
            flush=True,
        )

    header = "| Dataset | Seed | Pool | Status | Best epoch | Top-1 | Top-5 | Δ vs baseline |"
    text = [header, "|---|---:|---|---|---:|---:|---:|---:|"]
    for row in rows:
        prefix = f"| {row['dataset']} | {row['seed']} | {row['part_pool']} | {row['status']}"
        if row["status"] == "completed":
            delta = row["delta_pp"]
            text.append(
                f"{prefix} | {row['epoch']} | {row['top1']:.2f}% | {row['top5']:.2f}% | "
                f"{f'{delta:+.2f} pp' if delta is not None else '—'} |"
            )
        else:
            text.append(f"{prefix} | — | — | — | — |")
    summary = args.out / "summary.md"
    summary.write_text("\n".join(text) + "\n", encoding="utf-8")
    manifest = args.out / "summary.json"
    manifest.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    bundle = args.out / "results.zip"
    temporary_bundle = bundle.with_suffix(".zip.tmp")
    with ZipFile(temporary_bundle, "w", compression=ZIP_DEFLATED) as archive:
        for path in [summary, manifest, *files]:
            if path.is_file():
                archive.write(path, path.relative_to(args.out))
        for variant in ("transfg", "transfg-fixed", "transfg-adaptive"):
            previous = Path("runs") / f"cub-28-{variant}" / "val"
            for filename in ("evaluation.json", "predictions.npz"):
                file = previous / filename
                if file.is_file():
                    archive.write(file, Path("previous") / previous.parent.name / filename)
    temporary_bundle.replace(bundle)
    print(f"\n{summary.read_text(encoding='utf-8')}\nResults ZIP | {bundle}")
    if any(row["status"] != "completed" for row in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
