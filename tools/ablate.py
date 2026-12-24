"""Reproducible train-only validation matrix. Never touches test images."""

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

CASES = {
    "vit": [
        "parts=0",
        "refine=false",
        "aux=0",
        "diversity=0",
        "alignment=off",
        "second=0",
        "shift=0",
    ],
    "parts": ["refine=false", "diversity=0", "alignment=off", "second=0", "shift=0"],
    "local": ["alignment=off", "second=0", "shift=0"],
    "two_ce": ["alignment=off"],
    "logits": ["alignment=logits"],
    "uniform": ["alignment=uniform"],
    "reference": ["alignment=reference"],
    "permuted": ["alignment=permuted"],
    "stable": ["alignment=stable"],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True)
    parser.add_argument("--weights", default="assets/ViT-B_16.npz")
    parser.add_argument("--dataset", default="cub")
    parser.add_argument("--out", type=Path, default=Path("runs/ablation"))
    parser.add_argument("--cases", nargs="+", default=list(CASES), choices=list(CASES))
    parser.add_argument("--seeds", nargs="+", type=int, default=[1])
    parser.add_argument("--low", default=28, type=int)
    parser.add_argument("--second", default=56, type=int)
    parser.add_argument("--shift", default=0.25, type=float)
    parser.add_argument("--epochs", default=50, type=int)
    parser.add_argument("--batch", default=8, type=int)
    parser.add_argument("--accum", default=2, type=int)
    parser.add_argument("--workers", default=2, type=int)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    results = []
    for case in args.cases:
        for seed in args.seeds:
            out = args.out / f"{args.dataset}-{args.low}-{case}-{seed}"
            cmd = [
                sys.executable,
                "-m",
                "lrfgvc",
                "train",
                "--root",
                args.root,
                "--weights",
                args.weights,
                "--config",
                "configs/paired.yaml",
                "--out",
                str(out),
                "--workers",
                str(args.workers),
                "--set",
                f"dataset={args.dataset}",
                f"low={args.low}",
                f"second={args.second}",
                f"shift={args.shift}",
                f"seed={seed}",
                f"epochs={args.epochs}",
                f"warmup={min(5, args.epochs - 1)}",
                f"batch={args.batch}",
                f"accum={args.accum}",
                *CASES[case],
            ]
            print(shlex.join(cmd), flush=True)
            if args.run:
                subprocess.run(cmd, check=True)
                record = json.loads((out / f"epoch-{args.epochs:04d}.json").read_text())
                results.append(
                    {"case": case, "seed": seed, "val": record["val"], "train": record["train"]}
                )
                (args.out / "dev_summary.json").write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
