"""Measure TransFG prediction and patch stability on the checkpoint's CUB validation split."""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from lrfgvc.config import Config
from lrfgvc.data import LowImages, crop, low_view
from lrfgvc.engine import dataset, environment, make_loader, prepare, write_json

SHIFTS = {"x_plus": (0.25, 0), "x_minus": (-0.25, 0), "y_plus": (0, 0.25), "y_minus": (0, -0.25)}


class ReflectedView(LowImages):
    def __getitem__(self, index):
        path, label, _ = self.rows[index]
        with Image.open(self.root / path) as image:
            center = crop(image.convert("RGB"), self.size, self.short, False, None)
        view = low_view(center, self.low, self.size, self.phase, self.method, reflect=True)
        return view, label


@torch.inference_mode()
def evaluate(model, loader, device):
    predictions, parts = [], []
    select = model.transformer.encoder.part_select
    with select.register_forward_hook(lambda mod, args, out: parts.append(out[1].cpu())):
        for images, _ in loader:
            logits = model(images.to(device, non_blocking=True)).float().cpu()
            if not logits.isfinite().all():
                raise FloatingPointError("Non-finite validation logits")
            # Use the same ranking operation as the DTH validation entry point.
            predictions.append(logits.topk(min(5, logits.size(1))).indices[:, 0])
    return torch.cat(predictions).numpy(), torch.cat(parts).numpy()


def compare(reference, shifted, labels, grid):
    base_pred, base_parts = reference
    pred, parts = shifted
    dx = np.abs(base_parts % grid - parts % grid)
    dy = np.abs(base_parts // grid - parts // grid)
    return {
        "top1_pct": 100 * float((pred == labels).mean()),
        "flips": int((pred != base_pred).sum()),
        "correct_to_wrong": int(((base_pred == labels) & (pred != labels)).sum()),
        "wrong_to_correct": int(((base_pred != labels) & (pred == labels)).sum()),
        "heads_moved_over_one_grid_cell_pct": 100 * float((np.maximum(dx, dy) > 1).mean()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="dataset/CUB_200_2011")
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("runs/cub-28-transfg/train/best.pt")
    )
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out-parent", type=Path, help="Parent directory for a new phase-* result")
    parser.set_defaults(manifest=None, custom=False)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    cfg = Config(**checkpoint["config"]).validate()
    if (cfg.arch, cfg.dataset) != ("transfg", "cub"):
        raise ValueError("This diagnostic requires a TransFG CUB checkpoint")
    _, val, _, info = prepare(args, cfg)
    if not val or info != checkpoint["data"]:
        raise ValueError("The original development validation split is required")
    model = cfg.build(len(info["labels"]))
    model.load_state_dict(checkpoint["model"], strict=True)
    model.to(args.device).eval()
    epoch = checkpoint["epoch"]
    del checkpoint

    labels = np.array([row[1] for row in val])
    grid = (cfg.size - 16) // cfg.patch_stride + 1
    original = evaluate(model, make_loader(args, cfg, dataset(args, cfg, val)), args.device)
    print(
        f"Standard validation: {int((original[0] == labels).sum())}/{len(val)} correct", flush=True
    )
    views = {"standard": original}
    metrics = {}
    for name, phase in {"reflect_zero": (0, 0), **SHIFTS}.items():
        ds = ReflectedView(
            args.root, val, cfg.size, cfg.short, cfg.low, method=cfg.method, phase=phase
        )
        result = evaluate(model, make_loader(args, cfg, ds), args.device)
        reference = original if name == "reflect_zero" else views["reflect_zero"]
        metrics[name] = compare(reference, result, labels, grid)
        views[name] = result
        print(name, metrics[name], flush=True)

    base = views["reflect_zero"][0]
    flips = np.stack([views[name][0] != base for name in SHIFTS])
    parent = args.out_parent or args.checkpoint.parent.parent
    parent.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="phase-", dir=parent))
    report = {
        "checkpoint": str(args.checkpoint),
        "epoch": epoch,
        "split": "val",
        "val_sha256": info["val_sha256"],
        "n": len(val),
        "low": cfg.low,
        "size": cfg.size,
        "patch_stride": cfg.patch_stride,
        "method": cfg.method,
        "shifts_in_lr_pixels": SHIFTS,
        "env": environment(),
        "standard_top1_pct": 100 * float((original[0] == labels).mean()),
        "reference": {"reflect_zero": "standard", "shifts": "reflect_zero"},
        "by_view": metrics,
        "mean_flip_pct_over_four_shifts": 100 * float(flips.mean()),
        "images_flipping_under_any_shift": int(flips.any(axis=0).sum()),
    }
    np.savez_compressed(
        out / "views.npz",
        paths=np.array([row[0] for row in val]),
        labels=labels,
        view_names=np.array(list(views)),
        top1=np.stack([v[0] for v in views.values()]),
        part_indices=np.stack([v[1] for v in views.values()]),
    )
    write_json(out / "summary.json", report)
    print(f"Mean flip rate: {report['mean_flip_pct_over_four_shifts']:.2f}%")
    print(f"Results: {out / 'summary.json'}")


if __name__ == "__main__":
    main()
