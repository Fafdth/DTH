import hashlib
import json
import math
import os
import platform
import random
import sys
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import numpy as np
import PIL
import torch
from torch.utils.data import DataLoader

from .config import Config, config
from .data import LowImages, fingerprint, partition, records
from .losses import objective
from .model import load_google


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    os.replace(tmp, path)


def environment():
    return dict(
        torch=str(torch.__version__),
        pillow=PIL.__version__,
        python=platform.python_version(),
        numpy=np.__version__,
        cuda=torch.version.cuda,
        command=sys.argv,
    )


def make_loader(args, cfg, ds, epoch=None):
    training = epoch is not None
    if training:
        ds.epoch = epoch
    gen = torch.Generator().manual_seed(cfg.seed + (epoch or 0))
    return DataLoader(
        ds,
        batch_size=cfg.batch,
        shuffle=training,
        generator=gen,
        num_workers=args.workers,
        pin_memory=args.device.startswith("cuda"),
        drop_last=training,
    )


def prepare(args, cfg):
    rows, names = records(args.root, cfg.dataset, args.manifest, strict=not args.custom)
    train, val, test = partition(rows, cfg.val_fraction, cfg.split_seed)
    info = {
        "sha256": fingerprint(rows),
        "labels": names,
        "custom": args.custom,
        "train": len(train),
        "val": len(val),
        "test": len(test),
        "train_sha256": fingerprint(train),
        "val_sha256": fingerprint(val),
        "test_sha256": fingerprint(test),
    }
    return train, val, test, info


def dataset(args, cfg, rows, training=False, official_test=False):
    low = cfg.low
    if cfg.teacher_train_low and (
        training or (not official_test and cfg.validate_at_teacher_resolution)
    ):
        low = cfg.teacher_train_low
    return LowImages(
        args.root,
        rows,
        cfg.size,
        cfg.short,
        low,
        training,
        cfg.second if training else 0,
        cfg.shift if training else 0,
        native=(cfg.dataset == "rp281" if official_test else not training and cfg.val_full_frame),
        train_full_frame=cfg.train_full_frame,
        train_flip=cfg.train_flip,
        seed=cfg.seed,
        method=cfg.method,
    )


def schedule(step, total, warmup):
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(total - warmup, 1)
    return (1 + math.cos(math.pi * progress)) / 2


def optimizer(model, cfg):
    base, heads = [], []
    new_params = (
        "head.",
        "queries",
        "gate.",
        "local_head.",
        "part_head.",
        "transformer.encoder.part_layer.",
    )
    for name, param in model.named_parameters():
        group = heads if name.startswith(new_params) else base
        group.append(param)
    params = [{"params": base, "scale": cfg.backbone_scale}, {"params": heads, "scale": 1.0}]
    return torch.optim.SGD(
        params, lr=cfg.lr, momentum=cfg.momentum, weight_decay=cfg.weight_decay, foreach=False
    )


def train_epoch(model, optim, loader, cfg, device, epoch, scaler, smoke=False, teacher=None):
    model.train()
    metrics = Counter()
    n = 0
    steps = math.ceil(len(loader) / cfg.accum)
    if not steps:
        raise ValueError("Not enough training examples for a batch")
    optim.zero_grad(set_to_none=True)
    start = time.monotonic()
    for i, batch in enumerate(loader):
        x, y, *rest = [t.to(device, non_blocking=True) for t in batch]
        micro = min(cfg.accum, len(loader) - (i // cfg.accum) * cfg.accum)
        t = epoch * steps + i // cfg.accum
        lr = cfg.lr * schedule(t, cfg.epochs * steps, cfg.warmup * steps)
        for g in optim.param_groups:
            g["lr"] = lr * g["scale"]
        with torch.autocast(
            device_type=device.type, enabled=scaler.is_enabled(), dtype=torch.float16
        ):
            loss, stats = objective(model, x, y, rest[0] if rest else None, cfg, teacher)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at epoch {epoch + 1}, batch {i}")
        scaler.scale(loss / micro).backward()
        if (i + 1) % cfg.accum == 0 or i + 1 == len(loader):
            scaler.unscale_(optim)
            norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                cfg.clip_grad or math.inf,
                error_if_nonfinite=not scaler.is_enabled(),
            )
            scaler.step(optim)
            scaler.update()
            optim.zero_grad(set_to_none=True)
        n += len(y)
        for k, v in stats.items():
            metrics[k] += v * len(y)
        if (i + 1) % 100 == 0:
            print(
                f"epoch {epoch + 1} batch {i + 1}/{len(loader)} lr={lr:.3g} loss={float(loss.detach()):.4f}",
                flush=True,
            )
        if smoke and ((i + 1) % cfg.accum == 0 or i + 1 == len(loader)):
            break
    result = {k: round(float(v) / n, 6) for k, v in metrics.items()}
    result.update(
        n=n,
        lr=lr,
        seconds=round(time.monotonic() - start, 2),
        last_grad_norm=float(norm) if torch.isfinite(norm) else None,
    )
    return result


@torch.inference_mode()
def measure(model, loader, device, num_classes, export=None):
    model.eval()
    cm = torch.zeros((num_classes, num_classes), dtype=torch.int64)
    hits, total, ce = 0, 0, 0.0
    ids = []
    for x, y in loader:
        logits = model(x.to(device, non_blocking=True)).float().cpu()
        if not torch.isfinite(logits).all():
            raise FloatingPointError("Invalid evaluation logits")
        ce += torch.nn.functional.cross_entropy(logits, y, reduction="sum").item()
        pred = logits.topk(min(5, num_classes), dim=1).indices
        cm += torch.bincount(y * num_classes + pred[:, 0], minlength=num_classes**2).reshape_as(cm)
        hits += int((pred == y[:, None]).any(1).sum())
        total += len(y)
        if export:
            ids.extend(pred.tolist())
    if total == 0:
        raise ValueError("Empty evaluation split")
    if export:
        np.savez_compressed(
            export / "predictions.npz",
            confusion=cm.numpy(),
            top5=np.array(ids),
            labels=np.array([r[1] for r in loader.dataset.rows]),
            paths=np.array([r[0] for r in loader.dataset.rows]),
        )
    return dict(
        n=total,
        top1=100 * int(cm.trace()) / total,
        top5=100 * hits / total,
        ce=ce / total,
        macro=100 * float((cm.diag().double() / cm.sum(1).clamp_min(1)).mean()),
    )


def save(directory, state, best):
    for name in ["last"] + (["best"] if best else []):
        tmp = directory / (name + ".tmp")
        obj = (
            state
            if name == "last"
            else {k: v for k, v in state.items() if k not in ("optim", "scaler")}
        )
        torch.save(obj, tmp)
        os.replace(tmp, directory / (name + ".pt"))


def execute(args):
    checkpoint = None
    if args.command != "check":
        directory = Path(args.out)
    if args.command == "eval" or getattr(args, "resume", False):
        file = args.checkpoint if args.command == "eval" else directory / "last.pt"
        checkpoint = torch.load(file, map_location="cpu", weights_only=True)
        cfg = Config(**checkpoint["config"]).validate()
    else:
        cfg = config(args.config, args.set)
    if args.command == "check":
        train, val, test, info = prepare(args, cfg)
        print(json.dumps({**info, "labels": len(info["labels"])}, indent=2))
        for rows, training, official in [
            (train, True, False),
            (val, False, False),
            (test, False, True),
        ]:
            if rows:
                ds = dataset(args, cfg, rows, training, official)
                print("views:", [list(x.shape) for x in ds[0] if torch.is_tensor(x)])
        return

    if not getattr(args, "resume", False):
        if directory.exists() and any(directory.iterdir()):
            raise FileExistsError(f"Choose a new output directory or resume: {directory}")
        directory.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    torch.manual_seed(cfg.seed)
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    train, val, test, info = prepare(args, cfg)
    if checkpoint and info != checkpoint["data"]:
        raise ValueError("Dataset labels or official/development splits changed")
    classes = len(info["labels"])
    model = cfg.build(classes)
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        source = checkpoint["source"]
    elif cfg.tiny:
        source = "random-tiny"
    else:
        if cfg.arch == "transfg":
            with np.load(args.weights, allow_pickle=False) as weights:
                model.load_from(weights)
        else:
            load_google(model, args.weights)
        with Path(args.weights).open("rb") as stream:
            source = "google-npz:" + hashlib.file_digest(stream, "sha256").hexdigest()
    model.to(device)
    params = sum(p.numel() for p in model.parameters())
    meta = dict(config=asdict(cfg), data=info, source=source, params=params, env=environment())
    print(
        f"{cfg.dataset} train={len(train)} val={len(val)} test={len(test)} params={params:,}",
        flush=True,
    )
    if args.command == "eval":
        meta["training_env"] = checkpoint["env"]
        if "teacher" in checkpoint:
            meta["teacher"] = checkpoint["teacher"]
        official = args.split == "test"
        ds = dataset(args, cfg, test if official else val, official_test=official)
        selections = []
        capture = nullcontext()
        if getattr(args, "save_parts", False):
            if cfg.arch != "transfg":
                raise ValueError("--save-parts requires a TransFG checkpoint")
            capture = model.transformer.encoder.part_select.register_forward_hook(
                lambda module, inputs, output: selections.append(output[1].detach().cpu())
            )
        with capture:
            result = measure(model, make_loader(args, cfg, ds), device, classes, directory)
        if selections:
            np.save(
                directory / "part_indices.npy", torch.cat(selections).numpy(), allow_pickle=False
            )
        report = {**meta, "epoch": checkpoint["epoch"], "split": args.split, "metrics": result}
        write_json(directory / "evaluation.json", report)
        print(result)
        return

    teacher = None
    teacher_path = getattr(args, "teacher", None)
    if cfg.distill != "off":
        from .transfg.distill import load_teacher

        if teacher_path is None:
            raise ValueError("Pass --teacher for distillation, including when resuming")
        teacher, meta["teacher"] = load_teacher(cfg, info, teacher_path, device)
        if checkpoint and checkpoint.get("teacher") != meta["teacher"]:
            raise ValueError("Distillation teacher changed since this run started")
    elif teacher_path is not None:
        raise ValueError("--teacher requires a distillation mode")
    optim = optimizer(model, cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=cfg.amp and device.type == "cuda")
    start, best = 0, -1.0
    smoke = args.command == "smoke"
    if checkpoint:
        optim.load_state_dict(checkpoint["optim"])
        if scaler.is_enabled() and checkpoint["scaler"]:
            scaler.load_state_dict(checkpoint["scaler"])
        start, best = checkpoint["epoch"], checkpoint["best"]
        del checkpoint
    if not start:
        write_json(directory / "metadata.json", meta)
    tr = dataset(args, cfg, train, True)
    va = dataset(args, cfg, val)
    for epoch in range(start, cfg.epochs):
        if cfg.arch == "transfg":
            # Upstream TransFG uses dropout. Make its RNG restartable by epoch.
            torch.manual_seed(cfg.seed + epoch)
        if smoke:
            old = model.head.weight.detach().clone()
        metrics = train_epoch(
            model,
            optim,
            make_loader(args, cfg, tr, epoch),
            cfg,
            device,
            epoch,
            scaler,
            smoke,
            teacher,
        )
        rec = dict(epoch=epoch + 1, train=metrics)
        if smoke:
            rec.update(head_update=float((model.head.weight.detach() - old).abs().max()))
            if not 0 < rec["head_update"] < math.inf:
                raise FloatingPointError("No valid parameter update")
            write_json(directory / "smoke.json", rec)
            print(rec)
            return
        new_best = False
        if val:
            rec["val"] = measure(model, make_loader(args, cfg, va), device, classes)
            new_best = rec["val"]["top1"] > best
            best = max(best, rec["val"]["top1"])
        print(json.dumps(rec), flush=True)
        state = dict(
            **meta,
            model=model.state_dict(),
            optim=optim.state_dict(),
            scaler=scaler.state_dict(),
            epoch=epoch + 1,
            best=best,
        )
        save(directory, state, new_best)
        write_json(directory / f"epoch-{epoch + 1:04d}.json", rec)
