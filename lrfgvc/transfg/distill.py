"""Single-view TransFG students with a frozen, spatially aligned training teacher."""

import hashlib
from pathlib import Path

import torch
from torch.nn import functional as F

from lrfgvc.config import FEATURE_DISTILLATION, Config
from TransFG.models.modeling import neighbor_tokens


def load_teacher(cfg, data, path, device):
    with Path(path).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        checkpoint = torch.load(stream, weights_only=True, map_location="cpu")
    teacher_cfg = Config(**checkpoint["config"]).validate()
    geometry = ("arch", "dataset", "size", "short", "method", "patch_stride", "tiny")
    if (
        checkpoint["data"] != data
        or any(getattr(cfg, key) != getattr(teacher_cfg, key) for key in geometry)
        or teacher_cfg.low != cfg.second
        or teacher_cfg.distill != "off"
    ):
        raise ValueError(
            "Teacher needs the same dataset, split and patch geometry at resolution second"
        )
    teacher = teacher_cfg.build(len(data["labels"]))
    teacher.load_state_dict(checkpoint["model"])
    teacher.requires_grad_(False).eval().to(device)
    return teacher, {"sha256": digest, "epoch": checkpoint["epoch"], "low": teacher_cfg.low}


def distillation(student, teacher, labels, mode):
    """Return the weighted auxiliary loss and raw metrics for the training log."""
    s_logits = student["logits"].float()
    t_logits = teacher["logits"].detach().float()
    correct = t_logits.argmax(1) == labels
    temperature = 2.0
    kd = temperature**2 * F.kl_div(
        F.log_softmax(s_logits / temperature, dim=1),
        F.softmax(t_logits / temperature, dim=1),
        reduction="batchmean",
    )
    loss = 0.5 * kd
    stats = {"kd": kd.detach(), "teacher_top1": 100 * correct.float().mean()}
    if mode in FEATURE_DISTILLATION:
        source = student["patches"].float()
        target = teacher["patches"].detach().float()
        if mode == "pooled-grid":
            # The first token is CLS. Give every spatial patch equal weight.
            source = source[:, 1:].mean(1, keepdim=True)
            target = target[:, 1:].mean(1, keepdim=True)
        else:
            regions = teacher["indices"]
            source = neighbor_tokens(source, regions)
            target = neighbor_tokens(target, regions)
            if mode == "pooled-parts":
                source = source.mean(1, keepdim=True)
                target = target.mean(1, keepdim=True)
            elif mode == "shuffled":
                target = target.roll(1, dims=1)
        distance = 1 - F.cosine_similarity(source, target, dim=-1)
        # Average over the entire batch, keeping the weight independent of coverage.
        local = (distance.mean(1) * correct).mean()
        loss = loss + 0.25 * local
        stats["kd_parts"] = local.detach()
    return loss, stats
