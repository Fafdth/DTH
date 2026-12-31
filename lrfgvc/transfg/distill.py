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
    teacher_low = teacher_cfg.teacher_train_low or teacher_cfg.low
    if (
        checkpoint["data"] != data
        or any(getattr(cfg, key) != getattr(teacher_cfg, key) for key in geometry)
        or teacher_low != cfg.second
        or teacher_cfg.distill != "off"
    ):
        raise ValueError(
            "Teacher needs the same dataset, split and patch geometry at resolution second"
        )
    teacher = teacher_cfg.build(len(data["labels"]))
    teacher.load_state_dict(checkpoint["model"])
    teacher.requires_grad_(False).eval().to(device)
    return teacher, {"sha256": digest, "epoch": checkpoint["epoch"], "low": teacher_low}


def decoupled_kl(s_logits, t_logits, labels, temperature):
    """Target-vs-rest and conditional non-target KL, each with coefficient one."""
    if s_logits.shape[1] < 2:
        raise ValueError("Decoupled KL requires at least two classes")
    # Gather C-1 finite logits per image, omitting its ground-truth class.
    columns = torch.arange(s_logits.shape[1] - 1, device=labels.device)
    others = columns + (columns >= labels[:, None]).long()

    def distributions(logits):
        scaled = logits / temperature
        rest = scaled.gather(1, others)
        binary = torch.cat((scaled.gather(1, labels[:, None]), rest.logsumexp(1, keepdim=True)), 1)
        return F.log_softmax(binary, dim=1), F.log_softmax(rest, dim=1)

    s_binary, s_rest = distributions(s_logits)
    t_binary, t_rest = distributions(t_logits.detach())
    target_kd = F.kl_div(s_binary, t_binary, log_target=True, reduction="batchmean")
    rest_kd = F.kl_div(s_rest, t_rest, log_target=True, reduction="batchmean")
    return temperature**2 * target_kd, temperature**2 * rest_kd


def distillation(student, teacher, labels, mode):
    """Return the weighted auxiliary loss and raw metrics for the training log."""
    s_logits = student["logits"].float()
    t_logits = teacher["logits"].detach().float()
    correct = t_logits.argmax(1) == labels
    temperature = 2.0
    stats = {"teacher_top1": 100 * correct.float().mean()}
    if mode in ("dkd", "pooled-grid-dkd"):
        target_kd, rest_kd = decoupled_kl(s_logits, t_logits, labels, temperature)
        kd = target_kd + rest_kd
        stats.update(kd_target=target_kd.detach(), kd_nontarget=rest_kd.detach())
    else:
        kd = temperature**2 * F.kl_div(
            F.log_softmax(s_logits / temperature, dim=1),
            F.softmax(t_logits / temperature, dim=1),
            reduction="batchmean",
        )
    loss = 0.5 * kd
    stats["kd"] = kd.detach()
    if mode in FEATURE_DISTILLATION:
        source = student["patches"].float()
        target = teacher["patches"].detach().float()
        if mode in ("pooled-grid", "pooled-grid-dkd"):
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
