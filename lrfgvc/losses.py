"""Auxiliary objectives. The classification head is always trained on all samples."""

import torch
from torch.nn import functional as F

from .config import FEATURE_DISTILLATION


def overlap(attention, k):
    """Penalize the weaker response only on pairwise shared top-k patches."""
    a = attention.float()
    mask = torch.zeros_like(a, dtype=torch.bool)
    mask.scatter_(-1, a.topk(k, dim=-1).indices, True)
    i, j = torch.triu_indices(a.shape[1], a.shape[1], offset=1, device=a.device)
    common = mask[:, i] & mask[:, j]
    numerator = (torch.minimum(a[:, i], a[:, j]) * common).sum(-1)
    return (numerator / (1 + common.sum(-1))).mean()


@torch.no_grad()
def support(out, target, mode):
    """Same negative class in both views. Returns nonnegative detached weights."""
    u, v = out["logits"].float().chunk(2)
    k = out["parts"].size(1)
    if mode == "uniform":
        return u.new_full((len(u), k), 1 / k)
    scores = (u + v) * 0.5
    neg = scores.scatter(1, target[:, None], float("-inf")).argmax(-1)

    def margin(t):
        return (
            t.gather(-1, target[:, None, None].expand(-1, t.size(1), 1))
            - t.gather(-1, neg[:, None, None].expand(-1, t.size(1), 1))
        ).squeeze(-1)

    a, b = out["removed"].float().chunk(2)
    du, dv = margin(u[:, None]) - margin(a), margin(v[:, None]) - margin(b)
    if mode == "reference":
        w = dv.relu()
    elif mode in ("stable", "permuted"):
        w = torch.minimum(du, dv).relu()
        if mode == "permuted":
            # Preserve the distribution and valid-sample mask, break the slot match.
            w = w.roll(1, 1)
    else:
        raise ValueError(mode)
    return w / w.sum(1, keepdim=True).clamp_min(1e-8)


def objective(model, x, y, second, cfg, teacher=None):
    mode = cfg.alignment
    if teacher is None:
        pair = second is not None
        if mode != "off" and not pair:
            raise ValueError("Alignment needs two views")
        images = torch.cat((x, second)) if pair else x
        labels = y.repeat(2) if pair else y
        out = model(images, details=True, intervene=mode in ("stable", "reference", "permuted"))
    else:
        if second is None:
            raise ValueError("Distillation requires a teacher view")
        regions = cfg.distill in FEATURE_DISTILLATION
        with torch.no_grad():
            targets = teacher(second, details=True, regions=regions)
        labels = y
        out = model(x, details=True, regions=regions)
    logits = out["logits"].float()
    loss = F.cross_entropy(logits, labels)
    stats = {"ce": loss.detach(), "top1": (logits[: len(y)].argmax(1) == y).float().mean() * 100}
    if cfg.arch == "transfg":
        from .transfg.modeling import con_loss

        contrast = con_loss(out["features"], labels)
        loss = loss + contrast
        stats["contrast"] = contrast.detach()
    if cfg.aux:
        local = out["local"].float()
        aux = F.cross_entropy(local.flatten(0, 1), labels.repeat_interleave(local.size(1)))
        loss = loss + cfg.aux * aux
        stats["aux"] = aux.detach()
    if cfg.diversity:
        div = overlap(out["attention"], cfg.topk)
        loss = loss + cfg.diversity * div
        stats["overlap"] = div.detach()
    if mode == "logits":
        lo, hi = logits.chunk(2)
        align = (
            F.kl_div(
                F.log_softmax(lo / 2, dim=1),
                F.softmax(hi.detach() / 2, dim=1),
                reduction="batchmean",
            )
            * 4
        )
    elif mode != "off":
        w = support(out, y, mode)
        lo, hi = out["parts"].float().chunk(2)
        delta = 1 - F.cosine_similarity(lo, hi.detach(), dim=-1)
        # Inactive rows add no guidance. Average over the same full batch in every ablation.
        align = (w * delta).sum(1).mean()
        stats["coverage"] = (w.sum(-1) > 0).float().mean()
    if mode != "off":
        stats["align"] = align.detach()
        loss = loss + cfg.align_weight * align
    if teacher is not None:
        from .transfg.distill import distillation

        kd_loss, kd_stats = distillation(out, targets, y, cfg.distill)
        stats.update(kd_stats)
        loss = loss + kd_loss
    stats["loss"] = loss.detach()
    return loss, stats
