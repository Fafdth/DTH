"""TransFG ViT-B/16, adapted from TACJu/TransFG models/configs.py (see LICENSE)."""

from types import SimpleNamespace

from .modeling import VisionTransformer


def build(classes, size, stride, tiny=False, part_pool="peak"):
    # The small model is for tests only. Use the upstream B/16 defaults otherwise.
    dim, depth, heads = (48, 3, 3) if tiny else (768, 12, 12)
    cfg = SimpleNamespace(
        patches={"size": (16, 16)},
        split="overlap" if stride < 16 else "non-overlap",
        slide_step=stride,
        classifier="token",
        fp32_rollout=True,
        part_pool=part_pool,
        hidden_size=dim,
        transformer={
            "mlp_dim": dim * 4,
            "num_heads": heads,
            "num_layers": depth,
            "attention_dropout_rate": 0.0,
            "dropout_rate": 0.1,
        },
    )
    return VisionTransformer(cfg, img_size=size, num_classes=classes)
