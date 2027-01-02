from dataclasses import asdict, dataclass
from pathlib import Path

import yaml

from .data import COUNTS
from .model import VisionTransformer

FEATURE_DISTILLATION = ("parts", "shuffled", "pooled-parts", "pooled-grid", "pooled-grid-dkd")


@dataclass
class Config:
    dataset: str = "cub"
    low: int = 28
    size: int = 224
    short: int = 256
    method: str = "bilinear"
    second: int = 0
    shift: float = 0.0
    parts: int = 0
    refine: bool = False
    middle: int = 6
    topk: int = 4
    aux: float = 0.0
    diversity: float = 0.0
    alignment: str = "off"
    align_weight: float = 0.5
    epochs: int = 50
    warmup: int = 5
    batch: int = 16
    accum: int = 1
    lr: float = 0.03
    backbone_scale: float = 1.0
    momentum: float = 0.9
    weight_decay: float = 0.0001
    clip_grad: float = 1.0
    val_fraction: float = 0.10
    split_seed: int = 243
    seed: int = 1
    amp: bool = True
    tiny: bool = False
    # Defaults keep checkpoints created before the TransFG integration loadable.
    arch: str = "dth"
    patch_stride: int = 16
    part_pool: str = "peak"
    distill: str = "off"
    teacher_train_low: int = 0
    validate_at_teacher_resolution: bool = False
    train_full_frame: bool = False
    train_flip: bool = True
    val_full_frame: bool = False

    def validate(self):
        # Catch quoted numerals, typos and YAML truthy strings before launching a run.
        for key, v in asdict(self).items():
            default_type = type(getattr(Config, key))
            if type(v) is not default_type and not (default_type is float and type(v) is int):
                raise ValueError(f"{key} must be {default_type.__name__}")
        if self.dataset not in COUNTS or self.method not in ("bilinear", "bicubic"):
            raise ValueError("Unknown dataset or resampling method")
        if self.size % 16 or not 1 <= self.low <= self.size <= self.short:
            raise ValueError("Check low, size (multiple of 16), short")
        if self.dataset == "rp281" and (self.low != 56 or self.size != 224):
            raise ValueError("Use the real test protocol RP-281 56 -> 224")
        if self.teacher_train_low and (
            self.dataset != "rp281"
            or self.arch != "transfg"
            or self.teacher_train_low != 112
            or self.distill != "off"
            or self.second
        ):
            raise ValueError("teacher_train_low=112 is for the RP-281 training teacher only")
        if self.validate_at_teacher_resolution and (
            not self.teacher_train_low or not self.val_fraction
        ):
            raise ValueError(
                "Teacher-resolution validation requires a training teacher and a development holdout"
            )
        if (
            not 0 <= self.shift <= 0.5
            or not 0 <= self.second <= self.size
            or (self.shift and not self.second)
        ):
            raise ValueError("Invalid paired views")
        if self.alignment not in ("off", "uniform", "reference", "stable", "permuted", "logits"):
            raise ValueError("Unknown alignment")
        if not self.second and self.alignment != "off":
            raise ValueError("Set second for paired training")
        if (
            self.parts in (1,)
            or self.parts < 0
            or (
                not self.parts
                and (
                    self.aux
                    or self.diversity
                    or self.refine
                    or self.alignment not in ("off", "logits")
                )
            )
        ):
            raise ValueError("Part objectives need at least two parts")
        if self.arch not in ("dth", "transfg"):
            raise ValueError("Unknown architecture")
        if self.part_pool not in ("peak", "fixed", "adaptive", "attention"):
            raise ValueError("Unknown TransFG part_pool")
        if self.part_pool != "peak" and self.arch != "transfg":
            raise ValueError("Neighborhood pooling requires TransFG")
        if self.distill not in ("off", "logits", "dkd", *FEATURE_DISTILLATION):
            raise ValueError("Unknown distillation mode")
        if self.distill != "off" and (
            self.arch != "transfg" or self.second <= self.low or self.shift != 0
        ):
            raise ValueError("Use aligned TransFG views with second > low for distillation")
        if self.arch == "transfg":
            if self.parts or self.alignment != "off" or (self.second and self.distill == "off"):
                raise ValueError("TransFG uses paired training views only for distillation")
            if not 1 <= self.patch_stride <= 16:
                raise ValueError("TransFG patch_stride must be between 1 and the patch width (16)")
        elif self.patch_stride != 16:
            raise ValueError("Only TransFG supports overlapping patches")
        elif not 1 <= self.topk <= (self.size // 16) ** 2 or not 1 <= self.middle < (
            3 if self.tiny else 12
        ):
            raise ValueError("Invalid topk/middle")
        if (
            not 0 <= self.val_fraction < 1
            or min(self.batch, self.accum, self.epochs, self.lr, self.backbone_scale) <= 0
        ):
            raise ValueError("Invalid training parameters")
        if (
            not 0 <= self.warmup < self.epochs
            or min(
                self.align_weight,
                self.aux,
                self.diversity,
                self.weight_decay,
                self.clip_grad,
                self.momentum,
            )
            < 0
        ):
            raise ValueError("Invalid schedule or loss coefficients")
        return self

    def build(self, classes):
        if self.arch == "transfg":
            from .transfg import build

            return build(classes, self.size, self.patch_stride, self.tiny, self.part_pool)
        kw = dict(dim=48, depth=3, heads=3) if self.tiny else {}
        return VisionTransformer(
            classes, size=self.size, parts=self.parts, refine=self.refine, middle=self.middle, **kw
        )


def config(file, overrides):
    vals = yaml.safe_load(Path(file).read_text()) if file else {}
    for item in overrides:
        key, val = item.split("=", 1)
        vals[key] = val if key in ("alignment", "dataset", "method", "distill") else yaml.safe_load(val)
    return Config(**vals).validate()
