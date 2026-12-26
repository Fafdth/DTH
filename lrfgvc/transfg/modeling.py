"""DTH interfaces for the model in TransFG/models/modeling.py (MIT license)."""

import torch

from TransFG.models import modeling as source


class Part_Attention(source.Part_Attention):
    """Legacy standalone DTH selector with its original precision setting."""

    def __init__(self):
        super().__init__(fp32_rollout=True)


class VisionTransformer(source.VisionTransformer):
    @property
    def head(self):
        return self.part_head

    def forward(self, x, *, details=False, intervene=False, regions=False):
        if intervene:
            raise ValueError("DTH query removal is not defined for TransFG")
        if regions:
            logits, features, patches, indices = super().forward(x, return_regions=True)
            return dict(logits=logits, features=features, patches=patches, indices=indices)
        if details:
            logits, features = super().forward(x, return_features=True)
            return {"features": features, "logits": logits}
        return super().forward(x)


def con_loss(features, labels):
    with torch.autocast(device_type=features.device.type, enabled=False):
        return source.con_loss(features.float(), labels)
