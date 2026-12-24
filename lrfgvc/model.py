"""ViT in plain PyTorch, plus optional learned parts and final-block interventions."""

from math import isqrt
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1 = nn.LayerNorm(dim, eps=1e-6)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim))

    def forward(self, x, parts=0):
        b, n, d = x.shape
        q, k, v = (
            self.qkv(self.norm1(x))
            .view(b, n, 3, self.heads, d // self.heads)
            .permute(2, 0, 3, 1, 4)
        )
        prob = None
        if parts:
            # Recompute only the handful of query-to-patch rows, in fp32.
            with torch.autocast(device_type=x.device.type, enabled=False):
                score = q[:, :, 1 : 1 + parts].float() @ k[:, :, 1 + parts :].float().transpose(
                    -1, -2
                )
                prob = (score * q.shape[-1] ** -0.5).softmax(-1).mean(1)
        z = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, d)
        x = x + self.proj(z)
        return x + self.mlp(self.norm2(x)), prob


class VisionTransformer(nn.Module):
    def __init__(
        self,
        classes,
        size=224,
        patch=16,
        dim=768,
        depth=12,
        heads=12,
        parts=0,
        refine=False,
        middle=6,
    ):
        super().__init__()
        if size % patch or dim % heads or depth < 2 or not (1 <= middle < depth):
            raise ValueError("Invalid patch, head or middle layer configuration")
        if parts < 0 or parts == 1 or (refine and not parts):
            raise ValueError("Use zero or at least two parts. Refinement requires parts.")
        self.grid = size // patch
        self.parts, self.middle = parts, middle
        self.patch = nn.Conv2d(3, dim, patch, stride=patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.empty(1, self.grid**2 + 1, dim))
        nn.init.normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.head = nn.Linear(dim, classes)
        if parts:
            self.queries = nn.Parameter(torch.empty(1, parts, dim))
            nn.init.normal_(self.queries, std=0.02)
            # A channel-wise residual gate per slot. Each slot is processed separately.
            if refine:
                self.gate = nn.Sequential(
                    nn.LayerNorm(dim),
                    nn.Linear(dim, dim // 4),
                    nn.GELU(),
                    nn.Linear(dim // 4, dim),
                    nn.Tanh(),
                )
                nn.init.zeros_(self.gate[-2].weight)
                nn.init.zeros_(self.gate[-2].bias)
            self.local_head = nn.Linear(dim, classes)

    def encode(self, x, attention=False):
        p = self.patch(x).flatten(2).transpose(1, 2)
        t = torch.cat((self.cls.expand(len(x), -1, -1), p), 1) + self.pos
        if self.parts:
            t = torch.cat((t[:, :1], self.queries.expand(len(x), -1, -1), t[:, 1:]), 1)
        maps = None
        for index, block in enumerate(self.blocks[:-1], 1):
            t, row = block(t, self.parts if attention and index == self.middle else 0)
            if row is not None:
                maps = row
        if self.parts:
            parts = t[:, 1 : 1 + self.parts]
            if hasattr(self, "gate"):
                parts = parts * (1 + self.gate(parts))
            t = torch.cat((t[:, :1], parts), 1)
        return t, maps

    def finish(self, tokens):
        return self.norm(self.blocks[-1](tokens)[0])

    @torch.no_grad()
    def removed(self, tokens):
        """Remove one distinct slot at a time. No second backbone pass."""
        b, n, d = tokens.shape
        if not self.parts or n != self.parts + 1:
            raise ValueError("Interventions require a local model")
        ids = torch.arange(n, device=tokens.device)
        keep = ids.expand(n - 1, n)[ids[None, :] != ids[1:, None]].view(n - 1, n - 1)
        shorter = tokens[:, keep].reshape(b * (n - 1), n - 1, d)
        return self.head(self.finish(shorter)[:, 0]).view(b, n - 1, -1)

    def forward(self, x, *, details=False, intervene=False):
        tokens, maps = self.encode(x, details)
        z = self.finish(tokens)
        logits = self.head(z[:, 0])
        if not details:
            return logits
        out = dict(logits=logits, features=z[:, 0])
        if self.parts:
            out.update(attention=maps, parts=z[:, 1:], local=self.local_head(z[:, 1:]))
        if intervene:
            out["removed"] = self.removed(tokens)
        return out


@torch.no_grad()
def load_google(model, path):
    """Load Google's original ViT ImageNet-21K npz. Never import its label head."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Pretraining archive missing: {path}")

    def put(dst, arr):
        if tuple(dst.shape) != arr.shape:
            raise ValueError(f"ViT weight shape mismatch: {dst.shape} vs {arr.shape}")
        dst.copy_(torch.from_numpy(np.ascontiguousarray(arr)))

    with np.load(path, allow_pickle=False) as a:
        n_blocks = sum(k.endswith("/LayerNorm_0/scale") for k in a.files)
        if n_blocks != len(model.blocks):
            raise ValueError("Pretrained model depth differs from configuration")
        put(model.patch.weight, a["embedding/kernel"].transpose(3, 2, 0, 1))
        put(model.patch.bias, a["embedding/bias"])
        put(model.cls, a["cls"])
        pos = a["Transformer/posembed_input/pos_embedding"]
        d = model.cls.shape[-1]
        old = isqrt(pos.shape[1] - 1)
        if old != model.grid:
            patch_pos = torch.from_numpy(pos[:, 1:]).reshape(1, old, old, d).permute(0, 3, 1, 2)
            patch_pos = F.interpolate(
                patch_pos, (model.grid, model.grid), mode="bicubic", align_corners=False
            )
            pos = np.concatenate((pos[:, :1], patch_pos.flatten(2).transpose(1, 2).numpy()), 1)
        put(model.pos, pos)

        def affine(layer, prefix, norm=False):
            key = "scale" if norm else "kernel"
            w = a[prefix + "/" + key]
            put(layer.weight, w if norm else w.T)
            put(layer.bias, a[prefix + "/bias"])

        affine(model.norm, "Transformer/encoder_norm", True)
        for i, block in enumerate(model.blocks):
            pre = f"Transformer/encoderblock_{i}/"
            affine(block.norm1, pre + "LayerNorm_0", True)
            affine(block.norm2, pre + "LayerNorm_2", True)
            affine(block.mlp[0], pre + "MlpBlock_3/Dense_0")
            affine(block.mlp[2], pre + "MlpBlock_3/Dense_1")
            attn = pre + "MultiHeadDotProductAttention_1/"
            qkv = [attn + key + "/" for key in ("query", "key", "value")]
            put(block.qkv.weight, np.concatenate([a[k + "kernel"].reshape(d, d).T for k in qkv]))
            put(block.qkv.bias, np.concatenate([a[k + "bias"].reshape(d) for k in qkv]))
            put(block.proj.weight, a[attn + "out/kernel"].reshape(d, d).T)
            put(block.proj.bias, a[attn + "out/bias"])
