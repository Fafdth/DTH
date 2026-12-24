"""Test the part-weighting hypothesis on a third crop-aligned sampling grid."""

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from lrfgvc.config import Config
from lrfgvc.data import LowImages, low_view
from lrfgvc.engine import prepare, write_json
from lrfgvc.losses import support


class ThreeViews(LowImages):
    def __getitem__(self, index):
        from PIL import Image

        from lrfgvc.data import crop

        path, y, _ = self.rows[index]
        with Image.open(self.root / path) as f:
            img = crop(f.convert("RGB"), self.size, self.short, False, None)
        return torch.stack(
            [
                low_view(img, self.low, self.size, s, self.method, reflect=True)
                for s in ((0, 0), (0.25, 0), (0, 0.25))
            ]
        ), y


@torch.inference_mode()
def diagnose(model, loader, device):
    """Use only views 0,1 to choose class and parts. View 2 measures transfer."""
    model.eval()
    total = active = changed = 0
    sums = {name: 0.0 for name in ("uniform", "stable", "permuted", "peak_attention")}
    for views, y in loader:
        y = y.to(device)
        a, b, c = views.to(device).unbind(1)
        pair = model(torch.cat([a, b]), details=True, intervene=True)
        q = model(c, details=True, intervene=True)
        w = support(pair, y, "stable")
        valid = w.sum(1) > 0
        u, v = pair["logits"].float().chunk(2)
        neg = ((u + v) / 2).scatter(1, y[:, None], float("-inf")).argmax(1)
        logits = q["logits"].float()
        margin = logits.gather(1, y[:, None]) - logits.gather(1, neg[:, None])
        minus = q["removed"].float()

        def gather(lab):
            return minus.gather(2, lab[:, None, None].expand(-1, w.size(1), 1)).squeeze(2)

        delta = margin - (gather(y) - gather(neg))
        peak = pair["attention"][: len(y)].amax(-1).argmax(1)
        for name, val in [
            ("uniform", delta.mean(1)),
            ("stable", (w * delta).sum(1)),
            ("permuted", (w.roll(1, 1) * delta).sum(1)),
            ("peak_attention", delta.gather(1, peak[:, None]).flatten()),
        ]:
            sums[name] += float(val[valid].sum())
        active += int(valid.sum())
        total += len(y)
        changed += int((u.argmax(1) != v.argmax(1)).sum())
    if not total:
        raise ValueError("Use a development checkpoint with validation data")
    return dict(
        n=total,
        valid=active,
        coverage=active / total,
        flip_rate=changed / total,
        third_view_margin_drop={k: v / active if active else None for k, v in sums.items()},
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--manifest")
    p.add_argument("--custom", action="store_true")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    ck = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    cfg = Config(**ck["config"]).validate()
    _, val, _, info = prepare(args, cfg)
    if not cfg.parts or not val or info != ck["data"]:
        raise ValueError("Requires a local model and its original validation split")
    model = cfg.build(len(info["labels"]))
    model.load_state_dict(ck["model"])
    model.to(args.device)
    ds = ThreeViews(args.root, val, cfg.size, cfg.short, cfg.low, method=cfg.method)
    result = diagnose(model, DataLoader(ds, batch_size=max(1, cfg.batch // 2)), args.device)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, dict(**result, config=ck["config"], epoch=ck["epoch"], split="val"))
    print(result)


if __name__ == "__main__":
    main()
