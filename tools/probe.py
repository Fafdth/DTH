"""Fast CPU diagnostic. Uses no official test images, never used in paper comparisons."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from lrfgvc.data import LowImages, fingerprint, partition, records
from lrfgvc.model import VisionTransformer, load_google


def take(rows, count):
    n = Counter()
    subset = []
    for r in rows:
        if n[r[1]] < count:
            subset.append(r)
            n[r[1]] += 1
    if min(n.values()) < count:
        raise ValueError("Not enough training images")
    return subset


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--out", default="runs/probe.json")
    p.add_argument("--low", type=int, default=28)
    p.add_argument("--support", type=int, default=2)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.manual_seed(123)
    records_all, classes = records(args.root, "cub")
    train, val, _ = partition(records_all)
    support, query = take(train, args.support), take(val, 1)
    model = VisionTransformer(len(classes))
    load_google(model, args.weights)
    model.to(args.device).eval()
    start = time.time()

    def extract(rows, phase=(0, 0)):
        ds = LowImages(args.root, rows, low=args.low, phase=phase)
        feats = []
        for i, (x, _) in enumerate(DataLoader(ds, batch_size=args.batch)):
            t, _ = model.encode(x.to(args.device))
            feats.append(model.finish(t)[:, 0].float().cpu())
            if i % 10 == 0:
                print(
                    phase,
                    len(feats) * args.batch,
                    "/",
                    len(rows),
                    round(time.time() - start, 1),
                    flush=True,
                )
        return torch.cat(feats)

    s = extract(support)
    center = s.mean(0)
    proto = F.normalize(F.normalize(s - center).reshape(len(classes), args.support, -1).mean(1))
    pred = []
    result = dict(
        protocol="CUB train-only prototype diagnostic, not full fine-tuning",
        low=args.low,
        support=len(support),
        validation=len(query),
        seed_split=243,
        classes=len(classes),
        model="frozen ViT-B/16 ImageNet-21K",
        support_ids=fingerprint(support),
        query_ids=fingerprint(query),
    )
    labels = torch.tensor([r[1] for r in query])
    for name, phase in [("base", (0, 0)), ("shift_x_0.25", (0.25, 0))]:
        scores = F.normalize(extract(query, phase) - center) @ proto.T
        pred.append(scores.argmax(1))
        result[name] = {
            "correct": int((pred[-1] == labels).sum()),
            "top5_correct": int((scores.topk(5).indices == labels[:, None]).any(1).sum()),
        }
    result.update(
        prediction_changes=int((pred[0] != pred[1]).sum()),
        correct_to_wrong=int(((pred[0] == labels) & (pred[1] != labels)).sum()),
        wrong_to_correct=int(((pred[1] == labels) & (pred[0] != labels)).sum()),
    )
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(result)


if __name__ == "__main__":
    main()
