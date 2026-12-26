import argparse

import torch

from .engine import execute


def main():
    parser = argparse.ArgumentParser(description="Low-resolution fine-grained classification")
    actions = parser.add_subparsers(dest="command", required=True)
    for name in ("check", "train", "eval", "smoke"):
        p = actions.add_parser(name)
        p.add_argument("--root", required=True, help="Dataset root")
        p.add_argument("--manifest", help="Optional CSV columns: path,label,split")
        p.add_argument(
            "--custom",
            action="store_true",
            help="Nonstandard counts. Excludes benchmark reporting.",
        )
        p.add_argument("--workers", type=int, default=0)
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        if name != "check":
            p.add_argument("--out", required=True)
        if name == "eval":
            p.add_argument("--checkpoint", required=True)
            p.add_argument("--save-parts", action="store_true", help="Save TransFG patch indices")
            p.add_argument("--split", choices=["val", "test"], default="val")
        else:
            p.add_argument("--config", default="configs/vit.yaml")
            p.add_argument("--weights", default="assets/ViT-B_16.npz")
            p.add_argument("--set", nargs="+", default=[], metavar="KEY=VALUE")
        if name in ("train", "smoke"):
            p.add_argument("--teacher", help="Frozen TransFG teacher checkpoint for distillation")
        if name == "train":
            p.add_argument(
                "--resume", action="store_true", help="Resume last.pt with its stored config"
            )
    args = parser.parse_args()
    if getattr(args, "resume", False) and args.set:
        parser.error("Resume restores the original config and cannot take --set")
    execute(args)


if __name__ == "__main__":
    main()
