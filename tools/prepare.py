"""Download and verify public research assets locally, without bundling any dataset."""

import argparse
import hashlib
import tarfile
import tempfile
import urllib.request
from pathlib import Path

FILES = {
    "vit": (
        "https://storage.googleapis.com/vit_models/imagenet21k/ViT-B_16.npz",
        "ViT-B_16.npz",
        "sha256",
        "ac7478131e1b77e5c2f0225849730bd19ee89cfffe600c2dfd2272b34a50a43d",
    ),
    "cub": (
        "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1",
        "CUB_200_2011.tgz",
        "md5",
        "97eceeb196236b17998738112f37df78",
    ),
}


def prepare(root, asset):
    url, name, algorithm, digest = FILES[asset]
    root.mkdir(parents=True, exist_ok=True)
    path = root / name
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        downloaded = Path(tmp) / name
        if not path.exists():
            print(f"Fetching {name}", flush=True)
            urllib.request.urlretrieve(url, downloaded)
        source = path if path.exists() else downloaded
        with source.open("rb") as f:
            if hashlib.file_digest(f, algorithm).hexdigest() != digest:
                raise ValueError(f"{source}: checksum mismatch")
        if source == downloaded:
            downloaded.rename(path)
        print(f"Verified {path}")
        if asset == "cub" and not (root / "CUB_200_2011").exists():
            if not hasattr(tarfile, "data_filter"):
                raise RuntimeError("Install Python 3.11.4+ or 3.12 for safe extraction")
            with tarfile.open(path) as tar:
                tar.extractall(tmp, filter="data")
            (Path(tmp) / "CUB_200_2011").rename(root / "CUB_200_2011")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default=Path("assets"), type=Path)
    p.add_argument("assets", nargs="+", choices=list(FILES))
    args = p.parse_args()
    for asset in args.assets:
        prepare(args.dir, asset)
