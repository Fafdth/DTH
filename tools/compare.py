"""Compare full-train final checkpoints with protocol-matched published numbers."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from lrfgvc.data import COUNTS

REFERENCES = Path(__file__).resolve().parents[1] / "references" / "reported.csv"


def compare(reports):
    if not reports:
        raise ValueError("Missing results")
    seeds, values = set(), []
    signature = None
    for r in reports:
        # Reports created before TransFG used the DTH model and a fixed stride of 16.
        c = {
            "arch": "dth",
            "patch_stride": 16,
            "part_pool": "peak",
            "distill": "off",
            "teacher_train_low": 0,
            "validate_at_teacher_resolution": False,
            "train_full_frame": False,
            "train_flip": True,
            "val_full_frame": False,
            **r["config"],
        }
        dataset = c["dataset"]
        if (
            r["split"] != "test"
            or c["val_fraction"] != 0
            or r["epoch"] != c["epochs"]
            or c["teacher_train_low"]
            or c["tiny"]
            or r["data"]["custom"]
            or r["metrics"]["n"] != COUNTS[dataset][2]
            or c["method"] != "bilinear"
        ):
            raise ValueError(
                "Compare only complete benchmark runs: standard counts, bilinear, final epoch, full training, test split."
            )
        key = (
            {k: v for k, v in c.items() if k != "seed"},
            r["data"]["sha256"],
            r["source"],
            r.get("teacher"),
            r["env"]["pillow"],
            r["env"]["torch"],
            r.get("training_env", r["env"])["torch"],
            r.get("training_env", r["env"])["pillow"],
        )
        if signature and key != signature:
            raise ValueError(
                "Do not pool different configs, splits, pretraining, or library versions"
            )
        signature = key
        if c["seed"] in seeds:
            raise ValueError("Duplicated seed")
        seeds.add(c["seed"])
        values.append(r["metrics"]["top1"])
    with REFERENCES.open() as f:
        refs = [
            row
            for row in csv.DictReader(f)
            if row[dataset] and int(row["low"]) == c["low"] and int(row["input"]) == c["size"]
        ]
    if not refs:
        raise ValueError("No matching protocol in the papers")
    avg = mean(values)
    distill_line = f"蒸馏 {c['distill']}"
    if c["train_full_frame"]:
        flip = "随机水平翻转" if c["train_flip"] else "保留原始朝向"
        distill_line += f"　训练整图缩放，{flip}"
    lines = [
        f"# {dataset} · {c['low']} → {c['size']}",
        "",
        f"模型 {c['arch']}　图块步长 {c['patch_stride']}　部件聚合 {c['part_pool']}",
        distill_line,
        f"本地 Top-1 均值 {avg:.2f}%　样本标准差 "
        + (f"{stdev(values):.2f}" if len(values) > 1 else "未估计（单次）"),
        f"种子 {sorted(seeds)}　预训练 {r['source']}　训练第二视图 {c['second']}，偏移 {c['shift']}",
        "",
        "以下为论文报告值。只匹配数据集和输入分辨率，训练监督与预处理仍可能有差异。",
        "",
        "| 方法 | 骨干 | 原文 Top-1 (%) | 本地减原文（百分点） | 来源 |",
        "|---|---|---:|---:|---|",
    ]
    for row in refs:
        lines.append(
            f"| {row['method']} | {row['backbone']} | {row[dataset]} | {avg - float(row[dataset]):+.2f} | {row['sources']} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("evaluations", nargs="+", type=Path)
    print(compare([json.loads(path.read_text()) for path in p.parse_args().evaluations]))
