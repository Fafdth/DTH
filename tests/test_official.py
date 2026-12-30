import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lrfgvc.config import Config
from lrfgvc.data import COUNTS, fingerprint, records
from lrfgvc.engine import write_json
from tools.rp281_layout import inspect_layout
from tools.transfg_round2 import run_job


class OfficialBatch(unittest.TestCase):
    def test_existing_test_report_must_cover_final_epoch_and_whole_split(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "test"
            dest.mkdir()
            np.savez(
                dest / "predictions.npz", paths=["a", "b"], labels=[0, 1], top5=[[0, 1], [0, 1]]
            )
            cfg = vars(Config(val_fraction=0.0))
            data = {
                "test": 2,
                "test_sha256": fingerprint([("a", 0, "test"), ("b", 1, "test")]),
                "labels": ["x", "y"],
            }
            expected = {"config": cfg, "data": data, "source": "fixture"}
            metrics = {"n": 2, "top1": 50.0, "top5": 100.0}
            report = {**expected, "metrics": metrics, "epoch": cfg["epochs"], "split": "test"}
            args = SimpleNamespace(device="cpu", workers=0)
            for change in (
                {"epoch": 1},
                {"metrics": {"n": 40}},
                {"metrics": dict(metrics, top1=0.0)},
                {"split": "val"},
            ):
                write_json(dest / "evaluation.json", {**report, **change})
                with self.assertRaises(ValueError):
                    run_job(args, root, root, [], expected)
            write_json(dest / "evaluation.json", report)
            self.assertEqual(run_job(args, root, root, [], expected), report)

    def test_rp_layout_preserves_explicit_split_and_requires_provenance(self):
        with TemporaryDirectory() as tmp, patch.dict(COUNTS, rp281=(1, 2, 1)):
            root = Path(tmp) / "data"
            out = Path(tmp) / "out"
            out.mkdir()
            for split, names in (("train", ("a", "b")), ("test", ("c",))):
                folder = root / "source" / split / "17"
                folder.mkdir(parents=True)
                for stem in names:
                    (folder / f"{stem}.jpg").touch()
            pending = {"status": "pending", "reason": "missing manifest"}
            report = inspect_layout(root, out, pending)
            self.assertEqual(report["status"], "candidate_needs_provenance")
            rows, labels = records(root, "rp281", out / report["candidate"])
            self.assertEqual(labels, ["17"])
            self.assertEqual([name for name, _, s in rows if s == "test"], ["source/test/17/c.jpg"])
            self.assertFalse((root / "rp281.csv").exists())
            # A second explicit split pair must never be merged or chosen arbitrarily.
            for split in ("train", "test"):
                (root / split).mkdir()
            self.assertNotIn("candidate", inspect_layout(root, out, pending))
