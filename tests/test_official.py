import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from lrfgvc.config import Config
from lrfgvc.data import COUNTS, fingerprint, records
from lrfgvc.engine import dataset, write_json
from tools.rp281_layout import inspect_layout, listed_manifest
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

    def test_rp_lists_resolve_val_and_reject_ambiguity_and_leakage(self):
        with TemporaryDirectory() as tmp, patch.dict(COUNTS, rp281=(1, 1, 1)):
            root = Path(tmp) / "RP_281"
            out = Path(tmp) / "out"
            out.mkdir()
            lists = root / "datalist"
            lists.mkdir(parents=True)
            for d in ("train", "val"):
                folder = root / d / "retail item"
                folder.mkdir(parents=True)
                (folder / "a.jpg").touch()
            train, test = (lists / f"{s}_list.txt" for s in ("train", "test"))
            train.write_text("./train/retail item/a.jpg 12\n")
            test.write_text("test/retail item/a.jpg 12\n")
            result = listed_manifest(root, out)
            self.assertEqual(result["status"], "checked")
            rows, labels = records(root, "rp281", out / result["candidate"])
            self.assertEqual(labels, ["12"])
            self.assertEqual(rows[-1], ("val/retail item/a.jpg", 0, "test"))
            self.assertFalse((root / "rp281.csv").exists())
            test.write_text("train/retail item/a.jpg 12")
            self.assertIn("conflicting split", listed_manifest(root, out)["reason"])
            train.write_text("retail item/a.jpg")
            test.write_text("a.jpg")
            self.assertEqual(listed_manifest(root, out)["label_source"], "class directory")
            (root / "val" / "other").mkdir()
            (root / "val" / "other" / "a.jpg").touch()
            self.assertIn("2 matching files", listed_manifest(root, out)["reason"])

    def test_rp112_is_a_training_view_and_test_stays_native_56(self):
        args = SimpleNamespace(root=".")
        teacher = Config(dataset="rp281", low=56, arch="transfg", teacher_train_low=112).validate()
        student = Config(
            dataset="rp281", low=56, arch="transfg", second=112, distill="dkd"
        ).validate()
        self.assertEqual(dataset(args, teacher, [], training=True).low, 112)
        train = dataset(args, student, [], training=True)
        self.assertEqual((train.low, train.second, train.native), (56, 112, False))
        for cfg in (teacher, student):
            test = dataset(args, cfg, [], official_test=True)
            self.assertEqual((test.low, test.second, test.native), (56, 0, True))
        with self.assertRaises(ValueError):
            Config(dataset="rp281", arch="transfg", low=112).validate()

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
