import random
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

from lrfgvc.config import Config
from lrfgvc.data import COUNTS, crop, fingerprint, low_view, records
from lrfgvc.engine import dataset, write_json
from tools.rp281_layout import inspect_layout, listed_manifest
from tools.rp281_views import (
    RP_VIEWS,
    crop_geometry,
    full_frame_summary,
    prior_crop_runs,
    prior_teacher_controls,
)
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

    def test_rp_semicolon_lists_preserve_paths_and_class_ids(self):
        with TemporaryDirectory() as tmp, patch.dict(COUNTS, rp281=(2, 2, 2)):
            root = Path(tmp) / "RP_281"
            lists = root / "datalist"
            lists.mkdir(parents=True)
            for split, directory in (("train", "train"), ("test", "val")):
                annotation = lists / f"{split}_list.txt"
                annotation.write_text("brand A/photo.jpg;9\nbrand;B/photo.jpg ; 0\n")
                for folder in ("brand A", "brand;B"):
                    path = root / directory / folder / "photo.jpg"
                    path.parent.mkdir(parents=True)
                    path.touch()
            out = Path(tmp)
            result = listed_manifest(root, out)
            self.assertEqual(result["status"], "checked", result)
            self.assertEqual(result["label_source"], "list")
            rows, labels = records(root, "rp281", out / result["candidate"])
            self.assertEqual(labels, ["0", "9"])
            for split, directory in (("train", "train"), ("test", "val")):
                self.assertIn((f"{directory}/brand A/photo.jpg", 1, split), rows)
                self.assertIn((f"{directory}/brand;B/photo.jpg", 0, split), rows)
            (lists / "test_list.txt").write_text("brand A/photo.jpg;9;0\n")
            self.assertIn("test_list.txt:1", listed_manifest(root, out)["reason"])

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

    def test_teacher_at_112_requires_holdout_and_keeps_student_and_test_at_56(self):
        args = SimpleNamespace(root=".")
        settings = dict(
            dataset="rp281", arch="transfg", low=56, teacher_train_low=112, val_full_frame=True
        )
        legacy = Config(**settings).validate()
        cfg = Config(**settings, validate_at_teacher_resolution=True).validate()
        self.assertEqual(dataset(args, legacy, []).low, 56)
        self.assertEqual((dataset(args, cfg, []).low, dataset(args, cfg, []).native), (112, True))
        self.assertEqual(dataset(args, cfg, [], official_test=True).low, 56)
        with self.assertRaises(ValueError):
            Config(**settings, validate_at_teacher_resolution=True, val_fraction=0).validate()
        with self.assertRaises(ValueError):
            Config(validate_at_teacher_resolution=True).validate()

    def test_final_validation_checks_epoch_and_held_out_train_image_identities(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / "val"
            dest.mkdir()
            args = SimpleNamespace(device="cpu", workers=0)
            config = vars(Config())
            data = {
                "labels": ["x", "y"],
                "val": 2,
                "val_sha256": fingerprint([("a", 0, "train"), ("b", 1, "train")]),
            }
            expected = {"config": config, "data": data, "source": "fixture"}
            report = {
                **expected,
                "metrics": {"n": 2, "top1": 50.0, "top5": 100.0},
                "epoch": config["epochs"],
                "split": "val",
            }
            np.savez(
                dest / "predictions.npz", paths=["a", "b"], labels=[0, 1], top5=[[0, 1], [0, 1]]
            )
            write_json(dest / "evaluation.json", {**report, "epoch": 7})
            with self.assertRaises(ValueError):
                run_job(args, root, root, [], expected, final_validation=True)
            write_json(dest / "evaluation.json", report)
            self.assertEqual(run_job(args, root, root, [], expected, final_validation=True), report)
            np.savez(
                dest / "predictions.npz", paths=["a", "c"], labels=[0, 1], top5=[[0, 1], [0, 1]]
            )
            with self.assertRaises(ValueError):
                run_job(args, root, root, [], expected, final_validation=True)

    def test_rp_confirmation_reuse_requires_teacher_checkpoint_for_distilled_arms(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for label in ("teacher-112-test56", "student-56-s1-peak", "student-56-s1-logits"):
                dest = root / label / "test"
                dest.mkdir(parents=True)
                for name in ("evaluation.json", "predictions.npz"):
                    (dest / name).touch()
            self.assertEqual(set(prior_crop_runs(root, (1,))), {(1, "peak")})
            train = root / "teacher-112-test56" / "train"
            train.mkdir()
            (train / "last.pt").touch()
            self.assertEqual(
                set(prior_crop_runs(root, (1,))), {(1, "teacher"), (1, "peak"), (1, "logits")}
            )

    def test_rp_teacher_controls_find_original_teacher_and_its_full_frame_students(self):
        with TemporaryDirectory() as tmp:
            round13 = Path(tmp) / "transfg-round13"
            students = round13 / "rp281"
            original = Path(tmp) / "transfg-round11" / "rp281"
            teacher = original / "teacher-112-test56"
            for run in [
                teacher,
                students / "student-56-s1-full-fixed",
                students / "student-56-s1-full-logits",
                students / "student-56-s1-full-dkd",
            ]:
                (run / "test").mkdir(parents=True)
                for file in ("evaluation.json", "predictions.npz"):
                    (run / "test" / file).touch()
            expected = {(1, "full-fixed"): students}
            self.assertEqual(prior_teacher_controls(round13, (1, 2)), expected)
            (teacher / "train").mkdir()
            (teacher / "train" / "last.pt").touch()
            expected.update({(1, "teacher"): original, (1, "full-logits"): students})
            self.assertEqual(prior_teacher_controls(round13, (1, 2)), expected)

    def test_rp_full_frame_means_require_complete_same_seed_pairs(self):
        rows = [
            {"mode": mode, "seed": seed, "top1": score, "status": "completed"}
            for mode, results in (("peak", (90, 92, 94)), ("full-peak", (91, 92, 99)))
            for seed, score in enumerate(results, 1)
        ]
        seeds = (1, 2, 3)
        self.assertIn(
            "| peak | 92.00% | 94.00% | +1.00 | +0.00 | +5.00 | +2.00 |",
            full_frame_summary(rows, seeds),
        )
        rows[-1]["status"] = "failed"
        self.assertTrue(
            any(line.startswith("| peak | incomplete") for line in full_frame_summary(rows, seeds))
        )

    def test_rp_development_views_share_validation_and_flip_draw(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            image = Image.fromarray(
                np.random.default_rng(9).integers(0, 256, (96, 320, 3), dtype=np.uint8)
            )
            image.save(root / "item.png")
            rows = [("item.png", 0, "train")]
            args = SimpleNamespace(root=root)
            expected = low_view(image, 56, 224)
            views = {}
            for name, (full, flip) in RP_VIEWS.items():
                cfg = Config(
                    dataset="rp281",
                    low=56,
                    train_full_frame=full,
                    train_flip=flip,
                    val_full_frame=True,
                )
                views[name] = dataset(args, cfg, rows, training=True)
                torch.testing.assert_close(dataset(args, cfg, rows)[0][0], expected)
            flipped_epochs = set()
            for epoch in range(8):
                for view in views.values():
                    view.epoch = epoch
                output = {k: view[0][0] for k, view in views.items()}
                torch.testing.assert_close(output["full-upright"], expected)
                rng = random.Random(f"1/{epoch}/item.png")
                legacy = low_view(crop(image, 224, 256, True, rng), 56, 224)
                torch.testing.assert_close(output["crop-flip"], legacy)
                self.assertFalse(torch.equal(output["crop-upright"], expected))
                flipped = not torch.equal(output["full-flip"], expected)
                flipped_epochs.add(flipped)
                for mode in ("crop", "full"):
                    upright = output[mode + "-upright"]
                    torch.testing.assert_close(
                        output[mode + "-flip"],
                        upright.flip(-1) if flipped else upright,
                        rtol=0,
                        atol=0.008,
                    )
            self.assertEqual(flipped_epochs, {True, False})
            info = crop_geometry(root, rows, 256, 224)
            self.assertEqual((info["images"], info["images_retaining_below_half"]), (1, 1))
            with self.assertRaises(ValueError):
                crop_geometry(root, [("missing.png", 0, "test")], 256, 224)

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
