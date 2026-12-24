import csv
import json
import math
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from scipy.io import savemat

from lrfgvc.config import Config, config
from lrfgvc.data import COUNTS, LowImages, low_view, partition, read_cars, read_dogs, records
from lrfgvc.engine import execute, schedule
from lrfgvc.losses import objective, overlap, support
from tools.compare import REFERENCES, compare


def tiny(**options):
    return Config(
        tiny=True,
        size=32,
        short=40,
        low=16,
        parts=3,
        middle=1,
        topk=2,
        refine=True,
        second=24,
        shift=0.25,
        aux=0.5,
        diversity=1.0,
        **options,
    ).validate()


class Network(unittest.TestCase):
    def test_intervention(self):
        model = tiny().build(5)
        x = torch.rand(2, 3, 32, 32)
        tokens, _ = model.encode(x)
        removed = model.removed(tokens)
        self.assertFalse(removed.requires_grad)
        for j in range(model.parts):
            masked = torch.cat([tokens[:, : j + 1], tokens[:, j + 2 :]], 1)
            expected = model.head(model.finish(masked)[:, 0])
            torch.testing.assert_close(expected, removed[:, j], atol=1e-5, rtol=1e-5)
        model.eval()
        torch.testing.assert_close(model(x), model(x, details=True)["logits"])

    def test_different_heads(self):
        for mode in ("logits", "off", "reference", "stable", "uniform", "permuted"):
            cfg = tiny(alignment=mode)
            model = cfg.build(5)
            x, y = torch.randn(3, 3, 32, 32), torch.tensor([1, 3, 2])
            loss, stats = objective(model, x, y, x.flip(-1), cfg)
            loss.backward()
            self.assertTrue(math.isfinite(loss.item()))
            for p in [model.queries, model.head.weight, model.patch.weight, model.gate[-2].weight]:
                self.assertGreater(float(p.grad.abs().sum()), 0)
            self.assertEqual("align" in stats, mode != "off")

    def test_ablation_configs(self):
        from tools.ablate import CASES

        for case, values in CASES.items():
            cfg = config("configs/paired.yaml", values)
            self.assertEqual(cfg.batch * cfg.accum, 16)
            self.assertEqual(bool(cfg.second), case not in ("vit", "parts", "local"))

    def test_vit(self):
        cfg = Config(tiny=True, size=32, short=40, middle=1).validate()
        model = cfg.build(5)
        self.assertFalse(hasattr(model, "queries"))
        x, y = torch.rand(2, 3, 32, 32), torch.tensor([1, 2])
        loss, _ = objective(model, x, y, None, cfg)
        torch.testing.assert_close(loss, torch.nn.functional.cross_entropy(model(x), y))

    def test_support(self):
        # Same hard negative is class 1, including in view B where class 2 is closer.
        o = dict(
            logits=torch.tensor([[4.0, 3.0, 0.0], [5.0, 2.0, 3.0]]),
            parts=torch.zeros(2, 3, 4),
            removed=torch.tensor(
                [
                    [[2.0, 3.0, 0.0], [4.0, 2.0, 0.0], [3.0, 3.0, 0.0]],
                    [[4.0, 2.0, 3.0], [4.0, 2.0, 3.0], [2.0, 2.0, 0.0]],
                ]
            ),
        )
        y = torch.tensor([0])
        torch.testing.assert_close(support(o, y, "stable"), torch.tensor([[0.5, 0.0, 0.5]]))
        o["removed"][:, :, 0] = 100.0
        self.assertTrue((support(o, y, "stable") == 0).all())

    def test_overlap(self):
        a = torch.tensor([[[0.2, 0.8], [0.4, 0.6]]], requires_grad=True)
        torch.testing.assert_close(overlap(a, 1), torch.tensor(0.3))
        overlap(a, 1).backward()
        self.assertGreater(a.grad[0, 1, 1], 0.0)
        self.assertEqual(float(overlap(a.detach().flip(2).clone().fill_(0.0), 1)), 0.0)
        self.assertEqual(float(overlap(torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]), 1)), 0.0)

    def test_config(self):
        self.assertEqual(config("configs/paired.yaml", ["alignment=off"]).alignment, "off")
        with self.assertRaises(ValueError):
            Config(alignment="uniform").validate()
        with self.assertRaises(ValueError):
            Config(dataset="rp281").validate()
        with self.assertRaises(TypeError):
            config("configs/local.yaml", ["diversitty=0.1"])
        self.assertAlmostEqual(schedule(0, 100, 5), 0.2)
        self.assertAlmostEqual(schedule(5, 100, 5), 1.0)
        self.assertLess(schedule(99, 100, 5), 0.01)


class DataAndTraining(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.r = Path(self.tmp.name)
        (self.r / "images").mkdir()
        rng = np.random.default_rng(23)
        for i in range(12):
            im = rng.integers(0, 256, (66, 80, 3), dtype=np.uint8)
            im[:, :, i % 2] = 255
            Image.fromarray(im).save(self.r / f"images/{i}.png")
        for file, vals in [
            ("images", [f"{i}.png" for i in range(12)]),
            ("image_class_labels", [7 + 3 * (i % 2) for i in range(12)]),
            ("train_test_split", [1] * 10 + [0, 0]),
        ]:
            (self.r / (file + ".txt")).write_text("".join(f"{k} {v}\n" for k, v in enumerate(vals)))

    def test_no_leakage(self):
        with self.assertRaises(ValueError):
            records(self.r, "cub")
        rows, names = records(self.r, "nabirds", strict=False)
        self.assertEqual(names, ["7", "10"])
        subsets = partition(rows)
        self.assertEqual(list(map(len, subsets)), [8, 2, 2])
        self.assertEqual(len({r[0] for subset in subsets for r in subset}), 12)
        self.assertTrue(all(r[2] == "train" for r in subsets[1]))
        self.assertEqual(partition(rows), partition(rows[::-1])[:2] + (subsets[2],))
        m = self.r / "rp281.csv"
        m.write_text("path,label,split\nimages/0.png,0,train\nimages/0.png,0,test\n")
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            records(self.r, "rp281", strict=False)
        m.write_text("path,label,split\nimages/0.png,1,train\nimages/1.png,1,test\n")
        rows, _ = records(self.r, "rp281", strict=False)
        x, _ = LowImages(self.r, rows, 56, 64, 28, native=True)[0]
        self.assertEqual(tuple(x.shape), (3, 56, 56))

    def test_degradation(self):
        rows, _ = records(self.r, "cub", strict=False)
        ds = LowImages(self.r, rows, 64, 77, 28, True, 28, 0)
        x, _, y = ds[0]
        self.assertTrue(torch.equal(x, y))
        self.assertTrue(torch.equal(ds[0][0], y))
        s = LowImages(self.r, rows, 64, 77, 28, True, 28, 0.25)
        self.assertTrue(torch.equal(s[0][0], y))
        self.assertFalse(torch.equal(s[0][2], y))
        self.assertTrue(-1 <= float(x.min()) <= float(x.max()) <= 1.0)
        with Image.open(self.r / "images/0.png") as im:
            a = low_view(im, 28, 224)
            b = im.resize((28, 28), Image.Resampling.BILINEAR).resize(
                (224, 224), Image.Resampling.BILINEAR
            )
            torch.testing.assert_close(
                a, torch.from_numpy(np.array(b)).permute(2, 0, 1) / 127.5 - 1
            )

    def test_check_command(self):
        a = SimpleNamespace(
            command="check",
            config="configs/vit.yaml",
            root=self.r,
            manifest=None,
            custom=True,
            set=[],
        )
        execute(a)

    def test_third_view_uses_only_validation(self):
        from tools.diagnose import ThreeViews, diagnose

        rows, labels = records(self.r, "cub", strict=False)
        _, val, _ = partition(rows)
        data = ThreeViews(self.r, val, 32, 40, 16)
        result = diagnose(
            tiny().build(len(labels)), torch.utils.data.DataLoader(data, batch_size=2), "cpu"
        )
        self.assertEqual(result["n"], len(val))
        self.assertLessEqual(result["valid"], result["n"])
        self.assertEqual(len(result["third_view_margin_drop"]), 4)

    def test_mat_formats(self):
        for split in ("train", "test"):
            savemat(
                self.r / f"{split}_list.mat",
                dict(
                    file_list=np.array([["foo.jpg"], ["bar.jpg"]], dtype=object),
                    labels=np.array([[1], [2]]),
                ),
            )
            f = "cars_train_annos.mat" if split == "train" else "cars_test_annos_withlabels.mat"
            ann = np.array([("f.jpg", 1), ("s.jpg", 2)], dtype=[("fname", "O"), ("class", "O")])
            savemat(self.r / f, dict(annotations=ann))
        self.assertEqual(list(read_dogs(self.r))[1], ("Images/bar.jpg", "2", "train"))
        self.assertEqual(list(read_cars(self.r))[-1], ("cars_test/s.jpg", "2", "test"))

    def test_training_resume_and_evaluation(self):
        self._check_resume("configs/paired.yaml", "second=24")

    def test_transfg_dropout_resume_and_evaluation(self):
        self._check_resume("configs/transfg.yaml", "second=0")

    def _check_resume(self, config_path, second):
        directory = self.r / "run"
        a = SimpleNamespace(
            command="train",
            config=config_path,
            root=self.r,
            manifest=None,
            out=directory,
            custom=True,
            device="cpu",
            workers=0,
            resume=False,
            set=[
                "tiny=true",
                "size=32",
                "short=40",
                "low=16",
                second,
                "middle=1",
                "batch=2",
                "epochs=2",
                "warmup=0",
                "accum=3",
            ],
        )
        import lrfgvc.engine as engine

        original = engine.save

        def interrupt(*args):
            original(*args)
            raise InterruptedError

        with patch("lrfgvc.engine.save", interrupt), self.assertRaises(InterruptedError):
            execute(a)
        a.resume = True
        a.set = []
        execute(a)
        resumed = torch.load(directory / "last.pt", weights_only=True)
        self.assertEqual(resumed["epoch"], 2)
        a.resume = False
        a.out = self.r / "other"
        a.set = [f"{k}={str(v).lower()}" for k, v in resumed["config"].items()]
        execute(a)
        clean = torch.load(a.out / "last.pt", weights_only=True)
        for k, v in clean["model"].items():
            torch.testing.assert_close(v, resumed["model"][k], atol=0, rtol=0)
        a.command, a.split, a.checkpoint, a.out = (
            "eval",
            "test",
            directory / "last.pt",
            self.r / "eval",
        )
        execute(a)
        report = json.loads((a.out / "evaluation.json").read_text())
        self.assertEqual(report["metrics"]["n"], 2)
        with np.load(a.out / "predictions.npz") as z:
            self.assertEqual(z["confusion"].sum(), 2)
        with self.assertRaises(ValueError):
            compare([report])


class Comparisons(unittest.TestCase):
    def test_matched_only(self):
        cfg = Config(val_fraction=0.0)
        r = {
            "config": asdict(cfg),
            "data": {"sha256": "a", "custom": False},
            "epoch": cfg.epochs,
            "split": "test",
            "source": "unit-test",
            "metrics": {"top1": 0.0, "n": COUNTS["cub"][2]},
            "env": {"torch": "a", "pillow": "b"},
        }
        report = compare([r])
        self.assertIn("81.84", report)
        self.assertIn("80.36", report)
        self.assertNotIn("DSSD", report)
        self.assertNotIn("88.68", report)
        with self.assertRaises(ValueError):
            compare([r, r])
        legacy = {k: v for k, v in r["config"].items() if k not in ("arch", "patch_stride")}
        older_run = {**r, "config": {**legacy, "seed": 2}}
        self.assertIn("种子 [1, 2]", compare([r, older_run]))
        with self.assertRaises(ValueError):
            compare([older_run, {**r, "config": {**r["config"], "arch": "transfg"}}])
        with self.assertRaises(ValueError):
            compare([{**r, "split": "val"}])
        with REFERENCES.open() as f:
            refs = list(csv.DictReader(f))
        keys = {(row["method"], row["low"], row["input"]) for row in refs}
        self.assertEqual(len(keys), len(refs))
        self.assertEqual(len(keys), 53)


if __name__ == "__main__":
    unittest.main()
