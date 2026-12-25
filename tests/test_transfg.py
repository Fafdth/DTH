import unittest
from dataclasses import asdict

import torch
from torch.nn import functional as F

from lrfgvc.config import Config, config
from lrfgvc.engine import optimizer
from lrfgvc.losses import objective
from lrfgvc.transfg.modeling import Part_Attention, con_loss
from TransFG.models import modeling as source


class TransFG(unittest.TestCase):
    def test_rollout_uses_cls_and_original_order(self):
        # The final CLS reads patch 1. The preceding layer maps patch 1 to patch 2.
        first = torch.tensor([[1, 0, 0], [0, 0, 1], [0, 1, 0]], dtype=torch.float32)
        last = torch.tensor([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=torch.float32)
        maps = [a.expand(2, 3, -1, -1) for a in (first, last)]
        scores, indices = Part_Attention()(maps)
        torch.testing.assert_close(scores, torch.ones(2, 3))
        # Returned indices are zero based in the patch sequence, excluding CLS.
        torch.testing.assert_close(indices, torch.ones(2, 3, dtype=torch.long))

    def test_grids_and_selected_tokens(self):
        x = torch.randn(2, 3, 224, 224)
        for stride, grid in [(12, 18), (16, 14)]:
            cfg = config("configs/transfg.yaml", ["tiny=true", f"patch_stride={stride}"])
            model = cfg.build(5).eval()
            embedding = model.transformer.embeddings
            self.assertEqual(embedding.position_embeddings.shape[1], grid**2 + 1)
            encoder = model.transformer.encoder
            inputs = []
            handle = encoder.part_layer.register_forward_pre_hook(
                lambda module, args: inputs.append(args[0])
            )
            with torch.no_grad():
                logits = model(x)
                details = model(x, details=True)
            handle.remove()
            # Tiny uses three heads. Every head contributes a token, plus CLS.
            self.assertEqual(inputs[0].shape, (2, 4, 48))
            self.assertEqual(logits.shape, (2, 5))
            torch.testing.assert_close(logits, details["logits"])
            self.assertIs(model.head, model.part_head)
            self.assertNotIn("head.weight", model.state_dict())

    def test_dth_uses_source_selector_and_fp32_rollout_under_amp(self):
        model = config("configs/transfg.yaml", ["tiny=true"]).build(5)
        self.assertIsInstance(model, source.VisionTransformer)
        selector = model.transformer.encoder.part_select
        self.assertIs(type(selector), source.Part_Attention)
        maps = [torch.randn(2, 3, 5, 5).bfloat16().requires_grad_() for _ in range(2)]
        with torch.no_grad():
            expected = (maps[1].float() @ maps[0].float())[:, :, 0, 1:].max(2)
        with torch.autocast("cpu", dtype=torch.bfloat16):
            actual = selector(maps)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertFalse(actual[0].requires_grad)

    def test_contrastive_loss_with_positive_and_negative_pairs(self):
        # First pair has equal labels and orthogonal features (cost 1).
        # Last two have different labels and identical direction (cost 0.6).
        x = torch.tensor([[3.0, 0.0], [0.0, 2.0], [0.0, 4.0]], requires_grad=True)
        loss = con_loss(x, torch.tensor([0, 0, 1]))
        self.assertAlmostEqual(loss.item(), 2 * (1.0 + 0.6) / 9, places=6)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_training_objective_and_gradients(self):
        cfg = config("configs/transfg.yaml", ["tiny=true", "size=48", "short=52"])
        model = cfg.build(3)
        x, y = torch.randn(3, 3, 48, 48), torch.tensor([0, 1, 1])
        torch.manual_seed(8)
        full = model(x, details=True)
        expected = F.cross_entropy(full["logits"], y) + con_loss(full["features"], y)
        torch.manual_seed(8)
        loss, stats = objective(model, x, y, None, cfg)
        torch.testing.assert_close(loss, expected)
        self.assertEqual(set(stats), {"loss", "ce", "contrast", "top1"})
        loss.backward()
        for p in (
            model.head.weight,
            model.transformer.embeddings.patch_embeddings.weight,
            model.transformer.encoder.part_layer.attn.query.weight,
        ):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)
        groups = optimizer(model, cfg).param_groups
        fresh = {id(p) for p in groups[1]["params"]}
        self.assertIn(id(model.part_head.weight), fresh)
        self.assertIn(id(model.transformer.encoder.part_layer.attn.query.weight), fresh)
        self.assertNotIn(id(model.transformer.encoder.layer[0].attn.query.weight), fresh)

    def test_transfg_rejects_incompatible_settings(self):
        for override in ("batch=0", "second=56", "parts=4", "patch_stride=18", "arch=unknown"):
            with self.subTest(override=override), self.assertRaises(ValueError):
                config("configs/transfg.yaml", [override])
        with self.assertRaises(ValueError):
            config("configs/vit.yaml", ["patch_stride=12"])
        old = asdict(config("configs/paired.yaml", []))
        old.pop("arch")
        old.pop("patch_stride")
        self.assertEqual(Config(**old).validate().arch, "dth")
