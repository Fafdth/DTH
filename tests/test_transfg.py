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

    def test_pool_confidence_and_boundary_average(self):
        logits = torch.zeros(1, 2, 3, 3)
        logits[0, :, 0] = torch.tensor([[0.125, 0.375, 0.5], [0.5, 0.25, 0.25]])
        scores, indices, gap = Part_Attention()([logits], return_margin=True)
        torch.testing.assert_close(scores, torch.tensor([[0.5, 0.25]]))
        torch.testing.assert_close(indices, torch.tensor([[1, 0]]))
        torch.testing.assert_close(gap, torch.tensor([[0.25, 0.0]]))
        margins = torch.tensor([[0.1, 0.4, 0.4, 0.9], [0.3, 0.3, 0.3, 0.3]])
        expected = torch.tensor([[1.0, 0.5, 0.5, 0.0], [0.5, 0.5, 0.5, 0.5]])
        torch.testing.assert_close(source.neighbor_weights(margins), expected)
        torch.testing.assert_close(source.neighbor_weights(margins[:, :1]), expected[:, 1:2])
        # CLS=99 must be excluded. The corner has four valid neighbors including itself.
        tokens = torch.tensor([99.0, *range(9)]).reshape(1, 10, 1)
        parts = source.neighbor_tokens(tokens, torch.tensor([[0, 4, 8]]))
        torch.testing.assert_close(parts.flatten(), torch.tensor([2.0, 4.0, 6.0]))

    def test_attention_pool_uses_only_valid_patches_and_handles_zero_mass(self):
        tokens = torch.tensor([99.0, *range(9)]).reshape(1, 10, 1)
        indices = torch.tensor([[0, 8]])
        # At the corner 0, only indices 0, 1, 3, 4 are eligible.
        scores = torch.tensor([[[2.0, 1, 10, 0, 1, 10, 10, 10, 10], [0] * 9]])
        mixed = source.attention_neighbor_tokens(tokens, indices, scores)
        torch.testing.assert_close(mixed.flatten(), torch.tensor([1.25, 6.0]))

    def test_pool_modes_share_state_and_mix_selected_features(self):
        x = torch.randn(2, 3, 48, 48)
        kwargs = ["tiny=true", "size=48", "short=52"]
        base = config("configs/transfg.yaml", kwargs).build(5).eval()
        for mode in ("fixed", "adaptive", "attention"):
            with self.subTest(mode=mode):
                model = (
                    config("configs/transfg.yaml", [*kwargs, f"part_pool={mode}"]).build(5).eval()
                )
                model.load_state_dict(base.state_dict(), strict=True)
                enc = model.transformer.encoder
                selected, features, inputs = [], [], []
                with (
                    enc.part_select.register_forward_hook(lambda m, a, v: selected.append(v)),
                    enc.layer[-1].register_forward_hook(lambda m, a, v: features.append(v[0])),
                    enc.part_layer.register_forward_pre_hook(lambda m, a: inputs.append(a[0])),
                ):
                    logits = model(x)
                indices = selected[0][1]
                center = features[0][torch.arange(2)[:, None], indices + 1]
                if mode == "attention":
                    local = source.attention_neighbor_tokens(features[0], indices, selected[0][2])
                else:
                    local = source.neighbor_tokens(features[0], indices)
                w = 0.5
                if mode == "adaptive":
                    w = source.neighbor_weights(selected[0][2]).unsqueeze(-1)
                torch.testing.assert_close(inputs[0][:, 1:], (1 - w) * center + w * local)
                torch.testing.assert_close(inputs[0][:, 0], features[0][:, 0])
                logits.sum().backward()
                self.assertGreater(enc.layer[0].attn.query.weight.grad.abs().sum().item(), 0)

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

    def test_distillation_keeps_the_student_single_view_and_the_teacher_frozen(self):
        from lrfgvc.transfg.distill import distillation

        cfg = config(
            "configs/transfg.yaml",
            ["tiny=true", "size=64", "short=72", "second=56", "distill=parts"],
        )
        student = cfg.build(3).eval()
        teacher = cfg.build(3).requires_grad_(False).eval()
        teacher.load_state_dict(student.state_dict())
        high = torch.randn(3, 3, 64, 64)
        with torch.no_grad():
            same = teacher(high, regions=True)
            labels = same["logits"].argmax(1)
            _, aligned = distillation(same, same, labels, "parts")
            self.assertAlmostEqual(aligned["kd_parts"].item(), 0.0, places=6)
            _, shuffled = distillation(same, same, labels, "shuffled")
            self.assertGreater(shuffled["kd_parts"].item(), 0.0)
        seen = []
        x = torch.randn_like(high)
        with student.register_forward_pre_hook(lambda module, args: seen.append(args[0])):
            loss, stats = objective(student, x, labels, high, cfg, teacher)
        loss.backward()
        self.assertIs(seen[0], x)
        self.assertEqual(
            set(stats), {"ce", "loss", "top1", "contrast", "kd", "kd_parts", "teacher_top1"}
        )
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        self.assertGreater(student.head.weight.grad.abs().sum().item(), 0)

    def test_pooled_distillation_selects_tokens_before_cosine(self):
        from lrfgvc.transfg.distill import distillation

        rng = torch.Generator().manual_seed(9)
        x = torch.randn(2, 17, 5, generator=rng, requires_grad=True)
        y = torch.randn(2, 17, 5, generator=rng, requires_grad=True)
        logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
        labels = torch.tensor([0, 0])  # Only image 0 is eligible for feature KD.
        regions = torch.tensor([[0, 15, 0], [4, 12, 13]])
        student = {"logits": logits, "patches": x}
        teacher = {"logits": logits, "patches": y, "indices": regions}
        for mode in ("pooled-grid", "pooled-parts"):
            with self.subTest(mode=mode):

                def descriptor(tokens):
                    if mode == "pooled-grid":
                        return tokens[0, 1:].mean(0)
                    # Teacher head peaks at opposite corners, with one repeated peak.
                    tl = tokens[0, [1, 2, 5, 6]].mean(0)
                    br = tokens[0, [11, 12, 15, 16]].mean(0)
                    return (2 * tl + br) / 3

                loss, stats = distillation(student, teacher, labels, mode)
                expected = (1 - F.cosine_similarity(descriptor(x), descriptor(y), dim=0)) / 2
                torch.testing.assert_close(stats["kd_parts"], expected)
                torch.testing.assert_close(loss, 0.25 * expected)
                grad, teacher_grad = torch.autograd.grad(loss, (x, y), allow_unused=True)
                self.assertIsNone(teacher_grad)
                self.assertGreater(grad[0, 1:].abs().sum().item(), 0)
                self.assertEqual(grad[:, 0].abs().sum().item() + grad[1].abs().sum().item(), 0)

    def test_decoupled_kd_non_target_weight_and_grid_control(self):
        from lrfgvc.transfg.distill import distillation

        # Include every possible target position and one confident teacher error.
        labels = torch.tensor([0, 1, 2])
        s = torch.tensor([[0.0, 2.0, -1.0], [-2.0, 1.0, 3.0], [0.0, 2.0, 6.0]], requires_grad=True)
        t = torch.tensor([[7.0, 2.0, 0.0], [6.0, -2.0, 3.0], [1.0, -2.0, 5.0]], requires_grad=True)
        kd, stats = distillation({"logits": s}, {"logits": t}, labels, "dkd")
        ts, tt = (s / 2).softmax(1), (t.detach() / 2).softmax(1)
        ordinary = (tt * (tt.log() - ts.log())).sum(1)
        extra = []
        for p, q, y in zip(tt, ts, labels):
            mask = torch.arange(3) != y
            pr, qr = p[mask] / p[mask].sum(), q[mask] / q[mask].sum()
            extra.append(p[y] * (pr * (pr.log() - qr.log())).sum())
        # Standard KL downweights conditional KL by 1-p(target). DKD uses 1.
        expected = 2 * (ordinary + torch.stack(extra)).mean()  # 0.5 outer weight × T²
        torch.testing.assert_close(kd, expected)
        torch.testing.assert_close(stats["kd"], stats["kd_target"] + stats["kd_nontarget"])
        (grad,) = torch.autograd.grad(expected, s)
        ds, dt = torch.autograd.grad(kd, (s, t), allow_unused=True)
        torch.testing.assert_close(ds, grad)
        self.assertIsNone(dt)
        student = {"logits": s, "patches": torch.randn(3, 5, 4)}
        teacher = {"logits": t, "patches": torch.randn(3, 5, 4)}
        _, standard = distillation(student, teacher, labels, "pooled-grid")
        loss, combined = distillation(student, teacher, labels, "pooled-grid-dkd")
        torch.testing.assert_close(combined["kd_parts"], standard["kd_parts"])
        torch.testing.assert_close(loss, kd + 0.25 * standard["kd_parts"])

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
