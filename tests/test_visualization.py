"""Run with: python -m unittest discover -s tests -v. No weights are downloaded."""

import unittest

import torch
from PIL import Image, ImageChops
from torchvision.models import ViT_B_16_Weights
from torchvision.models.vision_transformer import VisionTransformer

from visualize import check_occlusion, explain, make_overlay, patch_scores


class VisualizationTests(unittest.TestCase):
    def test_gradcam_uses_patch_gradients_and_excludes_class_token(self):
        # The first token has no location and its extreme values must be ignored.
        tokens = torch.tensor([[[1000., 500.], [0., 1.], [1., 1.], [2., -1.], [3., -2.]]])
        grads = torch.tensor([[[700., -800.], [4., 0.], [0., 8.], [0., 0.], [0., 0.]]])
        # Mean gradient [1, 2] gives patch scores [2, 3, 0, -1] before ReLU.
        expected = torch.tensor([[2 / 3, 1.], [0., 0.]])
        torch.testing.assert_close(patch_scores(tokens, grads, 2), expected)

    def test_constant_relevance_produces_a_finite_zero_map(self):
        tokens = torch.ones(1, 5, 2)
        torch.testing.assert_close(patch_scores(tokens, tokens, 2), torch.zeros(2, 2))

    def test_explanation_preserves_logits_and_follows_the_winning_class(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(17)
            model = VisionTransformer(image_size=32, patch_size=8, num_layers=2,
                                      num_heads=2, hidden_dim=16, mlp_dim=32, num_classes=2).eval()
            with torch.no_grad():
                direction = torch.randn(16)
                model.heads.head.weight.copy_(torch.stack([direction, -direction]))
                batch = torch.randn(1, 3, 32, 32)

            # Changing only the head biases selects a different target without
            # changing the input or the patch features in the transformer.
            maps = []
            for target in (0, 1):
                with torch.no_grad():
                    model.heads.head.bias.zero_()
                    model.heads.head.bias[target] = 100
                    expected_logits = model(batch)
                logits, scores = explain(model, batch)
                self.assertEqual(target, logits.argmax(1).item())
                torch.testing.assert_close(logits, expected_logits)
                self.assertFalse(logits.requires_grad)
                self.assertEqual(tuple(scores.shape), (4, 4))
                self.assertTrue(torch.isfinite(scores).all())
                maps.append(scores)
            self.assertFalse(torch.allclose(*maps))

    def test_overlay_aligns_with_original_in_landscape_and_portrait(self):
        weights = ViT_B_16_Weights.IMAGENET1K_V1
        scores = torch.zeros(14, 14)
        scores[:7, 7:] = 1
        for width, height in [(301, 173), (173, 301)]:
            with self.subTest(size=(width, height)):
                image = Image.linear_gradient("L").resize((width, height)).convert("RGB")
                result = make_overlay(image, weights, scores)
                self.assertEqual(result.size, image.size)
                self.assertEqual(result.mode, "RGB")
                cx, cy = width // 2, height // 2
                offset = round(min(width, height) * (224 / 256) / 4)
                hot = (cx + offset, cy - offset)
                self.assertNotEqual(result.getpixel(hot), image.getpixel(hot))
                cold = [(cx - offset, cy - offset), (cx + offset, cy + offset)]
                borders = [(0, cy), (width - 1, cy), (cx, 0), (cx, height - 1)]
                for point in cold + borders:
                    self.assertEqual(result.getpixel(point), image.getpixel(point))
                plain = make_overlay(image, weights, torch.zeros_like(scores))
                self.assertIsNone(ImageChops.difference(image, plain).getbbox())

    def test_occlusion_compares_equal_groups_and_keeps_original_target(self):
        class PatchSumModel(torch.nn.Module):
            patch_size = 16

            def forward(self, batch):
                values = batch[:, 0, ::self.patch_size, ::self.patch_size]
                score = values.sum(dim=(1, 2))
                return torch.stack((score, torch.full_like(score, 19200)), dim=1)

        # Each patch holds its own number from 1 to 196. Class 0 wins with 19306.
        # After either mask the other class wins, so this also checks target choice.
        numbers = torch.arange(1, 197, dtype=torch.float32).view(14, 14)
        image = numbers.repeat_interleave(16, dim=0).repeat_interleave(16, dim=1)
        batch = image.expand(1, 3, 224, 224).clone()
        original = batch.clone()
        check = check_occlusion(PatchSumModel(), batch, numbers / 196, 0)
        self.assertEqual(check["baseline_logit"], 19306)
        for group, drop in [("highest", sum(range(177, 197))), ("lowest", sum(range(1, 21)))]:
            self.assertEqual(check[group]["drop"], drop)
            self.assertEqual(check[group]["masked_logit"], 19306 - drop)
        torch.testing.assert_close(batch, original)


if __name__ == "__main__":
    unittest.main()