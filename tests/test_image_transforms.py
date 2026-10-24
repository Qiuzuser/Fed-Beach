import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from torchvision.transforms import functional as F

from util.clip.image_transforms import CompatibleColorJitter, adjust_hue_compat


class HueCompatibilityTests(unittest.TestCase):
    def test_negative_hue_matches_legacy_uint8_wrap_for_every_hue(self):
        hsv = np.stack((np.arange(256, dtype=np.uint8), np.full(256, 200, dtype=np.uint8),
                        np.full(256, 180, dtype=np.uint8)), axis=1)[None]
        image = Image.fromarray(hsv, mode='HSV').convert('RGB')
        for factor in (-.5, -.3, -.001, 0., .3, .5):
            h, s, v = image.convert('HSV').split()
            # Scalar int truncation and wrap are the original NumPy 1 behavior.
            shifted = np.asarray(h).copy()
            shifted += np.asarray(factor * 255).astype(np.uint8)
            reference = Image.merge('HSV', (Image.fromarray(shifted), s, v)).convert('RGB')
            np.testing.assert_array_equal(adjust_hue_compat(image, factor), reference)

    def test_full_jitter_preserves_sampling_order_and_rng(self):
        image = Image.fromarray(np.arange(12 * 12 * 3, dtype=np.uint8).reshape(12, 12, 3))
        original = transforms.ColorJitter(.3, .3, .3, .3)
        compatible = CompatibleColorJitter(.3, .3, .3, .3)
        for seed in range(8):
            torch.manual_seed(seed)
            with patch('torchvision.transforms._functional_pil.adjust_hue', adjust_hue_compat):
                expected = original(image)
            state = torch.get_rng_state()
            torch.manual_seed(seed)
            actual = compatible(image)
            self.assertTrue(torch.equal(state, torch.get_rng_state()))
            np.testing.assert_array_equal(actual, expected)
        tensor = torch.rand(3, 4, 4)
        torch.testing.assert_close(adjust_hue_compat(tensor, -.3), F.adjust_hue(tensor, -.3))


if __name__ == '__main__':
    unittest.main()
