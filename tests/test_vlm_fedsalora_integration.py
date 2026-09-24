"""Real LLaVA-Mistral + CLIP, CPU FP32/BF16; no downloads or GPU use."""
import importlib.util
import unittest

import torch
from tests import test_vlm_fullft_integration as fixtures


@unittest.skipUnless(importlib.util.find_spec('llava'), 'requires the llava-med environment')
class RealFedSATests(unittest.TestCase):
    def test_seven_projection_gradients_and_sgd_with_frozen_clip_and_llm(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(dtype=dtype):
                    torch.manual_seed(9)
                    wrapper, frozen_forward = fixtures.RealFullFTGradientTests.make_model(
                        self, dtype, mode='fedsalora')
                    hf = wrapper.hf_model
                    self.assertTrue(hf.is_gradient_checkpointing)
                    self.assertIs(hf.get_vision_tower().forward.__func__, frozen_forward)
                    trainable = {n: p for n, p in hf.named_parameters() if p.requires_grad}
                    frozen = {n: p.detach().clone() for n, p in hf.named_parameters()
                              if not p.requires_grad}
                    for n in trainable:
                        self.assertTrue('mm_projector.' in n or n.endswith(('lora_A', 'lora_B')), n)
                    for i, layer in enumerate(hf.model.layers):
                        for parent, names in (
                            ('self_attn', ('q_proj', 'k_proj', 'v_proj', 'o_proj')),
                            ('mlp', ('gate_proj', 'up_proj', 'down_proj')),
                        ):
                            for name in names:
                                module = getattr(getattr(layer, parent), name)
                                self.assertEqual(module.r, 8)
                                self.assertEqual(module.scale, 2.)
                                self.assertEqual(module.lora_dropout.p, .05)
                                for ab in ('A', 'B'):
                                    self.assertIn(f'model.layers.{i}.{parent}.{name}.lora_{ab}', trainable)
                    optimizer = torch.optim.SGD(trainable.values(), lr=.005)
                    images = torch.randn(2, 3, 8, 8, dtype=dtype)
                    ids = torch.tensor([[1, -200, 5, 6, 7], [1, -200, 8, 9, 10]])
                    labels = ids.clone()
                    labels[:, :3] = -100
                    before = {n: p.detach().clone() for n, p in trainable.items()}
                    hf.train()
                    for step in range(2):
                        optimizer.zero_grad(set_to_none=True)
                        loss = hf(input_ids=ids, attention_mask=torch.ones_like(ids),
                                  images=images, labels=labels).loss
                        self.assertTrue(torch.isfinite(loss))
                        loss.backward()
                        for n, p in trainable.items():
                            self.assertIsNotNone(p.grad, n)
                            self.assertTrue(torch.isfinite(p.grad).all(), n)
                            if step == 1 or not n.endswith('lora_A'):
                                self.assertGreater(p.grad.abs().float().sum().item(), 0, n)
                        optimizer.step()
                        if step == 0:
                            for n, p in trainable.items():
                                if n.endswith('lora_A'):
                                    torch.testing.assert_close(p, before[n], rtol=0, atol=0)
                    for tag in ('lora_B', 'mm_projector'):
                        self.assertTrue(any(not torch.equal(p, before[n])
                                            for n, p in trainable.items() if tag in n), tag)
                    # Very small SGD updates can round away in BF16; check the
                    # loss gradient path in both precisions, visible A updates in FP32.
                    if dtype == torch.float32:
                        self.assertTrue(any(not torch.equal(p, before[n])
                                            for n, p in trainable.items() if 'lora_A' in n))
                    for n, p in hf.named_parameters():
                        if n in frozen:
                            self.assertIsNone(p.grad, n)
                            torch.testing.assert_close(p, frozen[n], rtol=0, atol=0)
                    hf.eval()
                    with torch.no_grad():
                        first = hf(input_ids=ids, attention_mask=torch.ones_like(ids),
                                   images=images, labels=labels).logits
                        second = hf(input_ids=ids, attention_mask=torch.ones_like(ids),
                                    images=images, labels=labels).logits
                    torch.testing.assert_close(first, second, rtol=0, atol=0)
        finally:
            torch.set_num_threads(threads)


if __name__ == '__main__':
    unittest.main()
