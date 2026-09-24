"""Real tiny LLaVA-Mistral/CLIP tests; CPU only, no pretrained downloads."""

import importlib.util
import unittest

import torch
from tests import test_vlm_fullft_integration as fixtures


@unittest.skipUnless(importlib.util.find_spec('llava'), 'requires the llava-med environment')
class RealFedAvgLoRATests(unittest.TestCase):
    def test_causal_vqa_updates_all_seven_lora_targets_and_projector_only(self):
        threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(dtype=dtype):
                    torch.manual_seed(9)
                    wrapper, frozen_forward = fixtures.RealFullFTGradientTests.make_model(
                        self, dtype, mode='fedavglora')
                    hf = wrapper.hf_model
                    self.assertTrue(hf.is_gradient_checkpointing)
                    tower = hf.get_vision_tower()
                    self.assertIs(tower.forward.__func__, frozen_forward)
                    self.assertFalse(any(p.requires_grad for p in tower.parameters()))
                    targets = ('q_proj', 'k_proj', 'v_proj', 'o_proj',
                               'gate_proj', 'up_proj', 'down_proj')
                    trainable = {n: p for n, p in hf.named_parameters() if p.requires_grad}
                    for n in trainable:
                        self.assertTrue('mm_projector.' in n or n.endswith(('lora_A', 'lora_B')), n)
                    for i in range(2):
                        for t in targets:
                            parent = 'self_attn' if t in targets[:4] else 'mlp'
                            for factor in ('A', 'B'):
                                self.assertIn(f'model.layers.{i}.{parent}.{t}.lora_{factor}', trainable)
                    frozen = {n: p.detach().clone() for n, p in hf.named_parameters()
                              if not p.requires_grad}
                    optimizer = torch.optim.AdamW(trainable.values(), lr=2e-4, weight_decay=.01)
                    images = torch.randn(2, 3, 8, 8, dtype=dtype)
                    ids = torch.tensor([[1, -200, 5, 6, 7], [1, -200, 8, 9, 10]])
                    labels = ids.clone()
                    labels[:, :3] = -100
                    hf.train()
                    # B starts at zero, so A first receives loss gradients on step 2.
                    for step in range(2):
                        optimizer.zero_grad(set_to_none=True)
                        loss = hf(input_ids=ids, attention_mask=torch.ones_like(ids),
                                  images=images, labels=labels).loss
                        self.assertTrue(torch.isfinite(loss))
                        loss.backward()
                        before = {n: p.detach().clone() for n, p in trainable.items()}
                        for n, p in trainable.items():
                            self.assertIsNotNone(p.grad, n)
                            self.assertTrue(torch.isfinite(p.grad).all(), n)
                            if step == 1 or not n.endswith('lora_A'):
                                self.assertGreater(p.grad.abs().float().sum().item(), 0, n)
                        optimizer.step()
                        for n, p in trainable.items():
                            if step == 1 or not n.endswith('lora_A'):
                                self.assertFalse(torch.equal(before[n], p), n)
                    for n, p in hf.named_parameters():
                        if n in frozen:
                            self.assertIsNone(p.grad, n)
                            torch.testing.assert_close(p, frozen[n], rtol=0, atol=0)
                    # No merging into BF16 base weights during evaluation.
                    snapshot = wrapper.trainable_state_dict()
                    hf.eval()
                    with torch.no_grad():
                        evaluated = hf(input_ids=ids, attention_mask=torch.ones_like(ids),
                                       images=images, labels=labels).loss
                    self.assertTrue(torch.isfinite(evaluated))
                    hf.train()
                    for n, p in wrapper.trainable_state_dict().items():
                        torch.testing.assert_close(p, snapshot[n], rtol=0, atol=0)
        finally:
            torch.set_num_threads(threads)


if __name__ == '__main__':
    unittest.main()
