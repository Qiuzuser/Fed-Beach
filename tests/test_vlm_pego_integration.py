"""Real tiny LLaVA PEGO, CPU FP32/BF16 with both checkpointed gradient paths."""
import importlib.util
import unittest
from types import MethodType

import torch
from alg.VLM.fedpego_vlm import train_pego_vlm
from network.VLM.pego_vlm import MistralPEGOLinear, PEGO_TARGETS
from tests import test_vlm_fullft_integration as fixtures


@unittest.skipUnless(importlib.util.find_spec('llava'), 'requires llava-med environment')
class RealPEGOTests(unittest.TestCase):
    def test_causal_task_and_regularization_update_all_groups_with_frozen_backbone(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(dtype=dtype):
                    torch.manual_seed(9)
                    wrapper, frozen_forward = fixtures.RealFullFTGradientTests.make_model(
                        self, dtype, mode='pego')
                    hf = wrapper.hf_model
                    self.assertTrue(hf.is_gradient_checkpointing)
                    self.assertIs(hf.get_vision_tower().forward.__func__, frozen_forward)
                    for layer in hf.model.layers:
                        for parent, names in PEGO_TARGETS.items():
                            for name in names:
                                m = getattr(getattr(layer, parent), name)
                                self.assertIsInstance(m, MistralPEGOLinear)
                                self.assertEqual((m.adapter.groups, m.adapter.r), (4, 4))
                    trained = {n: p for n, p in hf.named_parameters() if p.requires_grad}
                    frozen = {n: p.detach().clone() for n, p in hf.named_parameters()
                              if not p.requires_grad}
                    self.assertEqual(sum('lora_' in n for n in trained), 2 * 7 * 4 * 2)
                    for name in trained:
                        self.assertTrue('lora_' in name or 'mm_projector' in name)
                    control, _ = fixtures.RealFullFTGradientTests.make_model(self, dtype, mode='fedavglora')
                    self.assertEqual(sum(p.numel() for p in trained.values()),
                                     sum(p.numel() for p in control.parameters() if p.requires_grad))
                    optimizer = torch.optim.Adam(trained.values(), lr=5e-4)
                    step_index = [0]
                    def check_gradients(opt, args, kwargs):
                        for name, p in trained.items():
                            self.assertEqual(p.dtype, torch.float32)
                            self.assertIsNotNone(p.grad, name)
                            self.assertTrue(torch.isfinite(p.grad).all(), name)
                            if step_index[0] or 'lora_A' not in name:
                                self.assertGreater(p.grad.abs().sum().item(), 0, name)
                        step_index[0] += 1
                    optimizer.register_step_pre_hook(check_gradients)
                    ids = torch.tensor([[1, -200, 5, 6, 7], [1, -200, 8, 9, 10]])
                    labels = ids.clone()
                    labels[:, :3] = -100
                    def causal_loss(self, images, questions, answers, device):
                        return self.hf_model(input_ids=ids, attention_mask=torch.ones_like(ids),
                                             images=images, labels=labels).loss
                    wrapper.forward_loss = MethodType(causal_loss, wrapper)
                    batch = (torch.randn(2, 3, 8, 8, dtype=dtype), [], [])
                    before = {n: p.detach().clone() for n, p in trained.items()}
                    parts = train_pego_vlm(wrapper, [batch, batch], optimizer, 'cpu', chunk_rows=7)
                    self.assertEqual(step_index[0], 2)
                    self.assertGreater(parts['preserve_loss'], 0)
                    self.assertGreater(parts['diversify_loss'], 0)
                    self.assertAlmostEqual(parts['total_loss'], parts['task_loss'] +
                                           parts['weighted_regularization'], places=5)
                    for name, p in trained.items():
                        self.assertEqual(p.dtype, dtype)
                        self.assertFalse(torch.equal(p, before[name]), name)
                        self.assertEqual(optimizer.state[p]['exp_avg'].dtype, torch.float32)
                    for name, p in hf.named_parameters():
                        if name in frozen:
                            self.assertIsNone(p.grad, name)
                            torch.testing.assert_close(p, frozen[name], rtol=0, atol=0)
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == '__main__':
    unittest.main()
