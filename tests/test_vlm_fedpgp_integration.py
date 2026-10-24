"""Real tiny LLaVA CPU checks for FedPGP three-branch gradients and generation."""
import importlib.util
import unittest
from unittest.mock import patch

import torch

from alg.VLM.fedpgp_vlm import train_fedpgp_vlm, SHARED_KEY
from tests import test_vlm_fullft_integration as fixtures


@unittest.skipUnless(importlib.util.find_spec('llava'), 'requires llava-med environment')
class RealFedPGPTests(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.old_threads)

    def make_model(self, dtype):
        torch.manual_seed(23)
        model, _ = fixtures.RealFullFTGradientTests.make_model(self, dtype, mode='fedpgp')
        model.tokenizer.pad_token_id = 0
        model.tokenizer.eos_token_id = 63
        model.tokenizer.decode = lambda ids, **kw: ','.join(map(str, ids))
        images = [torch.randn(3, 8, 8, dtype=dtype) for _ in range(2)]
        return model, images

    @staticmethod
    def encode(q, a):
        ids = torch.tensor([1, -200, 5, 6, 7] if q == 'long' else [1, -200, 8, 9])
        if a == 'changed':
            ids[3:] = 51
        labels = ids.clone()
        labels[:3] = -100
        return ids, labels

    def test_actual_three_branch_loss_freezes_projector_and_ignores_gold_in_contrast(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model, images = self.make_model(dtype)
                hf = model.hf_model
                model.set_prompt_training_mode()
                frozen = {n: p.detach().clone() for n, p in hf.named_parameters()}
                before = model.trainable_state_dict()
                self.assertTrue(all(not p.requires_grad for p in hf.parameters()))
                self.assertEqual(sum(p.numel() for p in model.parameters() if p.requires_grad),
                                 16 * 32 + 16 * 4 + 4 * 32)
                opt = torch.optim.SGD(model.fedpgp_prompt.parameters(), lr=.001, momentum=.9, weight_decay=.0005)
                with patch.object(model, '_encode_train', side_effect=self.encode), \
                        patch('network.VLM.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)), \
                        patch.object(hf.model, '_gradient_checkpointing_func',
                                     wraps=hf.model._gradient_checkpointing_func) as checkpoint_calls:
                    parts = model.forward_fedpgp_objective(images, ['long', 'short'], ['a', 'b'], 'cpu')
                    changed = model.forward_fedpgp_objective(images, ['long', 'short'],
                                                            ['changed', 'changed'], 'cpu')
                    torch.testing.assert_close(parts['contrastive_loss'], changed['contrastive_loss'], rtol=0, atol=0)
                    self.assertFalse(torch.equal(parts['task_loss'], changed['task_loss']))
                    task = model.forward_loss(images, ['long', 'short'], ['a', 'b'], 'cpu')
                    torch.testing.assert_close(task, parts['task_loss'])
                    parts['total_loss'].backward()
                    for name, p in model.fedpgp_prompt.named_parameters():
                        self.assertTrue(torch.isfinite(p.grad).all(), name)
                        self.assertGreater(p.grad.abs().sum().item(), 0, name)
                    self.assertGreater(checkpoint_calls.call_count, 0)
                    batch = (images, ['long', 'short'], ['a', 'b'])
                    stats = train_fedpgp_vlm(model, [batch, batch], opt, 'cpu')
                self.assertAlmostEqual(stats['total_loss'], stats['task_loss'] + stats['contrastive_loss'], places=5)
                for name, p in model.fedpgp_prompt.named_parameters():
                    self.assertEqual(p.dtype, torch.float32)
                    self.assertFalse(torch.equal(p, before[f'fedpgp_prompt.{name}']), name)
                for name, p in hf.named_parameters():
                    self.assertIsNone(p.grad, name)
                    torch.testing.assert_close(p, frozen[name], rtol=0, atol=0)

    def test_global_and_personal_cached_generation_use_correct_post_image_prompt(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype), torch.no_grad():
                model, images = self.make_model(dtype)
                model.hf_model.eval()
                private = {k: p.clone() for k, p in model.fedpgp_prompt.named_parameters() if k != 'sigma'}
                ids = torch.tensor([[1, -200, 5, 6]])
                mask = torch.ones_like(ids)
                labels = torch.full_like(ids, -100)
                base = model._prepare_multimodal_embeds(ids, mask, labels, torch.stack(images[:1]))
                for global_only in (False, True):
                    if global_only:
                        model._load_fedpgp_state({SHARED_KEY: model.fedpgp_prompt.sigma.clone()}, global_only=True)
                    else:
                        model.load_trainable_state_dict(model.trainable_state_dict())
                    # Four image patches at position 1: insert at 5.
                    prefix = model.fedpgp_prompt(global_only).to(dtype).unsqueeze(0)
                    full = torch.cat([base[0][:, :5], prefix, base[0][:, 5:]], dim=1)
                    attention = torch.ones(full.shape[:2], dtype=torch.long)
                    reference = []
                    for _ in range(4):
                        out = model.hf_model(inputs_embeds=full, attention_mask=attention, use_cache=False)
                        token = out.logits[:, -1].argmax(-1)
                        reference.append(token.item())
                        if token.item() == model.tokenizer.eos_token_id:
                            break
                        full = torch.cat([full, model.hf_model.model.embed_tokens(token[:, None])], dim=1)
                        attention = torch.cat([attention, torch.ones(1, 1, dtype=attention.dtype)], dim=1)
                    seen = []
                    hook = model.hf_model.register_forward_pre_hook(
                        lambda m, args, kwargs: seen.append(kwargs), with_kwargs=True)
                    with patch.object(model, '_build_prompt', return_value='fixture'), \
                            patch('network.VLM.llava_med.tokenizer_image_token', return_value=ids[0]), \
                            patch('network.VLM.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)):
                        actual = model.generate_answers(images[:1], ['q'], 'cpu', max_new_tokens=4)
                    hook.remove()
                    self.assertEqual(actual, [model.tokenizer.decode(reference)])
                    torch.testing.assert_close(seen[0]['inputs_embeds'][:, 5:21], prefix)
                    for name, value in private.items():
                        torch.testing.assert_close(getattr(model.fedpgp_prompt, name), value, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
