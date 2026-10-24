"""Real tiny LLaVA prompt gradients, padding, BF16 and cached generation on CPU."""
import importlib.util
import unittest
from unittest.mock import patch

import torch

from tests import test_vlm_fullft_integration as fixtures
from util.vlm.training import train_vlm


@unittest.skipUnless(importlib.util.find_spec('llava'), 'requires llava-med environment')
class RealPromptFLTests(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.old_threads)

    def model_and_data(self, dtype):
        torch.manual_seed(19)
        wrapper, _ = fixtures.RealFullFTGradientTests.make_model(self, dtype, mode='prompt')
        wrapper.tokenizer.pad_token_id = 0
        wrapper.tokenizer.eos_token_id = 63
        wrapper.tokenizer.decode = lambda ids, **kwargs: ','.join(map(str, ids))
        images = [torch.randn(3, 8, 8, dtype=dtype) for _ in range(2)]
        return wrapper, images

    @staticmethod
    def encoded(q, a):
        ids = torch.tensor([1, -200, 5, 6, 7] if q == 'long' else [1, -200, 8, 9])
        labels = ids.clone()
        labels[:3] = -100
        return ids, labels

    def test_prompt_only_gradient_with_frozen_dropout_and_activation_checkpointing(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model, images = self.model_and_data(dtype)
                hf = model.hf_model
                frozen = {n: p.detach().clone() for n, p in hf.named_parameters()}
                # Make an accidental train() on frozen attention observable.
                for layer in hf.model.layers:
                    layer.self_attn.attention_dropout = .7
                model.set_prompt_training_mode()
                self.assertTrue(hf.model.training)
                self.assertTrue(hf.model.gradient_checkpointing)
                self.assertTrue(all(not layer.training and not layer.self_attn.training
                                    for layer in hf.model.layers))
                self.assertFalse(hf.model.mm_projector.training)
                self.assertFalse(hf.get_vision_tower().training)
                self.assertEqual([n for n, p in model.named_parameters() if p.requires_grad],
                                 ['prompt_embeddings'])
                initial = model.prompt_embeddings.detach().clone()
                opt = torch.optim.SGD([model.prompt_embeddings], lr=1e-5,
                                      momentum=.9, weight_decay=5e-4)
                captured = []
                def check_prompt(module, args, kwargs):
                    embeds, mask, labels = (kwargs['inputs_embeds'], kwargs['attention_mask'], kwargs['labels'])
                    self.assertEqual(embeds.dtype, dtype)
                    self.assertTrue((labels[:, :16] == -100).all())
                    self.assertTrue((mask[:, :16] == 1).all())
                    self.assertEqual((labels != -100).sum().item(), 3)
                    self.assertEqual(mask[0].sum() - mask[1].sum(), 1)
                    captured.append(embeds.detach().clone())
                handle = hf.register_forward_pre_hook(check_prompt, with_kwargs=True)
                with patch.object(model, '_encode_train', side_effect=self.encoded), \
                        patch('network.VLM.llava_med.process_images', side_effect=lambda ims, *args: torch.stack(ims)), \
                        patch.object(hf.model, '_gradient_checkpointing_func',
                                     wraps=hf.model._gradient_checkpointing_func) as checkpoint_calls:
                    first = model.forward_loss(images, ['long', 'short'], ['a', 'b'], 'cpu')
                    second = model.forward_loss(images, ['long', 'short'], ['a', 'b'], 'cpu')
                    torch.testing.assert_close(first, second, rtol=0, atol=0)
                    first.backward()
                    self.assertTrue(torch.isfinite(model.prompt_embeddings.grad).all())
                    self.assertGreater(model.prompt_embeddings.grad.abs().sum().item(), 0)
                    self.assertGreater(checkpoint_calls.call_count, 0)
                    batch = (images, ['long', 'short'], ['a', 'b'])
                    loss, _ = train_vlm(model, [batch, batch], opt, 'cpu',
                                        max_grad_norm=float('inf'), error_if_nonfinite=True)
                handle.remove()
                self.assertGreater(loss, 0)
                self.assertEqual(model.prompt_embeddings.dtype, torch.float32)
                self.assertFalse(torch.equal(model.prompt_embeddings, initial))
                self.assertEqual(opt.state[model.prompt_embeddings]['momentum_buffer'].dtype, torch.float32)
                self.assertTrue(captured)
                for n, p in hf.named_parameters():
                    self.assertIsNone(p.grad, n)
                    torch.testing.assert_close(p, frozen[n], rtol=0, atol=0)

    def test_prompt_cached_generation_matches_full_sequence_reference(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype), torch.no_grad():
                model, images = self.model_and_data(dtype)
                hf = model.hf_model
                hf.eval()
                ids = torch.tensor([[1, -200, 5, 6]])
                labels = torch.full_like(ids, -100)
                embeds, mask, labs = model._prepare_multimodal_embeds(
                    ids, torch.ones_like(ids), labels, torch.stack(images[:1]))
                full, mask, _ = model._prepend_prompt(embeds, mask, labs)
                logits = hf(inputs_embeds=full, attention_mask=mask, use_cache=False).logits[:, -1]
                without = hf(inputs_embeds=embeds, attention_mask=torch.ones(embeds.shape[:2]),
                             use_cache=False).logits[:, -1]
                self.assertFalse(torch.equal(logits, without))
                reference = []
                # Independent reference: recompute the entire prefix each token.
                for _ in range(5):
                    out = hf(inputs_embeds=full, attention_mask=mask, use_cache=False)
                    token = out.logits[:, -1].argmax(-1)
                    reference.append(token.item())
                    if token.item() == model.tokenizer.eos_token_id:
                        break
                    full = torch.cat([full, hf.model.embed_tokens(token[:, None])], dim=1)
                    mask = torch.cat([mask, torch.ones(1, 1, dtype=mask.dtype)], dim=1)
                seen = []
                hook = hf.register_forward_pre_hook(lambda module, args, kwargs: seen.append(kwargs),
                                                    with_kwargs=True)
                with patch.object(model, '_build_prompt', return_value='fixture'), \
                        patch('network.VLM.llava_med.tokenizer_image_token', return_value=ids[0]), \
                        patch('network.VLM.llava_med.process_images', side_effect=lambda ims, *args: torch.stack(ims)):
                    actual = model.generate_answers(images[:1], ['q'], 'cpu', max_new_tokens=5)
                    self.assertEqual(actual, [model.tokenizer.decode(reference)])
                    self.assertEqual(model.generate_answers(images[:1], ['q'], 'cpu', max_new_tokens=0), [''])
                hook.remove()
                torch.testing.assert_close(seen[0]['inputs_embeds'][:, :16],
                                           model.prompt_embeddings.to(dtype).unsqueeze(0))
                self.assertTrue(all(call.get('past_key_values') is not None for call in seen[1:]))


if __name__ == '__main__':
    unittest.main()
