"""Real tiny LLaVA: frozen routing, answer alignment, gradients and cache generation."""
import importlib.util
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from alg.VLM.trip_vlm import train_trip_vlm
from network.VLM.trip_vlm import reverse_kl
from tests import test_vlm_fullft_integration as fixtures


@unittest.skipUnless(importlib.util.find_spec('llava'), 'requires llava-med environment')
class RealTRIPTests(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.old_threads)

    def make_model(self, dtype):
        torch.manual_seed(31)
        model, _ = fixtures.RealFullFTGradientTests.make_model(self, dtype, mode='trip')
        model.tokenizer.pad_token_id = 0
        model.tokenizer.eos_token_id = 63
        model.tokenizer.decode = lambda ids, **kw: ','.join(map(str, ids))
        return model, [torch.randn(3, 8, 8, dtype=dtype) for _ in range(2)]

    @staticmethod
    def encoded(q, a):
        ids = torch.tensor([1, -200, 5, 6, 7] if q == 'long' else [1, 3, -200, 9])
        labels = ids.clone()
        labels[:3] = -100
        return ids, labels

    def test_real_answer_kl_alignment_and_prompt_only_bf16_training(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model, images = self.make_model(dtype)
                hf = model.hf_model
                for layer in hf.model.layers:
                    layer.self_attn.attention_dropout = .8
                model.set_prompt_training_mode()
                frozen = {n: p.detach().clone() for n, p in hf.named_parameters()}
                before = model.trip_prompt.experts.detach().clone()
                keys = model.trip_prompt.route_keys.clone()
                pairs = [self.encoded(q, 'a') for q in ('long', 'short')]
                ids, mask, labels = model._pad_batch(*zip(*pairs))
                tower = hf.get_vision_tower().vision_tower
                with torch.no_grad():
                    expected_tokens = tower(torch.stack(images), output_hidden_states=True).last_hidden_state
                with patch.object(tower, 'forward', wraps=tower.forward) as vision_calls, \
                        patch.object(model.trip_prompt, 'route', wraps=model.trip_prompt.route) as routing:
                    prompted, base, weights = model._prepare_trip(ids, mask, labels, torch.stack(images), training=True)
                self.assertEqual(vision_calls.call_count, 1)
                torch.testing.assert_close(routing.call_args.args[0], expected_tokens, rtol=0, atol=0)
                self.assertEqual(expected_tokens.shape, (2, 5, 16))  # CLS plus four patches
                mixture = torch.einsum('bm,mld->bld', weights, model.trip_prompt.experts).to(dtype)
                # Image index 1 / 2 and four projected patches => cuts at 5 / 6.
                for row, cut in enumerate((5, 6)):
                    torch.testing.assert_close(prompted[0][row, cut:cut + 4], mixture[row])
                    self.assertTrue(prompted[2][row, cut:cut + 4].eq(-100).all())
                self.assertEqual(prompted[2].ne(-100).sum().item(), 3)
                self.assertTrue(all(not p.requires_grad for p in hf.parameters()))
                self.assertEqual([n for n, p in model.named_parameters() if p.requires_grad], ['trip_prompt.experts'])
                # Independent full-vocabulary HF reference. Actual implementation
                # projects only answer predictor states and chunks its vocabulary loss.
                reference_logits = []
                for prepared in (prompted, base):
                    em, attention, targets = prepared
                    output = hf(inputs_embeds=em, attention_mask=attention, use_cache=False)
                    selected = targets[:, 1:].ne(-100)
                    reference_logits.append(output.logits[:, :-1][selected].float())
                student_logits, teacher_logits = reference_logits
                target = prompted[2][:, 1:][prompted[2][:, 1:].ne(-100)]
                reference = F.cross_entropy(student_logits, target) + reverse_kl(student_logits, teacher_logits)
                reference_grad = torch.autograd.grad(reference, model.trip_prompt.experts)[0]
                with patch.object(model, '_encode_train', side_effect=self.encoded), \
                        patch('network.VLM.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)), \
                        patch.object(hf.model, '_gradient_checkpointing_func',
                                     wraps=hf.model._gradient_checkpointing_func) as checkpoint_calls:
                    parts = model.forward_trip_objective(images, ['long', 'short'], ['a', 'b'], 'cpu', chunk_tokens=1)
                    torch.testing.assert_close(parts['total_loss'], reference, rtol=1e-5, atol=1e-6)
                    parts['total_loss'].backward()
                    torch.testing.assert_close(model.trip_prompt.experts.grad, reference_grad,
                                               rtol=.05 if dtype == torch.bfloat16 else 1e-4,
                                               atol=2e-5 if dtype == torch.bfloat16 else 1e-7)
                    self.assertGreater(model.trip_prompt.experts.grad.abs().sum().item(), 0)
                    self.assertGreater(checkpoint_calls.call_count, 0)
                    # Official per-round AdamW, FP32 expert masters/moments.
                    opt = torch.optim.AdamW([model.trip_prompt.experts], lr=.0005,
                                             betas=(.9, .98), eps=1e-7, weight_decay=.01)
                    stats = train_trip_vlm(model, [(images, ['long', 'short'], ['a', 'b'])], opt, 'cpu')
                self.assertAlmostEqual(stats['total_loss'], stats['task_loss'] + stats['anchor_loss'], places=5)
                self.assertEqual(model.trip_prompt.experts.dtype, torch.float32)
                self.assertEqual(opt.state[model.trip_prompt.experts]['exp_avg'].dtype, torch.float32)
                self.assertFalse(torch.equal(before, model.trip_prompt.experts))
                torch.testing.assert_close(keys, model.trip_prompt.route_keys, rtol=0, atol=0)
                for name, p in hf.named_parameters():
                    self.assertIsNone(p.grad, name)
                    torch.testing.assert_close(p, frozen[name], rtol=0, atol=0)
                self.assertFalse(hf.model.mm_projector.training)
                self.assertTrue(all(not layer.self_attn.training for layer in hf.model.layers))

    def test_greedy_generation_matches_full_prefix_and_routes_only_once(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype), torch.no_grad():
                model, images = self.make_model(dtype)
                model.eval()
                ids = torch.tensor([[1, -200, 5, 6]])
                labels = torch.full_like(ids, -100)
                prepared, base, weights = model._prepare_trip(ids, torch.ones_like(ids), labels,
                                                             torch.stack(images[:1]), training=False)
                mixture = torch.einsum('bm,mld->bld', weights, model.trip_prompt.experts).to(dtype)
                full = torch.cat((base[0][:, :5], mixture, base[0][:, 5:]), dim=1)
                torch.testing.assert_close(prepared[0], full)
                mask = torch.ones(full.shape[:2], dtype=torch.long)
                reference = []
                for _ in range(4):
                    output = model.hf_model(inputs_embeds=full, attention_mask=mask, use_cache=False)
                    token = output.logits[:, -1].argmax(-1)
                    reference.append(token.item())
                    if token.item() == model.tokenizer.eos_token_id:
                        break
                    full = torch.cat((full, model.hf_model.model.embed_tokens(token[:, None])), dim=1)
                    mask = torch.cat((mask, torch.ones(1, 1, dtype=mask.dtype)), dim=1)
                with patch.object(model, '_build_prompt', return_value='fixture'), \
                        patch('network.VLM.llava_med.tokenizer_image_token', return_value=ids[0]), \
                        patch('network.VLM.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)), \
                        patch.object(model.trip_prompt, 'route', wraps=model.trip_prompt.route) as router:
                    actual = model.generate_answers(images[:1], ['q'], 'cpu', max_new_tokens=4)
                self.assertEqual(actual, [model.tokenizer.decode(reference)])
                self.assertEqual(router.call_count, 1)
                self.assertFalse(router.call_args.args[1])  # inference capacity


if __name__ == '__main__':
    unittest.main()
