"""Real tiny CLIP+Mistral: C2A gradients, causality and batched KV-cache parity."""
import copy
import importlib.util
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from alg.c2a_vlm import train_c2a_vlm
from network.c2a_vlm import prefix_mask, left_pad_embeddings
from network.feddat_vlm import answer_logits
from tests import test_vlm_fullft_integration as fixtures


@unittest.skipUnless(importlib.util.find_spec('llava'), 'requires llava-med environment')
class RealC2ATests(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.old_threads)

    def make_model(self, dtype):
        torch.manual_seed(67)
        model, _ = fixtures.RealFullFTGradientTests.make_model(self, dtype, mode='c2a')
        model.tokenizer.pad_token_id = 0
        model.tokenizer.eos_token_id = None
        model.tokenizer.batch_decode = lambda rows, **kw: [','.join(str(int(x)) for x in row) for row in rows]
        return model, [torch.randn(3, 8, 8, dtype=dtype) for _ in range(2)]

    @staticmethod
    def prefix(q):
        return torch.tensor([1, -200, 5, 6] if q == 'long' else [1, 3, -200])

    def encoded(self, q, a):
        prefix = self.prefix(q)
        answer = torch.tensor([7, 8] if a == 'a' else [21, 22])
        ids = torch.cat((prefix, answer))
        labels = ids.clone()
        labels[:len(prefix)] = -100
        return ids, labels

    def prepared(self, model, images, answers=('a', 'b')):
        pairs = [self.encoded(q, a) for q, a in zip(('long', 'short'), answers)]
        ids, mask, labels = model._pad_batch(*zip(*pairs))
        return model._prepare_multimodal_embeds(ids, mask, labels, torch.stack(images))

    def test_real_scope_causal_ce_checkpointed_gradients_and_bf16_step(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model, images = self.make_model(dtype)
                hf, hyper = model.hf_model, model.hf_model.model.c2a_hypernet
                self.assertEqual(model.adapter_size, 16)
                self.assertTrue(hf.is_gradient_checkpointing)
                self.assertTrue(all(layer.mlp.hypernetwork is hyper for layer in hf.model.layers))
                trainable = {n: p for n, p in hf.named_parameters() if p.requires_grad}
                frozen = {n: p.detach().clone() for n, p in hf.named_parameters() if not p.requires_grad}
                before = {n: p.detach().clone() for n, p in trainable.items()}
                self.assertTrue(all('.c2a_hypernet.' in n or 'mm_projector' in n for n in trainable))
                for layer in hf.model.layers:
                    layer.self_attn.attention_dropout = .8
                model.set_prompt_training_mode()
                prepared = self.prepared(model, images)
                hyper.set_context(prefix_mask(prepared[1], prepared[2]))
                reference = hf(inputs_embeds=prepared[0], attention_mask=prepared[1], labels=prepared[2], use_cache=False)
                logits, targets = answer_logits(hf, prepared)
                self.assertEqual(targets.tolist(), [7, 8, 21, 22])
                selected = prepared[2][:, 1:].ne(-100)
                torch.testing.assert_close(logits.float(), reference.logits[:, :-1][selected], rtol=0, atol=0)
                torch.testing.assert_close(F.cross_entropy(logits.float(), targets), reference.loss)
                optimizer = torch.optim.AdamW(trainable.values(), lr=3e-4)
                original_step = optimizer.step
                gradients = []
                def observed_step(*a, **kw):
                    gradients.append({n: p.grad.detach().clone() for n, p in trainable.items() if p.grad is not None})
                    return original_step(*a, **kw)
                with patch.object(model, '_encode_train', side_effect=self.encoded), \
                        patch('network.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)), \
                        patch.object(optimizer, 'step', side_effect=observed_step), \
                        patch.object(hf.model, '_gradient_checkpointing_func', wraps=hf.model._gradient_checkpointing_func) as checkpoints:
                    loss, _ = train_c2a_vlm(model, [(images, ['long', 'short'], ['a', 'b'])], optimizer, 'cpu')
                self.assertGreater(checkpoints.call_count, 0)
                self.assertAlmostEqual(loss, reference.loss.item(), places=5)
                self.assertEqual(set(gradients[0]), set(trainable))
                for name, grad in gradients[0].items():
                    self.assertTrue(torch.isfinite(grad).all(), name)
                    self.assertGreater(grad.abs().sum().item(), 0, name)
                for group in ('.c2a_hypernet.', 'mm_projector'):
                    self.assertTrue(any(not torch.equal(p, before[n]) for n, p in trainable.items() if group in n), group)
                for n, p in hf.named_parameters():
                    if n in frozen:
                        self.assertIsNone(p.grad, n)
                        torch.testing.assert_close(p, frozen[n], rtol=0, atol=0)
                    self.assertEqual(p.dtype, torch.float32 if '.c2a_hypernet.' in n else dtype)
                self.assertTrue(all(s['exp_avg'].dtype == torch.float32 for s in optimizer.state.values()))
                self.assertTrue(all(not layer.self_attn.training for layer in hf.model.layers))
                self.assertFalse(hf.get_vision_tower().training)
                self.assertEqual(hyper.phase, 'idle')

    def test_changing_gold_answers_cannot_change_prefix_or_generated_adapters(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype), torch.no_grad():
                model, images = self.make_model(dtype)
                model.eval()
                hf, hyper = model.hf_model, model.hf_model.model.c2a_hypernet
                observed = []
                for answers in (('a', 'a'), ('b', 'b')):
                    em, mask, labels = self.prepared(model, images, answers)
                    context = prefix_mask(mask, labels)
                    hyper.set_context(context, prefill=True)
                    logits = hf(inputs_embeds=em, attention_mask=mask, use_cache=False).logits
                    observed.append((logits[context].clone(), copy.deepcopy(hyper.generated)))
                torch.testing.assert_close(observed[0][0], observed[1][0], rtol=0, atol=0)
                for layer in range(2):
                    for a, b in zip(observed[0][1][layer], observed[1][1][layer]):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                self.assertFalse(torch.equal(observed[0][1][0][0], observed[0][1][1][0]))
                # Changing actual context must alter the generated model.
                em = em.clone()
                em[context] += .5
                hyper.set_context(context, prefill=True)
                hf(inputs_embeds=em, attention_mask=mask, use_cache=False)
                self.assertFalse(torch.equal(observed[0][1][0][0], hyper.generated[0][0]))
                hyper.clear_context()

    def test_batched_cached_generation_matches_full_prefix_recomputation(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype), torch.no_grad():
                model, images = self.make_model(dtype)
                model.eval()
                hf, hyper = model.hf_model, model.hf_model.model.c2a_hypernet
                ids = [self.prefix(q) for q in ('long', 'short')]
                ids, mask, labels = model._pad_batch(ids, [torch.full_like(row, -100) for row in ids])
                em, mask, _ = model._prepare_multimodal_embeds(ids, mask, labels, torch.stack(images))
                em, mask, positions = left_pad_embeddings(em, mask)
                context = mask.bool().clone()
                expected = [[], []]
                for step in range(4):
                    hyper.set_context(context)
                    out = hf(inputs_embeds=em, attention_mask=mask, position_ids=positions, use_cache=False)
                    token = out.logits[:, -1].argmax(-1)
                    for row, value in enumerate(token.tolist()):
                        expected[row].append(value)
                    em = torch.cat((em, hf.model.embed_tokens(token[:, None])), dim=1)
                    mask = torch.cat((mask, torch.ones(2, 1, dtype=mask.dtype)), dim=1)
                    context = torch.cat((context, torch.zeros(2, 1, dtype=torch.bool)), dim=1)
                    positions = (mask.long().cumsum(-1) - 1).clamp_min(0)
                with patch.object(model, '_build_prompt', side_effect=lambda q, **kw: q), \
                        patch('network.llava_med.tokenizer_image_token', side_effect=lambda q, *a, **kw: self.prefix(q)), \
                        patch('network.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)), \
                        patch.object(hyper, 'generate', wraps=hyper.generate) as generated:
                    actual = model.generate_answers(images, ['long', 'short'], 'cpu', max_new_tokens=4)
                self.assertEqual(actual, model.tokenizer.batch_decode(expected))
                self.assertEqual(generated.call_count, 2)  # Once per layer for the entire batch.
                self.assertEqual(hyper.generated, {})
                self.assertEqual(hyper.phase, 'idle')
                # Early completion must not change other rows' adapter context.
                model.tokenizer.eos_token_id = expected[0][0]
                truncated = [row[:row.index(expected[0][0]) + 1] if expected[0][0] in row else row
                             for row in expected]
                with patch.object(model, '_build_prompt', side_effect=lambda q, **kw: q), \
                        patch('network.llava_med.tokenizer_image_token', side_effect=lambda q, *a, **kw: self.prefix(q)), \
                        patch('network.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)):
                    actual = model.generate_answers(images, ['long', 'short'], 'cpu', max_new_tokens=4)
                self.assertEqual(actual, model.tokenizer.batch_decode(truncated))
                self.assertEqual(hyper.phase, 'idle')

    def test_checkpointed_training_matches_no_checkpointing(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model, images = self.make_model(dtype)
                reference = copy.deepcopy(model)
                reference.hf_model.gradient_checkpointing_disable()
                losses = []
                for wrapper in (model, reference):
                    optimizer = torch.optim.AdamW([p for p in wrapper.parameters() if p.requires_grad], lr=3e-4)
                    with patch.object(wrapper, '_encode_train', side_effect=self.encoded), \
                            patch('network.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)):
                        batch = (images, ['long', 'short'], ['a', 'b'])
                        losses.append(train_c2a_vlm(wrapper, [batch, batch], optimizer, 'cpu'))
                self.assertEqual(losses[0], losses[1])
                for key, value in model.trainable_state_dict().items():
                    torch.testing.assert_close(value, reference.trainable_state_dict()[key], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
