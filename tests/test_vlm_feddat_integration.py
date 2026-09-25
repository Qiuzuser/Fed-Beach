"""Real tiny LLaVA: answer alignment, alternating BF16 updates and generation."""
import copy
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from alg.feddat_vlm import feddat_vlm, feddat_scheduler, train_feddat_vlm
from network.feddat_vlm import answer_logits
from tests import test_vlm_fullft_integration as fixtures


@unittest.skipUnless(importlib.util.find_spec('llava'), 'requires llava-med environment')
class RealFedDATTests(unittest.TestCase):
    def setUp(self):
        self.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.old_threads)

    def make_model(self, dtype):
        torch.manual_seed(41)
        model, _ = fixtures.RealFullFTGradientTests.make_model(self, dtype, mode='feddat')
        model.tokenizer.pad_token_id = 0
        model.tokenizer.eos_token_id = 63
        model.hf_model.generation_config.eos_token_id = 63
        model.tokenizer.batch_decode = lambda rows, **kw: [
            ','.join(str(x) for x in row.tolist() if x not in (0, 1, 63)) for row in rows]
        return model, [torch.randn(3, 8, 8, dtype=dtype) for _ in range(2)]

    @staticmethod
    def encoded(q, a):
        ids = torch.tensor([1, -200, 5, 6, 7] if q == 'long' else [1, 3, -200, 9])
        labels = ids.clone()
        labels[:3] = -100
        return ids, labels

    @staticmethod
    def optimizer(model):
        # Use the production named decay groups; no CUDA algorithm constructor.
        alg = SimpleNamespace(gpu_models={0: model}, args=SimpleNamespace(lr=1e-4, weight_decay=.01))
        return feddat_vlm._make_optimizer(alg, [p for p in model.parameters() if p.requires_grad])

    def test_causal_answer_alignment_and_frozen_scope_with_two_stage_bf16_training(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model, images = self.make_model(dtype)
                hf = model.hf_model
                self.assertEqual(model.adapter_size, 2)  # Actual hidden32 / official reduction16.
                self.assertTrue(hf.is_gradient_checkpointing)
                trainable = {n: p for n, p in hf.named_parameters() if p.requires_grad}
                frozen = {n: p.detach().clone() for n, p in hf.named_parameters() if not p.requires_grad}
                before = {n: p.detach().clone() for n, p in trainable.items()}
                self.assertTrue(all('mm_projector' in n or '.adapter_s.' in n or '.adapter_c.' in n for n in trainable))
                for layer in hf.model.layers:
                    layer.self_attn.attention_dropout = .8  # Frozen dropout must remain disabled.
                model.set_prompt_training_mode()
                pairs = [self.encoded(q, 'a') for q in ('long', 'short')]
                ids, mask, labels = model._pad_batch(*zip(*pairs))
                for mode in ('global', 'personal'):
                    model._set_feddat_mode(mode)
                    prepared = model._prepare_multimodal_embeds(ids, mask, labels, torch.stack(images))
                    em, attn, targets = prepared
                    reference = hf(inputs_embeds=em, attention_mask=attn, labels=targets, use_cache=False)
                    logits, answer_targets = answer_logits(hf, prepared)
                    self.assertEqual(answer_targets.tolist(), [6, 7, 9])
                    selected = targets[:, 1:].ne(-100) & attn[:, 1:].bool()
                    # Selecting tokens before lm_head changes the GEMM shape;
                    # equivalent FP32 products can differ by rounding.
                    torch.testing.assert_close(logits.float(), reference.logits[:, :-1][selected],
                                               rtol=1e-5, atol=1e-7)
                    torch.testing.assert_close(F.cross_entropy(logits.float(), answer_targets), reference.loss)
                    # Labels at the current answer embedding predict the NEXT token,
                    # so including them would demonstrably produce different logits.
                    wrong = reference.logits[:, 1:][selected]
                    self.assertFalse(torch.equal(logits.float(), wrong))
                optimizer = self.optimizer(model)
                scheduler = feddat_scheduler(optimizer, 2)
                gradients = []
                original_step = optimizer.step
                def observed_step(*args, **kw):
                    gradients.append({n: p.grad.detach().float().clone() for n, p in trainable.items() if p.grad is not None})
                    return original_step(*args, **kw)
                with patch.object(model, '_encode_train', side_effect=self.encoded), \
                        patch('network.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)), \
                        patch.object(optimizer, 'step', side_effect=observed_step), \
                        patch.object(hf.model, '_gradient_checkpointing_func', wraps=hf.model._gradient_checkpointing_func) as calls:
                    batch = (images, ['long', 'short'], ['a', 'b'])
                    parts = train_feddat_vlm(model, [batch, batch], optimizer, scheduler, 'cpu')
                self.assertGreater(calls.call_count, 0)
                self.assertEqual(len(gradients), 4)
                for i, grads in enumerate(gradients):
                    active = '.adapter_s.' if i % 2 == 0 else '.adapter_c.'
                    self.assertEqual(set(grads), {n for n in trainable if active in n or 'mm_projector' in n})
                    for group in (active, 'mm_projector'):
                        self.assertGreater(sum(g.abs().sum().item() for n, g in grads.items() if group in n), 0)
                for group in ('.adapter_s.', '.adapter_c.', 'mm_projector'):
                    self.assertTrue(any(not torch.equal(p, before[n]) for n, p in trainable.items() if group in n), group)
                for n, p in hf.named_parameters():
                    if n in frozen:
                        self.assertIsNone(p.grad, n)
                        torch.testing.assert_close(p, frozen[n], rtol=0, atol=0)
                    self.assertEqual(p.dtype, dtype)
                for state in optimizer.state.values():
                    self.assertEqual(state['exp_avg'].dtype, torch.float32)
                    self.assertEqual(state['exp_avg_sq'].dtype, torch.float32)
                self.assertTrue(all(not layer.self_attn.training for layer in hf.model.layers))
                self.assertFalse(hf.get_vision_tower().training)
                self.assertAlmostEqual(parts['total_loss'], parts['shared_loss'] + parts['personal_loss'], places=5)

    def test_checkpointed_alternating_updates_match_without_checkpointing(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model, images = self.make_model(dtype)
                reference = copy.deepcopy(model)
                reference.hf_model.gradient_checkpointing_disable()
                results = []
                for m in (model, reference):
                    opt = self.optimizer(m)
                    scheduler = feddat_scheduler(opt, 2, warmup_ratio=0)
                    with patch.object(m, '_encode_train', side_effect=self.encoded), \
                            patch('network.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)):
                        batch = (images, ['long', 'short'], ['a', 'b'])
                        results.append(train_feddat_vlm(m, [batch, batch], opt, scheduler, 'cpu'))
                for key, value in model.trainable_state_dict().items():
                    torch.testing.assert_close(value, reference.trainable_state_dict()[key], rtol=0, atol=0)
                self.assertEqual(results[0], results[1])

    def test_global_and_personal_generation_and_eval_ce_use_same_branch(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype), torch.no_grad():
                model, images = self.make_model(dtype)
                model.eval()
                # Distinguish the DAT branch from h+As+Ac and stale mode choices.
                for layer in model.hf_model.model.layers:
                    layer.mlp.adapter_c.up.bias.copy_(torch.linspace(-.2, .2, 32))
                    layer.mlp.adapter_s_hat.up.bias.copy_(torch.linspace(.1, -.1, 32))
                ids = torch.tensor([[1, -200, 5, 6]])
                for mode in ('global', 'personal'):
                    model._feddat_infer_mode = mode
                    model._set_feddat_mode(mode)
                    labels = torch.full_like(ids, -100)
                    embeds, mask, _ = model._prepare_multimodal_embeds(ids, torch.ones_like(ids), labels, torch.stack(images[:1]))
                    reference_tokens = []
                    for _ in range(4):
                        result = model.hf_model(inputs_embeds=embeds, attention_mask=mask, use_cache=False)
                        token = result.logits[:, -1].argmax(-1)
                        reference_tokens.append(token.item())
                        if token.item() == 63:
                            break
                        embeds = torch.cat((embeds, model.hf_model.model.embed_tokens(token[:, None])), dim=1)
                        mask = torch.cat((mask, torch.ones(1, 1, dtype=mask.dtype)), dim=1)
                    model._set_feddat_mode('personal' if mode == 'global' else 'global')
                    with patch.object(model, '_build_prompt', return_value='fixture'), \
                            patch.object(model, '_encode_train', side_effect=self.encoded), \
                            patch('network.llava_med.tokenizer_image_token', return_value=ids[0]), \
                            patch('network.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)):
                        generated = model.generate_answers(images[:1], ['q'], 'cpu', max_new_tokens=4)
                        expected = model.tokenizer.batch_decode(torch.tensor([reference_tokens]))
                        self.assertEqual(generated, expected)
                        loss = model.forward_loss(images, ['long', 'short'], ['a', 'b'], 'cpu')
                        logits, targets = model.forward_feddat_logits(model.prepare_feddat_batch(images, ['long', 'short'], ['a', 'b']))
                    torch.testing.assert_close(loss, F.cross_entropy(logits.float(), targets))
                    self.assertTrue(all(layer.mlp._mode == mode for layer in model.hf_model.model.layers))


if __name__ == '__main__':
    unittest.main()
