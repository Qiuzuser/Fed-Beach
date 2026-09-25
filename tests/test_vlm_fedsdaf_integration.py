"""Real tiny CLIP/Mistral: FedSDAF BF16 training, causal masking and generation."""
import copy
import importlib.util
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from alg.fedsdaf_vlm import ScaffoldSGD, train_fedsdaf_vlm
from network.feddat_vlm import answer_logits
from network.fedsdaf_vlm import is_shared, is_private, set_phase, start_round
from tests import test_vlm_fullft_integration as fixtures


@unittest.skipUnless(importlib.util.find_spec('llava'), 'requires llava-med environment')
class RealFedSDAFTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def make_model(self, dtype):
        torch.manual_seed(13)
        model, _ = fixtures.RealFullFTGradientTests.make_model(self, dtype, mode='fedsdaf')
        model.tokenizer.pad_token_id, model.tokenizer.eos_token_id = 0, 63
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
        params = [p for p in model.parameters() if p.requires_grad]
        return ScaffoldSGD(params, lr=.001, momentum=.9, weight_decay=.0005)

    def test_real_bf16_gradients_scope_causal_logits_and_alternating_updates(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model, images = self.make_model(dtype)
                self.assertEqual(model.adapter_size, 8)  # hidden32 / source reduction4.
                hf = model.hf_model
                self.assertTrue(hf.is_gradient_checkpointing)
                for layer in hf.model.layers:
                    layer.self_attn.attention_dropout = .8
                model.set_prompt_training_mode()
                start_round(hf.model)
                trainable = {n: p for n, p in hf.named_parameters() if p.requires_grad}
                frozen = {n: p.detach().clone() for n, p in hf.named_parameters() if not p.requires_grad}
                initial = {n: p.detach().clone() for n, p in trainable.items()}
                pairs = [self.encoded(q, 'a') for q in ('long', 'short')]
                ids, mask, labels = model._pad_batch(*zip(*pairs))
                for mode in ('global', 'dual', 'personal'):
                    set_phase(hf.model, mode)
                    prepared = model._prepare_multimodal_embeds(ids, mask, labels, torch.stack(images))
                    em, attn, targets = prepared
                    reference = hf(inputs_embeds=em, attention_mask=attn, labels=targets, use_cache=False)
                    logits, selected_targets = answer_logits(hf, prepared)
                    selected = targets[:, 1:].ne(-100) & attn[:, 1:].bool()
                    self.assertEqual(selected_targets.tolist(), [6, 7, 9])
                    # Selecting tokens before lm_head changes the GEMM shape;
                    # equivalent FP32 products can differ by rounding.
                    torch.testing.assert_close(logits.float(), reference.logits[:, :-1][selected],
                                               rtol=1e-5, atol=1e-7)
                    torch.testing.assert_close(F.cross_entropy(logits.float(), selected_targets), reference.loss)
                    changed_ids = ids.clone()
                    changed_ids[0, 3:] = torch.tensor([22, 23])
                    changed = model._prepare_multimodal_embeds(changed_ids, mask, labels, torch.stack(images))
                    new_logits, _ = answer_logits(hf, changed)
                    # First answer prediction never sees the gold answer being predicted.
                    torch.testing.assert_close(new_logits[0], logits[0], rtol=0, atol=0)
                opt = self.optimizer(model)
                gradients = []
                step = opt.step
                def observed(*a, **kw):
                    gradients.append({n: p.grad.detach().float().clone() for n, p in trainable.items() if p.grad is not None})
                    return step(*a, **kw)
                with patch.object(model, '_encode_train', side_effect=self.encoded), \
                        patch('network.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)), \
                        patch.object(opt, 'step', side_effect=observed), \
                        patch.object(hf.model, '_gradient_checkpointing_func', wraps=hf.model._gradient_checkpointing_func) as checkpoint:
                    batch = (images, ['long', 'short'], ['a', 'b'])
                    train_fedsdaf_vlm(model, [batch, batch], opt, [None] * len(trainable))
                self.assertGreater(checkpoint.call_count, 0)
                self.assertEqual(len(gradients), 4)
                for i, grads in enumerate(gradients):
                    active = is_shared if i % 2 == 0 else is_private
                    self.assertEqual(set(grads), {n for n in trainable if active(n)})
                    self.assertGreater(sum(g.abs().sum().item() for g in grads.values()), 0)
                for group in ('mm_projector', '.sdaf_invariant.', '.sdaf_aware.'):
                    self.assertTrue(any(not torch.equal(p, initial[n]) for n, p in trainable.items() if group in n), group)
                for name, p in hf.named_parameters():
                    if name in frozen:
                        torch.testing.assert_close(p, frozen[name], rtol=0, atol=0)
                        self.assertIsNone(p.grad)
                    self.assertEqual(p.dtype, dtype)
                self.assertTrue(all(s['momentum_buffer'].dtype == torch.float32 for s in opt.state.values()))
                self.assertFalse(hf.get_vision_tower().training)
                self.assertTrue(all(not l.self_attn.training for l in hf.model.layers))

    def test_activation_checkpoint_updates_match_noncheckpointed_model(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model, images = self.make_model(dtype)
                reference = copy.deepcopy(model)
                reference.hf_model.gradient_checkpointing_disable()
                results = []
                for m in (model, reference):
                    start_round(m.hf_model.model)
                    opt = self.optimizer(m)
                    with patch.object(m, '_encode_train', side_effect=self.encoded), \
                            patch('network.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)):
                        batch = (images, ['long', 'short'], ['a', 'b'])
                        results.append(train_fedsdaf_vlm(m, [batch, batch], opt,
                                                        [None] * len(opt.param_groups[0]['params'])))
                self.assertEqual(results[0], results[1])
                for key, value in model.trainable_state_dict().items():
                    torch.testing.assert_close(value, reference.trainable_state_dict()[key], rtol=0, atol=0)

    def test_generation_and_eval_ce_use_broadcast_shared_or_private_branches(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype), torch.no_grad():
                model, images = self.make_model(dtype)
                model.eval()
                for layer in model.hf_model.model.layers:
                    layer.mlp.sdaf_aware.up.bias.copy_(torch.linspace(-.4, .4, 32))
                    # Round-start snapshot is NEVER used for G/P/U inference.
                    for p in layer.mlp.sdaf_hat.parameters():
                        p.fill_(float('nan'))
                ids = torch.tensor([[1, -200, 5, 6]])
                for mode in ('global', 'personal'):
                    model._sdaf_infer_mode = mode
                    set_phase(model.hf_model.model, mode)
                    labels = torch.full_like(ids, -100)
                    embeds, mask, _ = model._prepare_multimodal_embeds(ids, torch.ones_like(ids), labels, torch.stack(images[:1]))
                    tokens = []
                    for _ in range(4):
                        output = model.hf_model(inputs_embeds=embeds, attention_mask=mask, use_cache=False)
                        self.assertTrue(torch.isfinite(output.logits).all())
                        token = output.logits[:, -1].argmax(-1)
                        tokens.append(token.item())
                        if token.item() == 63:
                            break
                        embeds = torch.cat((embeds, model.hf_model.model.embed_tokens(token[:, None])), dim=1)
                        mask = torch.cat((mask, torch.ones(1, 1, dtype=mask.dtype)), dim=1)
                    set_phase(model.hf_model.model, 'dual')  # Ensure public entry switches it.
                    with patch.object(model, '_build_prompt', return_value='fixture'), \
                            patch.object(model, '_encode_train', side_effect=self.encoded), \
                            patch('network.llava_med.tokenizer_image_token', return_value=ids[0]), \
                            patch('network.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)):
                        generated = model.generate_answers(images[:1], ['q'], 'cpu', max_new_tokens=4)
                        self.assertEqual(generated, model.tokenizer.batch_decode(torch.tensor([tokens])))
                        loss = model.forward_loss(images, ['long', 'short'], ['a', 'b'], 'cpu')
                        logits, targets = model.forward_feddat_logits(model.prepare_feddat_batch(images, ['long', 'short'], ['a', 'b']))
                    torch.testing.assert_close(loss, F.cross_entropy(logits.float(), targets))
                    self.assertTrue(torch.isfinite(loss))
                    self.assertTrue(all(l.mlp.phase == mode for l in model.hf_model.model.layers))


if __name__ == '__main__':
    unittest.main()
