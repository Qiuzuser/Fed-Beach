"""Real tiny LLaVA selective tuning: causal VQA, original block gradients, BF16."""
import copy
import importlib.util
import unittest
from unittest.mock import patch

import torch

from alg.VLM.selectivelayer_vlm import probe_layers, train_selected
from network.VLM.selective_vlm import select_blocks, block_index, is_projector, candidate_state, load_candidate_state
from tests import test_vlm_fullft_integration as fixtures


@unittest.skipUnless(importlib.util.find_spec('llava'), 'requires llava-med environment')
class RealSelectiveLayerTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def make_model(self, dtype):
        torch.manual_seed(92)
        model, _ = fixtures.RealFullFTGradientTests.make_model(self, dtype, mode='selective')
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

    def test_probe_all_blocks_without_updates_then_tune_only_chosen_block_and_full_projector(self):
        for dtype in (torch.float32, torch.bfloat16):
            for chosen in (0, 1):
                with self.subTest(dtype=dtype, chosen=chosen):
                    model, images = self.make_model(dtype)
                    hf = model.hf_model
                    initial = {n: p.detach().clone() for n, p in hf.named_parameters()}
                    names_before = set(initial)
                    batch = (images, ['long', 'short'], ['a', 'b'])
                    with patch.object(model, '_encode_train', side_effect=self.encoded), \
                            patch('network.VLM.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)):
                        scores, stats = probe_layers(model, [batch, batch])
                        self.assertEqual((stats['batches'], stats['samples']), (2, 4))
                        self.assertTrue(all(score > 0 for score in scores))
                        for name, p in hf.named_parameters():
                            torch.testing.assert_close(p, initial[name], rtol=0, atol=0)
                            self.assertIsNone(p.grad)
                        select_blocks(model, [chosen])
                        params = [p for p in model.parameters() if p.requires_grad]
                        opt = torch.optim.SGD(params, lr=.01)
                        gradients = []
                        step = opt.step
                        def observed(*a, **kw):
                            gradients.append({n: p.grad.detach().float().clone() for n, p in hf.named_parameters() if p.grad is not None})
                            return step(*a, **kw)
                        with patch.object(opt, 'step', side_effect=observed), \
                                patch.object(hf.model, '_gradient_checkpointing_func', wraps=hf.model._gradient_checkpointing_func) as checkpoint:
                            loss, _ = train_selected(model, [batch, batch], [chosen], opt)
                        self.assertGreater(checkpoint.call_count, 0)
                    self.assertTrue(torch.isfinite(torch.tensor(loss)))
                    self.assertEqual(len(gradients), 2)
                    expected = {n for n in initial if block_index(n) == chosen or is_projector(n)}
                    for grads in gradients:
                        self.assertEqual(set(grads), expected)
                        self.assertTrue(any('input_layernorm' in n for n in grads))
                        self.assertGreater(sum(g.abs().sum() for g in grads.values()), 0)
                    changed = {n for n, p in hf.named_parameters() if not torch.equal(p, initial[n])}
                    self.assertTrue(changed <= expected)
                    self.assertTrue(any(block_index(n) == chosen for n in changed))
                    self.assertTrue(any(is_projector(n) for n in changed))
                    self.assertEqual(set(dict(hf.named_parameters())), names_before)  # No added modules.
                    self.assertTrue(all(p.dtype == dtype for p in hf.parameters()))
                    self.assertFalse(hf.get_vision_tower().training)
                    self.assertFalse(hf.model.layers[1 - chosen].training)

    def test_activation_checkpoint_training_matches_without_checkpointing(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model, images = self.make_model(dtype)
                reference = copy.deepcopy(model)
                reference.hf_model.gradient_checkpointing_disable()
                results = []
                for m in (model, reference):
                    select_blocks(m, [0])
                    opt = torch.optim.SGD([p for p in m.parameters() if p.requires_grad], lr=.01)
                    with patch.object(m, '_encode_train', side_effect=self.encoded), \
                            patch('network.VLM.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)):
                        batch = (images, ['long', 'short'], ['a', 'b'])
                        results.append(train_selected(m, [batch, batch], [0], opt))
                self.assertEqual(results[0], results[1])
                for key, p in model.hf_model.named_parameters():
                    torch.testing.assert_close(p, dict(reference.hf_model.named_parameters())[key], rtol=0, atol=0)

    def test_global_state_restores_unselected_weights_and_generation_matches_full_prefix(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype), torch.no_grad():
                model, images = self.make_model(dtype)
                # Represents accumulated server updates to different layers on
                # earlier rounds; the currently selected set does not filter loading.
                state = candidate_state(model)
                for key, value in state.items():
                    if block_index(key) == 1:
                        value.add_(.025)
                select_blocks(model, [0])
                load_candidate_state(model, state)
                for name, p in model.hf_model.named_parameters():
                    if name in state:
                        torch.testing.assert_close(p, state[name], rtol=0, atol=0)
                model.eval()
                ids = torch.tensor([[1, -200, 5, 6]])
                embeddings, mask, _ = model._prepare_multimodal_embeds(
                    ids, torch.ones_like(ids), torch.full_like(ids, -100), torch.stack(images[:1]))
                tokens = []
                for _ in range(4):
                    output = model.hf_model(inputs_embeds=embeddings, attention_mask=mask, use_cache=False)
                    token = output.logits[:, -1].argmax(-1)
                    tokens.append(token.item())
                    if token.item() == 63:
                        break
                    embeddings = torch.cat((embeddings, model.hf_model.model.embed_tokens(token[:, None])), dim=1)
                    mask = torch.cat((mask, torch.ones(1, 1, dtype=mask.dtype)), dim=1)
                with patch.object(model, '_build_prompt', return_value='fixture'), \
                        patch('network.VLM.llava_med.tokenizer_image_token', return_value=ids[0]), \
                        patch('network.VLM.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)):
                    generated = model.generate_answers(images[:1], ['q'], 'cpu', max_new_tokens=4)
                self.assertEqual(generated, model.tokenizer.batch_decode(torch.tensor([tokens])))


if __name__ == '__main__':
    unittest.main()
