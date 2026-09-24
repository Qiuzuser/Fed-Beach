"""Real tiny CLIP+Mistral/LLaVA on CPU; no downloads or GPUs."""
import copy
import importlib.util
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from alg.subflot_vlm import subflot_vlm, PerturbedGradientDescent, train_subflot
from network.subflot_vlm import unit_names, unit_name, is_projector, select_units, candidate_state, load_state
from tests import test_vlm_fullft_integration as fixtures


@unittest.skipUnless(importlib.util.find_spec('llava'), 'requires llava-med environment')
class RealSubFLOTTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def make_model(self, dtype):
        torch.manual_seed(107)
        model, _ = fixtures.RealFullFTGradientTests.make_model(self, dtype, mode='subflot')
        model.tokenizer.pad_token_id, model.tokenizer.eos_token_id = 0, 63
        model.hf_model.generation_config.eos_token_id = 63
        model.tokenizer.batch_decode = lambda rows, **kw: [
            ','.join(str(x) for x in row.tolist() if x not in (0, 1, 63)) for row in rows]
        model._encode_train = self.encoded
        return model, [torch.randn(3, 8, 8, dtype=dtype) for _ in range(2)]

    @staticmethod
    def encoded(q, a):
        ids = torch.tensor([1, -200, 5, 6, 7] if q == 'long' else [1, 3, -200, 9])
        labels = ids.clone()
        labels[:3] = -100
        return ids, labels

    def test_real_sar_updates_only_selected_original_units_and_projector_with_checkpointing(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model, images = self.make_model(dtype)
                reference = copy.deepcopy(model)
                reference.hf_model.gradient_checkpointing_disable()
                initial = {n: p.detach().clone() for n, p in model.hf_model.named_parameters()}
                selected = [unit_names(model)[0], unit_names(model)[3]]
                expected = {n for n in initial if unit_name(n) in selected or is_projector(n)}
                with patch('network.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)):
                    results = []
                    for m in (model, reference):
                        select_units(m, selected)
                        optimizer = PerturbedGradientDescent([p for p in m.parameters() if p.requires_grad], lr=.01, mu=.475)
                        observed = []
                        step = optimizer.step
                        def traced(anchors):
                            observed.append({n for n, p in m.hf_model.named_parameters() if p.grad is not None})
                            return step(anchors)
                        batch = (images, ['long', 'short'], ['a', 'b'])
                        with patch.object(optimizer, 'step', side_effect=traced):
                            results.append(train_subflot(m, [batch, batch], selected, optimizer))
                        self.assertEqual(observed, [expected, expected])
                for metric in ('task_loss', 'sar_loss', 'total_loss'):
                    self.assertEqual(results[0][metric], results[1][metric])
                changed = {n for n, p in model.hf_model.named_parameters() if not torch.equal(p, initial[n])}
                self.assertTrue(changed <= expected)
                self.assertTrue(any(is_projector(n) for n in changed))
                self.assertTrue(all(any(unit_name(n) == u for n in changed) for u in selected))
                self.assertFalse(any('layernorm' in n for n in changed))
                for name, p in model.hf_model.named_parameters():
                    torch.testing.assert_close(p, dict(reference.hf_model.named_parameters())[name], rtol=0, atol=0)
                self.assertTrue(all(p.dtype == dtype for p in model.hf_model.parameters()))
                self.assertFalse(model.hf_model.get_vision_tower().training)

    def test_real_two_client_dispatch_aggregation_and_generation(self):
        from network import llava_med
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model, images = self.make_model(dtype)
                args = SimpleNamespace(n_clients=2, train_sample_counts=[2, 2], local_epochs=1, iters=2,
                    lr=.01, seed=0, subflot_budget_ratio=.2, subflot_client_budgets=None,
                    subflot_mlp_groups=4, subflot_mu=.5, subflot_dynamic_mu=1,
                    subflot_mix_ratio=.5, subflot_lr_decay=1., max_new_tokens=4)
                with patch.object(llava_med, 'build_llava_med', return_value=model), \
                        patch('torch.cuda.device_count', return_value=1):
                    alg = subflot_vlm(args)
                alg._start_memory_tracking = lambda gid: []
                alg._finish_memory_tracking = lambda cid, devices: None
                class Loader(list):
                    dataset = range(2)
                data = [Loader([(images, ['long', 'short'], ['a', 'b'])]) for _ in range(2)]
                with patch('network.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)):
                    for r in range(2):
                        alg.prepare_round(r, data)
                        for cid in range(2):
                            alg.client_train(cid, data[cid], r)
                        alg.server_aggre()
                        alg.validate_training_state(alg.training_state_dict())
                        for cid in range(2):
                            self.assertLessEqual(sum(alg.costs[alg.units.index(u)] for u in alg.selected[cid]), alg.budgets[cid])
                    # Test the personalized dispatch with the same complete
                    # canonical backbone used in production P evaluation.
                    load_state(model, alg.server_adapter)
                    select_units(model, alg.selected[0])
                    load_state(model, alg.client_adapters[0], full=False)
                    model.eval()
                    with torch.no_grad():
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
                                patch('network.llava_med.tokenizer_image_token', return_value=ids[0]):
                            generated = model.generate_answers(images[:1], ['q'], 'cpu', max_new_tokens=4)
                        self.assertEqual(generated, model.tokenizer.batch_decode(torch.tensor([tokens])))
                self.assertGreater(alg.efficiency_snapshot()['communication_bytes'], 0)
                self.assertEqual(set(candidate_state(model)), set(alg.server_adapter))


if __name__ == '__main__':
    unittest.main()
