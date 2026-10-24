"""Real tiny CLIP + Mistral/LLaVA SPIDER, CPU FP32/BF16, no downloads."""
import copy
import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from alg.VLM.spider_vlm import spider_vlm
from network.VLM.spider_vlm import SpiderAdamW, train_spider
from network.VLM.selective_vlm import block_index, is_projector
from tests import test_vlm_fullft_integration as fixtures


@unittest.skipUnless(importlib.util.find_spec('llava'), 'requires llava-med environment')
class RealSpiderTests(unittest.TestCase):
    def setUp(self):
        self.threads = torch.get_num_threads()
        torch.set_num_threads(1)

    def tearDown(self):
        torch.set_num_threads(self.threads)

    def make_model(self, dtype):
        torch.manual_seed(109)
        model, _ = fixtures.RealFullFTGradientTests.make_model(self, dtype, mode='spider')
        model.tokenizer.pad_token_id, model.tokenizer.eos_token_id = 0, 63
        model.hf_model.generation_config.eos_token_id = 63
        model.tokenizer.batch_decode = lambda rows, **kw: [
            ','.join(str(x) for x in row.tolist() if x not in (0, 1, 63)) for row in rows]
        def encode(q, a):
            ids = torch.tensor([1, -200, 5, 6, 7] if q == 'long' else [1, 3, -200, 9])
            labels = ids.clone()
            labels[:3] = -100
            return ids, labels
        model._encode_train = encode
        return model, [torch.randn(3, 8, 8, dtype=dtype) for _ in range(2)]

    def test_real_spider_gradients_updates_and_checkpoint_recomputation(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model, images = self.make_model(dtype)
                reference = copy.deepcopy(model)
                reference.hf_model.gradient_checkpointing_disable()
                initial = {n: p.detach().clone() for n, p in model.hf_model.named_parameters()}
                expected = {n for n in initial if block_index(n) is not None or is_projector(n)}
                batch = (images, ['long', 'short'], ['a', 'b'])
                with patch('network.VLM.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)):
                    results = []
                    for m in (model, reference):
                        observed = set()
                        handles = [p.register_hook(lambda grad, n=n: observed.add(n))
                                   for n, p in m.hf_model.named_parameters() if p.requires_grad]
                        opt = SpiderAdamW(m, m.trainable_state_dict())
                        results.append(train_spider(m, [batch, batch], opt, m._selected_decoder_blocks, lambda step: 1.))
                        for handle in handles:
                            handle.remove()
                        self.assertEqual(observed, expected)
                        # RMSNorm starts as a constant; ranks must stay finite.
                        self.assertTrue(all(torch.isfinite(v).all() for v in opt.ranks.values()))
                self.assertEqual(results[0], results[1])
                changed = {n for n, p in model.hf_model.named_parameters() if not torch.equal(p, initial[n])}
                self.assertTrue(changed <= expected)
                self.assertTrue(any(is_projector(n) for n in changed))
                self.assertTrue(any(block_index(n) is not None for n in changed))
                for name, p in model.hf_model.named_parameters():
                    torch.testing.assert_close(p, dict(reference.hf_model.named_parameters())[name], rtol=0, atol=0)
                self.assertFalse(model.hf_model.get_vision_tower().training)
                self.assertTrue(all(p.dtype == dtype for p in model.hf_model.parameters()))

    def test_real_federated_broadcast_and_generation_without_test_time_mask(self):
        from network.VLM import llava_med
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model, images = self.make_model(dtype)
                args = SimpleNamespace(n_clients=2, train_sample_counts=[2, 2], local_epochs=1,
                    iters=2, lr=2e-4, spider_projector_lr=2e-5, spider_layers=2,
                    spider_max_grad_norm=1., spider_scheduler='linear', warmup_ratio=0.,
                    adam_beta1=.9, adam_beta2=.999, adam_epsilon=1e-8, weight_decay=0.)
                with patch.object(llava_med, 'build_llava_med', return_value=model), \
                        patch('torch.cuda.device_count', return_value=1):
                    alg = spider_vlm(args)
                alg._start_memory_tracking = lambda gid: []
                alg._finish_memory_tracking = lambda cid, devices: None
                class Loader(list):
                    dataset = range(2)
                data = [Loader([(images, ['long', 'short'], ['a', 'b'])]) for _ in range(2)]
                anchor = copy.deepcopy(alg.pretrained_anchor)
                with patch('network.VLM.llava_med.process_images', side_effect=lambda ims, *a: torch.stack(ims)):
                    for r in range(2):
                        alg.prepare_round(r, data)
                        for cid in range(2):
                            alg.client_train(cid, data[cid], r)
                        alg.server_aggre()
                        alg.validate_training_state(alg.training_state_dict())
                    model.load_trainable_state_dict(alg.server_adapter)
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
                                patch('network.VLM.llava_med.tokenizer_image_token', return_value=ids[0]):
                            generated = model.generate_answers(images[:1], ['q'], 'cpu', max_new_tokens=4)
                        self.assertEqual(generated, model.tokenizer.batch_decode(torch.tensor([tokens])))
                for name, value in anchor.items():
                    torch.testing.assert_close(value, alg.pretrained_anchor[name], rtol=0, atol=0)
                    for state in alg.client_adapters:
                        torch.testing.assert_close(state[name], alg.server_adapter[name], rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
