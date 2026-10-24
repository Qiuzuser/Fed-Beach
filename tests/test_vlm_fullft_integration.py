"""Tiny real LLaVA/CLIP CPU test, run with the llava-med Python environment.

No downloads, pretrained checkpoints, datasets or GPU allocations are used.
"""

import importlib.util
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn


@unittest.skipUnless(importlib.util.find_spec('llava'), 'requires the llava-med environment')
class RealFullFTGradientTests(unittest.TestCase):
    def make_model(self, dtype, mode='fullft'):
        from transformers import CLIPVisionConfig, CLIPVisionModel
        from llava.model.language_model.llava_mistral import (
            LlavaMistralConfig, LlavaMistralForCausalLM,
        )
        from llava.model.multimodal_encoder.clip_encoder import CLIPVisionTower
        from network.VLM.llava_med import LLaVAMedModel

        cfg = LlavaMistralConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
            max_position_embeddings=128, pad_token_id=0, use_cache=False,
        )
        hf = LlavaMistralForCausalLM(cfg)
        tower = CLIPVisionTower.__new__(CLIPVisionTower)
        nn.Module.__init__(tower)
        tower.is_loaded = True
        tower.select_layer, tower.select_feature = -2, 'patch'
        tower.image_processor = object()
        tower.vision_tower = CLIPVisionModel(CLIPVisionConfig(
            hidden_size=16, intermediate_size=32, num_hidden_layers=3,
            num_attention_heads=4, image_size=8, patch_size=4,
        ))
        hf.model.vision_tower = tower
        hf.model.mm_projector = nn.Sequential(nn.Linear(16, 32), nn.GELU(), nn.Linear(32, 32))
        hf.to(dtype=dtype)
        tokenizer = SimpleNamespace(pad_token='<pad>')
        with patch('network.VLM.llava_med.AutoConfig.from_pretrained', return_value=cfg), \
                patch('network.VLM.llava_med.LlavaMistralForCausalLM.from_pretrained', return_value=hf), \
                patch('network.VLM.llava_med.AutoTokenizer.from_pretrained', return_value=tokenizer):
            wrapper = LLaVAMedModel('unused', mode=mode, torch_dtype=dtype,
                                   gradient_checkpointing=True)
        return wrapper, CLIPVisionTower.forward

    def test_real_causal_loss_updates_all_three_components_with_checkpointing(self):
        previous_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        try:
            for dtype in (torch.float32, torch.bfloat16):
                with self.subTest(dtype=dtype):
                    torch.manual_seed(9)
                    wrapper, frozen_forward = self.make_model(dtype)
                    hf = wrapper.hf_model
                    images = torch.randn(2, 3, 8, 8, dtype=dtype)
                    tower = hf.get_vision_tower()
                    hf.eval()
                    expected = frozen_forward(tower, images)
                    with torch.no_grad():
                        torch.testing.assert_close(tower(images), expected)
                    hf.train()
                    self.assertTrue(hf.is_gradient_checkpointing)
                    self.assertTrue(tower.vision_tower.is_gradient_checkpointing)
                    ids = torch.tensor([[1, -200, 5, 6, 7], [1, -200, 8, 9, 10]])
                    labels = ids.clone()
                    labels[:, :3] = -100
                    # Exercises official multimodal preparation, projector,
                    # causal answer-token CE and activation recomputation.
                    loss = hf(input_ids=ids, attention_mask=torch.ones_like(ids),
                              images=images, labels=labels).loss
                    self.assertTrue(torch.isfinite(loss))
                    loss.backward()
                    probes = {
                        'vision': tower.vision_tower.vision_model.encoder.layers[0].self_attn.q_proj.weight,
                        'projector': hf.model.mm_projector[0].weight,
                        'mistral': hf.model.layers[0].self_attn.q_proj.weight,
                        'language_head': hf.lm_head.weight,
                    }
                    for name, parameter in probes.items():
                        self.assertIsNotNone(parameter.grad, name)
                        self.assertTrue(torch.isfinite(parameter.grad).all(), name)
                        self.assertGreater(parameter.grad.abs().sum().item(), 0, name)
                    self.assertTrue(all(p.requires_grad for p in hf.parameters()))
                    before = {name: p.detach().clone() for name, p in probes.items()}
                    torch.optim.AdamW(hf.parameters(), lr=2e-5, weight_decay=0.).step()
                    for name, parameter in probes.items():
                        self.assertFalse(torch.equal(before[name], parameter), name)
                    # Official -2 feature selection has no loss path through
                    # CLIP's final block/post norm, despite being unfrozen.
                    final_block = tower.vision_tower.vision_model.encoder.layers[-1]
                    self.assertTrue(all(p.grad is None for p in final_block.parameters()))
        finally:
            torch.set_num_threads(previous_threads)


if __name__ == '__main__':
    unittest.main()
