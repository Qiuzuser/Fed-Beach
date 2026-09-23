import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from alg.core.comm import communication
from alg.fedapt import _apt_communication
from alg.ffalora import _ffalora_communication
from network.lora import (
    LoRALinear,
    LoRALinearFrozenA,
    LoRAQKVLinear,
    LoRAQKVLinearFrozenA,
    inject_lora,
    inject_lora_frozen_a,
)
from network.models import _BiomedCLIPDynamicTextClassifier
from util.clip_efficiency import CLIPEfficiencyTracker
from util.modelsel import _client_weights
from util.traineval import clip_autocast


class _OneParameter(nn.Module):
    def __init__(self, value=0.0):
        super().__init__()
        self.value = nn.Parameter(torch.tensor([value]))


class ClientWeightTests(unittest.TestCase):
    def test_leave_one_out_weights_are_normalized(self):
        weights = _client_weights(4, 2)
        self.assertEqual(weights[2], 0.0)
        self.assertAlmostEqual(sum(weights), 1.0)
        self.assertEqual(weights, [1 / 3, 1 / 3, 0.0, 1 / 3])

    def test_invalid_unseen_client_is_rejected(self):
        for unseen in (-2, 3):
            with self.subTest(unseen=unseen):
                with self.assertRaises(ValueError):
                    _client_weights(3, unseen)

    def test_custom_aggregations_honor_zero_weight(self):
        server = _OneParameter()
        clients = [_OneParameter(2.0), _OneParameter(1000.0), _OneParameter(6.0)]
        _ffalora_communication(server, clients, [0.25, 0.0, 0.75])
        self.assertEqual(server.value.item(), 5.0)

        class AptModel(nn.Module):
            def __init__(self, value):
                super().__init__()
                self.ctx_global = nn.Parameter(torch.tensor([value]))
                self.cquery = nn.Linear(1, 1, bias=False)
                self.cquery.weight.data.fill_(value)

        server = AptModel(0.0)
        clients = [AptModel(2.0), AptModel(1000.0), AptModel(6.0)]
        _apt_communication(server, clients, [0.25, 0.0, 0.75])
        self.assertEqual(server.ctx_global.item(), 5.0)
        self.assertEqual(server.cquery.weight.item(), 5.0)

    def test_fedclip_uses_configured_lr(self):
        from alg.fedclip import fedclip

        args = SimpleNamespace(n_clients=2, device='cpu', lr=0.0123)
        models = [_OneParameter(), _OneParameter()]
        with patch('alg.fedclip.modelsel', return_value=(
                _OneParameter(), models, [0.5, 0.5])):
            algorithm = fedclip(args)
        for optimizer in algorithm.optimizers:
            self.assertEqual(optimizer.param_groups[0]['lr'], args.lr)
            self.assertEqual(optimizer.param_groups[0]['betas'], (0.9, 0.98))
            self.assertEqual(optimizer.param_groups[0]['eps'], 1e-6)
            self.assertEqual(optimizer.param_groups[0]['weight_decay'], 0.2)


class EfficiencyTrackerTests(unittest.TestCase):
    def test_visible_clients_parameters_round_bytes_and_state(self):
        models = [nn.Linear(3, 2) for _ in range(3)]
        for model in models:
            model.bias.requires_grad = False

        class Algorithm:
            client_model = models
            client_weight = [0.5, 0.0, 0.5]
            args = SimpleNamespace(alg='fedavg', unseen_client=1)

            @staticmethod
            def clip_efficiency_extra_parameters(client_id):
                return {'trainable': 1, 'total': 2}

        tracker = CLIPEfficiencyTracker(Algorithm())
        snapshot = tracker.snapshot()
        self.assertEqual(snapshot['visible_client_ids'], [0, 2])
        self.assertEqual(snapshot['overall']['deployed_trainable_params'], 7)
        self.assertEqual(snapshot['overall']['deployed_total_params'], 10)
        self.assertEqual(
            snapshot['overall']['total_across_visible_trainable_params'], 14)
        self.assertEqual(
            snapshot['overall']['total_across_visible_total_params'], 20)

        round_stats = tracker.complete_round()
        self.assertEqual(round_stats['upload_bytes'], 48)
        self.assertEqual(round_stats['download_bytes'], 48)
        self.assertEqual(tracker.snapshot()['overall']['cumulative_upload_bytes'], 48)

        tracker.record_cuda_peak(1234, client_id=2)
        state = tracker.state_dict()
        restored = CLIPEfficiencyTracker(Algorithm())
        restored.load_state_dict(state)
        self.assertEqual(restored.snapshot(), tracker.snapshot())
        with self.assertRaises(ValueError):
            restored.communication_bytes(1)

    def test_heterogeneous_clients_report_integer_macro_average(self):
        algorithm = SimpleNamespace(
            args=SimpleNamespace(alg='fedavg'),
            client_model=[nn.Linear(3, 2), nn.Linear(3, 3)],
            client_weight=[0.5, 0.5],
        )
        snapshot = CLIPEfficiencyTracker(algorithm).snapshot()
        self.assertEqual(snapshot['clients'][0]['total_params'], 8)
        self.assertEqual(snapshot['clients'][1]['total_params'], 12)
        self.assertEqual(snapshot['overall']['deployed_total_params'], 10)
        self.assertEqual(
            snapshot['overall']['total_across_visible_total_params'], 20)

    def test_failed_round_and_restore_are_atomic(self):
        algorithm = SimpleNamespace(
            args=SimpleNamespace(alg='fedavg'),
            client_model=[_OneParameter(), _OneParameter()],
            client_weight=[0.5, 0.5],
        )

        def failing_payload(_algorithm, client_id):
            if client_id == 1:
                raise RuntimeError("payload failed")
            return {'upload': 4, 'download': 4}

        tracker = CLIPEfficiencyTracker(
            algorithm, communication_hook=failing_payload)
        before = tracker.state_dict()
        with self.assertRaises(RuntimeError):
            tracker.complete_round()
        self.assertEqual(tracker.state_dict(), before)

        invalid_state = tracker.state_dict()
        invalid_state['clients'][1]['upload_bytes'] = -1
        with self.assertRaises(ValueError):
            tracker.load_state_dict(invalid_state)
        self.assertEqual(tracker.state_dict(), before)

    def test_exact_personalized_payloads(self):
        class LoRAModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.lora_A = nn.Parameter(torch.zeros(2, 3))
                self.lora_B = nn.Parameter(torch.zeros(4, 2))

        class PromptModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.ctx = nn.Parameter(torch.zeros(2, 3))
                self.sigma = nn.Parameter(torch.zeros(5))
                self.U = nn.Parameter(torch.zeros(7))
                self.V = nn.Parameter(torch.zeros(11))

        def tracker_for(name, model, **attributes):
            algorithm = SimpleNamespace(
                args=SimpleNamespace(alg=name),
                client_model=[model],
                client_weight=[1.0],
                **attributes,
            )
            return CLIPEfficiencyTracker(algorithm)

        self.assertEqual(
            tracker_for('fedsalora', LoRAModel()).communication_bytes(0),
            (24, 24),
        )
        self.assertEqual(
            tracker_for('fedotp', PromptModel()).communication_bytes(0),
            (12, 12),
        )
        self.assertEqual(
            tracker_for('fedpgp', PromptModel()).communication_bytes(0),
            (20, 20),
        )

        select_model = nn.Linear(4, 2)
        mask = {
            'weight': torch.tensor([
                [0.0, 0.0, 0.0, 0.0],
                [1.0, 1.0, 1.0, 1.0],
            ]),
            'bias': torch.zeros(2),
        }
        select = tracker_for(
            'fedselect', select_model,
            client_masks_for_agg=[mask],
        )
        # Six shared float32 values plus ten float32 mask values upload;
        # the download only needs values because the client owns its mask.
        self.assertEqual(select.communication_bytes(0), (64, 24))

    def test_unique_storage_bytes_deduplicates_views(self):
        parameter = nn.Parameter(torch.zeros(8))
        module = nn.Module()
        module.register_parameter('weight', parameter)
        module.register_buffer('weight_view', parameter.detach().view(2, 4))
        self.assertEqual(
            CLIPEfficiencyTracker._unique_storage_bytes(
                [module], torch.device('cpu')),
            parameter.untyped_storage().nbytes(),
        )


class _FakeSelfAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query = nn.Linear(4, 4)
        self.key = nn.Linear(4, 4)
        self.value = nn.Linear(4, 4)


class _FakeTextLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.Module()
        setattr(self.attention, 'self', _FakeSelfAttention())


class _FakeTextTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layer = nn.ModuleList([_FakeTextLayer(), _FakeTextLayer()])


class _FakeVisualBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Module()
        self.attn.qkv = nn.Linear(4, 12)


class _FakeVisual(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Module()
        self.trunk.blocks = nn.ModuleList([_FakeVisualBlock(), _FakeVisualBlock()])


class _FakeTokenEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(16, 4)

    def forward(self, input_ids=None, attention_mask=None):
        return self.embedding(input_ids)


class _FakePooler(nn.Module):
    def forward(self, encoded, attention_mask):
        weights = attention_mask.unsqueeze(-1).to(encoded.dtype)
        return (encoded * weights).sum(1) / weights.sum(1).clamp_min(1)


class LoRAStructureTests(unittest.TestCase):
    def test_full_ft_backpropagates_through_both_towers(self):
        model = SimpleNamespace(
            visual=nn.Linear(4, 4),
            text=SimpleNamespace(
                transformer=_FakeTokenEncoder(),
                pooler=_FakePooler(),
                proj=nn.Linear(4, 4),
                config=SimpleNamespace(pad_token_id=0),
            ),
            logit_scale=nn.Parameter(torch.tensor(1.0)),
        )
        classifier = _BiomedCLIPDynamicTextClassifier()
        classifier._init_clip(
            model, torch.tensor([[1, 2], [3, 0]]),
            train_backbone=True, train_logit_scale=True)
        classifier(torch.randn(3, 4)).sum().backward()
        self.assertIsNotNone(classifier.visual.weight.grad)
        self.assertIsNotNone(classifier.text_transformer.embedding.weight.grad)
        self.assertIsNotNone(classifier.text_proj.weight.grad)
        self.assertIsNotNone(classifier.logit_scale.grad)

    def test_standard_lora_covers_visual_and_text_qkv(self):
        visual, text = inject_lora(
            _FakeVisual(), r=2, alpha=4,
            text_transformer=_FakeTextTransformer())
        for block in visual.trunk.blocks:
            self.assertIsInstance(block.attn.qkv, LoRAQKVLinear)
            self.assertTrue(hasattr(block.attn.qkv, 'lora_A_k'))
            self.assertTrue(hasattr(block.attn.qkv, 'lora_B_k'))
        for layer in text.encoder.layer:
            attention = getattr(layer.attention, 'self')
            self.assertIsInstance(attention.query, LoRALinear)
            self.assertIsInstance(attention.key, LoRALinear)
            self.assertIsInstance(attention.value, LoRALinear)
        trainable = [name for name, parameter in visual.named_parameters()
                     if parameter.requires_grad]
        trainable += [name for name, parameter in text.named_parameters()
                      if parameter.requires_grad]
        self.assertTrue(trainable)
        self.assertTrue(all('lora_A' in name or 'lora_B' in name
                            for name in trainable))

    def test_frozen_a_lora_trains_only_b(self):
        visual, text = inject_lora_frozen_a(
            _FakeVisual(), r=2, alpha=4,
            text_transformer=_FakeTextTransformer())
        self.assertTrue(all(
            isinstance(block.attn.qkv, LoRAQKVLinearFrozenA)
            for block in visual.trunk.blocks))
        for layer in text.encoder.layer:
            attention = getattr(layer.attention, 'self')
            self.assertIsInstance(attention.query, LoRALinearFrozenA)
            self.assertIsInstance(attention.key, LoRALinearFrozenA)
            self.assertIsInstance(attention.value, LoRALinearFrozenA)
        named = list(visual.named_parameters()) + list(text.named_parameters())
        self.assertTrue(any('lora_B' in name and parameter.requires_grad
                            for name, parameter in named))
        self.assertTrue(all(not parameter.requires_grad
                            for name, parameter in named
                            if 'lora_A' in name))
        self.assertTrue(all('lora_B' in name
                            for name, parameter in named
                            if parameter.requires_grad))

    def test_aggregation_skips_class_tokens_but_updates_trainable_scale(self):
        class DynamicModel(nn.Module):
            def __init__(self, value, token):
                super().__init__()
                self.weight = nn.Parameter(torch.tensor([value]))
                self.logit_scale = nn.Parameter(torch.tensor([value]))
                self.register_buffer(
                    'class_tokens', torch.tensor([[token]], dtype=torch.long))

        server = DynamicModel(0.0, 9)
        clients = [DynamicModel(2.0, 1), DynamicModel(6.0, 2)]
        communication(
            SimpleNamespace(alg='fedavg', device='cpu'), server, clients,
            [0.25, 0.75])
        self.assertEqual(server.weight.item(), 5.0)
        self.assertEqual(server.logit_scale.item(), 5.0)
        self.assertEqual(server.class_tokens.item(), 9)
        self.assertEqual(clients[0].class_tokens.item(), 1)
        self.assertEqual(clients[1].class_tokens.item(), 2)

    def test_cpu_autocast_is_noop(self):
        with clip_autocast('cpu'):
            value = torch.ones(1) * 2
        self.assertEqual(value.dtype, torch.float32)


if __name__ == '__main__':
    unittest.main()
