"""SAM FedSA-LoRA-SAM† 的 CPU 回归测试：A/B/输出头的划分与聚合、P 与 G 的模型、训练与评估通信、
q/v 独立 dropout、主循环续训；不需要 GPU 或 SAM 权重。"""

import copy
import json
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader, TensorDataset

from alg.SAM.fedsalora_sam import FedSALoRASAM, is_private
from network.SAM.sam_lora import LoRAQVLinear
from tests.test_sam_components import TinySegmenter
from tests.test_sam_lora import tiny_segmenter
from tests.test_sam_main import read_jsonl, run
from util.sam.efficiency import SAMEfficiencyTracker


def nbytes(state):
    return sum(v.numel() * v.element_size() for v in state.values())


class FedSALoRAMethodTests(unittest.TestCase):
    def setUp(self):
        args = SimpleNamespace(device='cpu', lr=0.02, weight_decay=0.0, lora_r=4, lora_alpha=4.0,
                               lora_dropout=0.0, iters=2, num_classes=2, sam_checkpoint=None)
        torch.manual_seed(0)
        with patch('network.SAM.sam_seg.build_sam_segmenter', lambda a: tiny_segmenter()):
            self.method = FedSALoRASAM(args, {0: 3, 2: 1})
        generator = torch.Generator().manual_seed(3)
        self.loaders = {}
        for c in (0, 2):
            images = torch.rand(1, 3, 1024, 1024, generator=generator)
            labels = (torch.rand(1, 2, 256, 256, generator=generator) > 0.5).float()
            self.loaders[c] = DataLoader(TensorDataset(images, labels), batch_size=1)

    def test_split_aggregation_models_and_payloads(self):
        method = self.method
        trainable = {n for n, p in method.model.named_parameters() if p.requires_grad}
        private = set(method.private_states[0])
        self.assertEqual(set(method.global_state) | private, trainable)
        self.assertFalse(set(method.global_state) & private)
        self.assertTrue(all('.lora_A' in n for n in method.global_state))
        self.assertEqual({n for n in private if not n.startswith('head.')},
                         {n for n in trainable if '.lora_B' in n})
        optimizer = method.make_optimizer()
        self.assertIsInstance(optimizer, torch.optim.SGD)
        self.assertEqual((optimizer.defaults['lr'], optimizer.defaults['momentum'],
                          optimizer.defaults['weight_decay']), (0.02, 0.0, 0.0))

        updates = {}
        original = FedSALoRASAM.collect_update

        def record(self, client_id, update):
            updates[client_id] = copy.deepcopy(update)
            original(self, client_id, update)

        with patch.object(FedSALoRASAM, 'collect_update', record):
            for c, loader in self.loaders.items():
                method.client_train(c, loader, 0)
        method.server_aggre()

        for name, value in method.global_state.items():
            torch.testing.assert_close(value, 0.75 * updates[0][name] + 0.25 * updates[2][name])
        for c in (0, 2):
            for name, value in method.private_states[c].items():
                torch.testing.assert_close(value, updates[c][name])
        b_name = next(n for n in private if '.lora_B' in n)
        self.assertGreater(float(method.private_states[0][b_name].abs().sum()), 0.0)
        self.assertFalse(torch.equal(method.private_states[0][b_name], method.private_states[2][b_name]))

        params = dict(method.model.named_parameters())
        method.personal_model(2)
        for name, value in {**method.global_state, **method.private_states[2]}.items():
            torch.testing.assert_close(params[name].detach(), value)
        # A 按样本数 3:1 加权聚合；全局模型里的 B 与输出头则直接取两个客户端的算术平均
        method.global_model()
        for name in private:
            expected = (method.private_states[0][name] + method.private_states[2][name]) / 2
            torch.testing.assert_close(params[name].detach(), expected)

        shared = nbytes(method.global_state)
        self.assertEqual(method.communication_payloads(), {0: (shared, shared), 2: (shared, shared)})
        self.assertEqual(method.evaluation_payloads(), {c: (nbytes(method.private_states[c]), 0) for c in (0, 2)})

        state = copy.deepcopy(method.state_dict())
        method.client_train(0, self.loaders[0], 1)
        method.load_state_dict(state)
        for name, value in state['private_states'][0].items():
            torch.testing.assert_close(method.private_states[0][name], value)
        for name, value in state['global_state'].items():
            torch.testing.assert_close(params[name].detach(), value)


class DropoutAndTrackerTests(unittest.TestCase):
    def test_q_and_v_dropout_masks(self):
        torch.manual_seed(0)
        x = torch.randn(4, 64, 16)
        for independent in (False, True):
            layer = LoRAQVLinear(torch.nn.Linear(16, 48), r=4, alpha=4.0, dropout=0.5,
                                 independent_dropout=independent)
            # 原始权重置零、q 与 v 的 LoRA 相同，输出的 q、v 两段只差 dropout 掩码
            with torch.no_grad():
                layer.linear.weight.zero_()
                layer.linear.bias.zero_()
                layer.lora_A_v.copy_(layer.lora_A_q)
                layer.lora_B_q.normal_()
                layer.lora_B_v.copy_(layer.lora_B_q)
            out = layer(x)
            self.assertEqual(torch.equal(out[..., :16], out[..., 32:]), not independent)
            layer.eval()
            out = layer(x)
            self.assertTrue(torch.equal(out[..., :16], out[..., 32:]))

    def test_evaluation_transfers_and_old_state(self):
        tracker = SAMEfficiencyTracker(TinySegmenter(), [0, 2], 10)
        tracker.complete_round({0: (5, 5), 2: (5, 5)})
        tracker.record_evaluation({0: (3, 0), 2: (4, 0)})
        snap = tracker.snapshot()
        self.assertEqual((snap['completed_rounds'], snap['upload_bytes'], snap['comm_bytes']), (1, 17, 27))
        self.assertEqual((snap['evaluation_upload_bytes'], snap['evaluation_download_bytes']), (7, 0))
        old = tracker.state_dict()
        del old['evaluation_upload_bytes'], old['evaluation_download_bytes']
        restored = SAMEfficiencyTracker(TinySegmenter(), [0, 2], 10)
        restored.load_state_dict(old)
        self.assertEqual(restored.snapshot()['evaluation_upload_bytes'], 0)
        self.assertEqual(restored.snapshot()['upload_bytes'], 17)


class FedSALoRAMainLoopTests(unittest.TestCase):
    """用小模型替身走完整主循环：替身里只有输出头是私有参数。"""

    def run_fedsa(self, save_path, *extra):
        with patch.object(FedSALoRASAM, 'build_model', lambda self, args: TinySegmenter()):
            return run(save_path, '--alg', 'fedsalora_sam', '--lr', '0.05', *extra)

    def test_private_heads_evaluation_upload_and_resume(self):
        common = ['--iters', '6', '--eval_every', '2', '--checkpoint_every', '2', '--patience', '0']
        with tempfile.TemporaryDirectory() as tmp:
            prefix, full = self.run_fedsa(os.path.join(tmp, 'full'), *common)
            evals = read_jsonl(prefix + '_evals.jsonl')
            self.assertTrue(any(e['P_val'] != e['G_val'] for e in evals))

            trainable = [(n, p) for n, p in TinySegmenter().named_parameters() if p.requires_grad]
            shared = sum(p.numel() * 4 for n, p in trainable if not is_private(n))
            private = sum(p.numel() * 4 for n, p in trainable if is_private(n))
            stop = full['efficiency_at_stop']
            self.assertEqual(stop['evaluation_upload_bytes'], 3 * 3 * private)
            self.assertEqual(stop['comm_bytes'], 6 * 3 * 2 * shared + 3 * 3 * private)

            original = FedSALoRASAM.client_train

            def crash_in_round_5(self, client_id, loader, round_idx):
                if round_idx == 4:
                    raise RuntimeError('simulated crash')
                return original(self, client_id, loader, round_idx)

            with patch.object(FedSALoRASAM, 'client_train', crash_in_round_5):
                with self.assertRaisesRegex(RuntimeError, 'simulated crash'):
                    self.run_fedsa(os.path.join(tmp, 'crash'), *common)
            _, resumed = self.run_fedsa(os.path.join(tmp, 'crash'), *common, '--resume')
            self.assertEqual(resumed, full)


if __name__ == '__main__':
    unittest.main()
