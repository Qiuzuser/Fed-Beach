"""Matched FedAvg+LoRA optimization, preserving FedSA's private B semantics."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from alg.VLM.fedavglora_vlm import fedavglora_vlm, fedlora_config
from alg.VLM.fedsalora_vlm import fedsalora_vlm, fedsa_config
from tests.test_vlm_fedsalora import cli_args, make_algorithm
from tests.test_vlm_fedavglora import llava_med, DummyHFModel
from util.vlm.evaluation import _fingerprint, _last_ckpt, load_vlm_resume, save_vlm_checkpoint
from util.vlm.training import train_vlm


def matched_algorithm():
    alg = make_algorithm()
    args = cli_args(['--alg', 'fedsalora_vlm', '--fedsa_recipe', 'fedavg_lora', '--iters', '4'])
    args.n_clients, args.train_sample_counts = 2, [1, 2]
    alg.args = args
    # Small model uses the same rank/scaling/dropout as the full experiment.
    alg.gpu_models[0].hf_model.projection = llava_med._LoRALinear(
        torch.nn.Linear(2, 1), 16, 1., dropout=.25, rank_stabilized=True)
    alg.server_adapter = alg.gpu_models[0].trainable_state_dict()
    alg.client_adapters = [copy.deepcopy(alg.server_adapter) for _ in range(2)]
    alg.gpu_optimizers = {0: alg._make_optimizer(
        [p for p in alg.gpu_models[0].parameters() if p.requires_grad])}
    alg.client_opt_states = [copy.deepcopy(alg.gpu_optimizers[0].state_dict()) for _ in range(2)]
    alg.client_scheduler_states = [None, None]
    return alg


class MatchedFedSATests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(22)
        self.batch = (torch.tensor([[.2, .7], [.6, -.1]]), [], torch.tensor([[.4], [-.2]]))
        self.loaders = [[self.batch], [self.batch, self.batch]]

    def test_cli_and_recipe_match_baseline_except_federation(self):
        args = cli_args(['--alg', 'fedsalora_vlm', '--fedsa_recipe', 'fedavg_lora'])
        baseline = cli_args(['--alg', 'fedavglora_vlm'])
        for key in vars(baseline):
            if key not in ('alg', 'fedsa_recipe'):
                self.assertEqual(getattr(args, key), getattr(baseline, key), key)
        recipe, ref = fedsa_config(args), fedlora_config(baseline)
        for key in ref:
            if key not in ('implementation', 'adaptation', 'aggregation'):
                self.assertEqual(recipe[key], ref[key], key)
        self.assertIn('arithmetic mean', recipe['global_B'])
        default = cli_args(['--alg', 'fedsalora_vlm'])
        legacy = copy.deepcopy(default)
        del legacy.fedsa_recipe
        self.assertEqual(_fingerprint(default), _fingerprint(legacy))
        self.assertNotEqual(_fingerprint(default), _fingerprint(args))
        for extra in (['--fedsa_update_precision', 'fp32'], ['--adam_epsilon', '0'], ['--lora_eta_min', '1']):
            with self.assertRaises(SystemExit):
                cli_args(['--alg', 'fedsalora_vlm', '--fedsa_recipe', 'fedavg_lora', *extra])

    def test_model_construction_matches_baseline_bitwise(self):
        # Initialize PyTorch's lazy optimizer modules before the scoped model mock.
        torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))])
        def build(args, device):
            model = llava_med.LLaVAMedModel.__new__(llava_med.LLaVAMedModel)
            torch.nn.Module.__init__(model)
            model.hf_model = DummyHFModel()
            model.mode = args.vlm_mode
            model.lora_dropout = args.lora_dropout
            model._apply_mode(args.vlm_mode, args.lora_r, args.lora_alpha)
            return model
        def construct(cls, name, extra):
            args = cli_args(['--alg', name, *extra])
            args.n_clients, args.train_sample_counts = 2, [1, 2]
            torch.manual_seed(0)
            with patch('torch.cuda.device_count', return_value=1), patch.dict('sys.modules', {'network.VLM.llava_med': llava_med}):
                with patch.object(llava_med, 'build_llava_med', side_effect=build):
                    return cls(args)
        matched = construct(fedsalora_vlm, 'fedsalora_vlm', ['--fedsa_recipe', 'fedavg_lora'])
        baseline = construct(fedavglora_vlm, 'fedavglora_vlm', [])
        self.assertEqual(matched.args.vlm_mode, baseline.args.vlm_mode)
        for k in matched.server_adapter:
            torch.testing.assert_close(matched.server_adapter[k], baseline.server_adapter[k], rtol=0, atol=0)
        for m in matched.gpu_models[0].modules():
            if isinstance(m, llava_med._LoRALinear):
                self.assertEqual((m.r, m.scale, m.lora_dropout.p), (16, .25, .25))

    def test_private_adam_and_cosine_match_independent_references(self):
        alg = matched_algorithm()
        refs = [copy.deepcopy(alg.gpu_models[0]) for _ in range(2)]
        opts = [torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                                 lr=2e-4, weight_decay=.01, betas=(.9, .999), eps=1e-8) for m in refs]
        scheds = [torch.optim.lr_scheduler.CosineAnnealingLR(o, T_max=4*len(loader), eta_min=1e-6)
                  for o, loader in zip(opts, self.loaders)]
        for round_idx in range(2):
            for cid in range(2):
                refs[cid].load_trainable_state_dict(alg.client_adapters[cid])
                torch.manual_seed(100 + round_idx * 2 + cid)
                train_vlm(refs[cid], self.loaders[cid], opts[cid], 'cpu',
                          max_grad_norm=float('inf'), scheduler=scheds[cid], error_if_nonfinite=True)
                torch.manual_seed(100 + round_idx * 2 + cid)
                alg.client_train(cid, self.loaders[cid], round_idx)
                for k, v in refs[cid].trainable_state_dict().items():
                    torch.testing.assert_close(v, alg.client_adapters[cid][k], rtol=0, atol=0)
                self.assertEqual(scheds[cid].state_dict(), alg.client_scheduler_states[cid])
                actual = alg.client_opt_states[cid]
                self.assertEqual(actual['param_groups'], opts[cid].state_dict()['param_groups'])
                for idx, values in opts[cid].state_dict()['state'].items():
                    for k, v in values.items():
                        torch.testing.assert_close(actual['state'][idx][k], v, rtol=0, atol=0)
            states = copy.deepcopy(alg.client_adapters)
            alg.server_aggre()
            alg.prepare_global_evaluation()
            for k in alg.server_adapter:
                if 'lora_B' in k:
                    expected = (states[0][k] + states[1][k]) / 2
                    for cid in range(2):
                        torch.testing.assert_close(states[cid][k], alg.client_adapters[cid][k], rtol=0, atol=0)
                else:
                    expected = states[0][k] / 3 + 2 * states[1][k] / 3
                torch.testing.assert_close(alg.server_adapter[k], expected)

    def test_resume_keeps_adam_scheduler_rng_and_private_b(self):
        alg = matched_algorithm()
        for cid in range(2):
            alg.client_train(cid, self.loaders[cid], 0)
        alg.server_aggre()
        alg.prepare_global_evaluation()
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'matched.pth')
            save_vlm_checkpoint(alg, _last_ckpt(path), {
                'completed_round': 1, 'efficiency': alg.efficiency_state_dict()})
            for cid in range(2):
                alg.client_train(cid, self.loaders[cid], 1)
            alg.server_aggre()
            restored = matched_algorithm()
            restored.gpu_models[0].load_state_dict(alg.gpu_models[0].state_dict())
            state = load_vlm_resume(restored, path)
            self.assertEqual(state['start_iter'], 1)
            for cid in range(2):
                restored.client_train(cid, self.loaders[cid], 1)
            restored.server_aggre()
            for actual, expected in zip(restored.client_adapters, alg.client_adapters):
                for k in expected:
                    torch.testing.assert_close(actual[k], expected[k], rtol=0, atol=0)
            self.assertEqual(restored.client_scheduler_states, alg.client_scheduler_states)
            self.assertEqual(restored.efficiency_state_dict(), alg.efficiency_state_dict())
            with self.assertRaisesRegex(ValueError, 'incompatible'):
                load_vlm_resume(make_algorithm(), path)


if __name__ == '__main__':
    unittest.main()
