"""Regressions for precision-only FedSA continuations."""
import copy
from pathlib import Path
import tempfile
import unittest

import torch

from alg.VLM.fedsalora_vlm import fedsa_config
from tests.test_vlm_fedsalora import make_algorithm, cli_args
from util.vlm.evaluation import _fingerprint, _last_ckpt, load_vlm_resume, save_vlm_checkpoint
from util.vlm.fp32_sgd import FP32MasterSGD


class FedSAPrecisionTests(unittest.TestCase):
    def test_sampler_audit_preserves_data_order_and_rng(self):
        from torch.utils.data import DataLoader, TensorDataset
        from tools.vlm.compare_fedsa_precision import AuditedSampler
        dataset = TensorDataset(torch.arange(23))
        plain = DataLoader(dataset, batch_size=7, shuffle=True)
        observed = DataLoader(dataset, batch_size=7, shuffle=True)
        sampler = AuditedSampler(observed.batch_sampler.sampler)
        observed.batch_sampler.sampler = sampler
        torch.manual_seed(100)
        expected = torch.cat([b[0] for b in plain])
        rng = torch.get_rng_state()
        torch.manual_seed(100)
        actual = torch.cat([b[0] for b in observed])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.get_rng_state(), rng, rtol=0, atol=0)
        self.assertEqual(sampler.count, len(dataset))

    def test_small_updates_accumulate_and_model_copy_stays_bf16(self):
        low = torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16))
        model = torch.nn.Parameter(low.detach().clone())
        opt_low = torch.optim.SGD([low], lr=.005)
        opt = FP32MasterSGD([model], lr=.005)
        ref = torch.nn.Parameter(torch.ones(2))
        ref_opt = torch.optim.SGD([ref], lr=.005)
        for _ in range(20):
            for p in (low, model, ref):
                p.grad = torch.full_like(p, .125)
            opt_low.step()
            opt.step()
            ref_opt.step()
        torch.testing.assert_close(low, torch.ones_like(low), rtol=0, atol=0)
        self.assertTrue(torch.all(model < low))
        torch.testing.assert_close(opt.master_weights({'p': model})['p'], ref, rtol=0, atol=0)
        torch.testing.assert_close(model, ref.to(torch.bfloat16), rtol=0, atol=0)
        opt.zero_grad()
        self.assertIsNone(model.grad)
        self.assertIsNone(opt.masters[id(model)].grad)

    def test_snapshot_switch_aggregation_and_resume_preserve_residuals(self):
        alg = make_algorithm()
        alg.args.fedsa_update_precision = 'fp32'
        alg.gpu_models[0].bfloat16()
        for s in alg.client_adapters + [alg.server_adapter]:
            for v in s.values():
                v.fill_(1.)
        for cid in range(2):
            alg._load_client_to_gpu(cid, 0)
            for p in alg.gpu_models[0].parameters():
                if p.requires_grad:
                    p.grad = torch.full_like(p, .125 * (cid + 1))
            alg.gpu_optimizers[0].step()
            alg._save_client_from_gpu(cid, 0)
        personal = copy.deepcopy(alg.client_adapters)
        alg.server_aggre()
        for key in alg.server_adapter:
            if 'lora_B' in key:
                for cid in range(2):
                    torch.testing.assert_close(alg.client_adapters[cid][key], personal[cid][key])
            else:
                expected = .25 * personal[0][key] + .75 * personal[1][key]
                torch.testing.assert_close(alg.server_adapter[key], expected, rtol=0, atol=0)
        with tempfile.TemporaryDirectory() as tmp:
            path = str(Path(tmp) / 'precision.pth')
            save_vlm_checkpoint(alg, _last_ckpt(path), {
                'completed_round': 1, 'efficiency': alg.efficiency_state_dict()})
            restored = make_algorithm()
            restored.args.fedsa_update_precision = 'fp32'
            restored.gpu_models[0].bfloat16()
            load_vlm_resume(restored, path)
            for cid in range(2):
                restored._load_client_to_gpu(cid, 0)
                params = restored._snapshot_parameters(restored.gpu_models[0], restored.client_adapters[cid])
                master = restored.gpu_optimizers[0].master_weights(params)
                for k, p in params.items():
                    torch.testing.assert_close(master[k], alg.client_adapters[cid][k], rtol=0, atol=0)
                    # Every residual is smaller than BF16 resolution at 1.
                    self.assertTrue(torch.any(master[k] != p.float()))
                restored._save_client_from_gpu(cid, 0)
            with self.assertRaisesRegex(ValueError, 'incompatible VLM resume'):
                load_vlm_resume(make_algorithm(), path)

    def test_default_recipe_compatible_and_fp32_is_explicit(self):
        args = cli_args(['--alg', 'fedsalora_vlm'])
        original = copy.deepcopy(args)
        del original.fedsa_update_precision
        self.assertEqual(fedsa_config(original), fedsa_config(args))
        self.assertEqual(_fingerprint(original), _fingerprint(args))
        args.fedsa_update_precision = 'fp32'
        self.assertNotEqual(_fingerprint(original), _fingerprint(args))
        alg = make_algorithm()
        low_state = alg.training_state_dict()
        alg.args.fedsa_update_precision = 'fp32'
        with self.assertRaisesRegex(ValueError, 'incompatible FedSA'):
            alg.validate_training_state(low_state)
        invalid = {k: v.bfloat16() for k, v in alg.server_adapter.items()}
        with self.assertRaisesRegex(ValueError, 'must be float32'):
            alg.load_server_adapter(invalid)


if __name__ == '__main__':
    unittest.main()
