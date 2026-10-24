"""Distributed evaluation payloads and isolation of revised SAM results."""
import contextlib
import copy
import io
import unittest
from unittest.mock import patch

import torch

import main_sam
from alg.SAM.algs_sam import ALGORITHMS
from alg.SAM.fedsalora_sam import FedSALoRASAM
from tests.test_sam_fedsav2 import TinyLoRASegmenter, assert_nested
from tests.test_sam_fedspu import method_for
from tests.test_sam_unified_adapter import make_method
from tools.sam.summarize_sam import _check_training_protocols, _check_model_protocols
from util.sam.protocol import training_metadata


def nbytes(tensors):
    return sum(t.numel()*t.element_size() for t in tensors)


class DistributedEvaluationTests(unittest.TestCase):
    def test_fedsa_wire_values_reconstruct_each_candidate_without_private_mutation(self):
        args = main_sam.parse_args(['--alg','fedsalora_sam','--device','cpu'])
        with patch.object(FedSALoRASAM,'build_model',lambda self,a: TinyLoRASegmenter()):
            method = FedSALoRASAM(args,{0:2,1:3,2:7})
        for c, state in method.private_states.items():
            for t in state.values():
                t.fill_(c+1)
        before = copy.deepcopy(method.state_dict())
        mean_b = method._mean_B()
        heads = {c:{n:t for n,t in state.items() if n.startswith('head.')}
                 for c,state in method.private_states.items()}
        payloads = method.evaluation_payloads()
        for c,state in method.private_states.items():
            received_heads = {k:v for k,v in heads.items() if k != c}
            received = [*mean_b.values(),*(t for h in received_heads.values() for t in h.values())]
            self.assertEqual(payloads[c],(nbytes(state.values()),nbytes(received)))
            for candidate in heads:
                head = heads[c] if candidate == c else received_heads[candidate]
                reconstructed = {**method.global_state,**mean_b,**head}
                self.assertEqual(set(reconstructed),set(method._trainable_state()))
                for n in mean_b:
                    torch.testing.assert_close(reconstructed[n],torch.full_like(mean_b[n],2.))
                for n in head:
                    torch.testing.assert_close(reconstructed[n],torch.full_like(head[n],candidate+1))
        assert_nested(self,before,method.state_dict())

    def test_fedspu_global_download_completes_broadcast_without_replacing_private_history(self):
        method = method_for()
        for c in method.client_weights:
            update = {n:torch.full_like(t,c+2.) for n,t in method.global_state.items()}
            method.collect_update(c,update)
        method.server_aggre()
        before = copy.deepcopy(method.state_dict())
        payloads = method.evaluation_payloads()
        for c in method.client_weights:
            masks = method.selector.masks(method.masks[c])
            temporary = copy.deepcopy(method.client_states[c])
            received = []
            for n,mask in masks.items():
                missing = method.global_state[n][~mask]
                received.append(missing)
                temporary[n][~mask] = missing
                torch.testing.assert_close(temporary[n],method.global_state[n],rtol=0,atol=0)
            self.assertEqual(payloads[c],(0,nbytes(received)))
            self.assertGreater(payloads[c][1],0)
        assert_nested(self,before,method.state_dict())

    def test_ga_counts_only_its_two_extra_feedback_scores(self):
        method = make_method('feddgga_sam')
        shared = nbytes(method.global_state.values())
        self.assertEqual(method.communication_payloads(),
                         {c:(shared+16,shared) for c in method.client_weights})


class ProtocolIdentityTests(unittest.TestCase):
    def test_every_current_method_rejects_a_budget_over_200(self):
        for algorithm in ALGORITHMS:
            with self.subTest(method=algorithm), contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main_sam.parse_args(['--alg',algorithm,'--iters','201'])

    def test_old_and_revised_communication_results_cannot_be_averaged(self):
        args = main_sam.parse_args(['--alg','fedsalora_sam'])
        revised = {'training_protocol':training_metadata(args)}
        previous = copy.deepcopy(revised)
        del previous['training_protocol']['communication']
        with self.assertRaisesRegex(ValueError,'communication versions'):
            _check_training_protocols([previous,revised])

    def test_code_identity_is_recorded_and_incompatible_results_are_rejected(self):
        args = main_sam.parse_args([])
        model = main_sam.model_metadata(args)
        self.assertEqual(len(model['implementation_sha256']),64)
        different = dict(model,implementation_sha256='different-code')
        with self.assertRaisesRegex(ValueError,'implementation versions'):
            _check_model_protocols([{'model':model},{'model':different}])


if __name__ == '__main__':
    unittest.main()
