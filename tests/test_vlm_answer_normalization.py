"""Regression tests for numeric false positives in generated medical answers."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

import torch

from util.common.benchmark_protocol import PROTOCOL_VERSION
from util.vlm.evaluation import _fingerprint, load_vlm_resume, save_vlm_checkpoint
from util.vlm.training import ANSWER_METRIC_PROTOCOL, _normalize, exact_match, eval_vlm


class NumericAnswerTests(unittest.TestCase):
    def test_different_values_and_symbols_are_not_correct_answers(self):
        pairs = [
            ('1.5 cm', '15 cm'), ('.5 cm', '5 cm'), ('3.4 cm', '34 cm'),
            ('6.5 x 6.2 x 8.8cm', '65 x 62 x 88cm'),
            ('-5', '5'), ('+5', '-5'), ('<5', '5'), ('>5', '<5'),
            ('<=5', '<5'), ('>=5', '<=5'), ('5%', '5'),
            ('1/2', '12'), ('120/80', '12080'), ('1:2', '12'),
            ('3-4 cm', '34 cm'), ('1e-3', '1e3'), ('10^3', '103'),
            ('mg/dl', 'mgdl'), ('5 mg', '5 g'), ('5 cm', '5 mm'),
            ('1,5 cm', '15 cm'), ('1,000', '1000'),
            ('ER+', 'ER-'), ('HER2+', 'HER2'), ('C5-C6', 'C5C6'),
            ('left kidney', 'right kidney'), ('no tumor', 'tumor'),
            ("don't", 'dont'), ('liver,spleen', 'liverspleen'),
        ]
        for prediction, reference in pairs:
            with self.subTest(prediction=prediction, reference=reference):
                self.assertFalse(exact_match(prediction, reference))

    def test_formatting_and_equivalent_unicode_symbols(self):
        pairs = [
            (' YES.\n', 'yes'), ('"Yes!"', 'yes'),
            ('  Left\t kidney  ', 'left kidney'),
            ('(3.4 cm).', '3.4 cm'), ('.5 cm.', '.5 cm'),
            ('liver,spleen', 'liver spleen'),
            ('−5', '-5'), ('≤5', '<=5'), ('≥5', '>=5'),
            ('Crohn’s disease', "Crohn's disease"),
        ]
        for prediction, reference in pairs:
            with self.subTest(prediction=prediction, reference=reference):
                self.assertTrue(exact_match(prediction, reference))

    def test_em_does_not_invent_numeric_or_unit_equivalence(self):
        for prediction, reference in [('1.5 cm', '15 mm'), ('1.50', '1.5'),
                                      ('0.5', '.5'), ('+5', '5')]:
            with self.subTest(prediction=prediction, reference=reference):
                self.assertFalse(exact_match(prediction, reference))

    def test_empty_or_punctuation_only_answers_receive_no_credit(self):
        for prediction, reference in [('', ''), ('!!!', ''), ('()', '[]'), ('', 'yes')]:
            with self.subTest(prediction=prediction, reference=reference):
                self.assertFalse(exact_match(prediction, reference))

    def test_normalization_is_idempotent(self):
        for text in ['YES.', '.5 cm', '−5', '1,000', '≤5', 'HER2+', "Crohn’s disease"]:
            with self.subTest(text=text):
                self.assertEqual(_normalize(_normalize(text)), _normalize(text))

    def test_real_evaluation_path_does_not_credit_decimal_or_sign_errors(self):
        class Model:
            hf_model = torch.nn.Identity()

            def forward_loss(self, *_args):
                return torch.tensor(0.)

            def generate_answers(self, _images, _questions, _device, **_kwargs):
                return ['15 cm', '5', '5', 'YES.']

        loader = [([None] * 4, ['size', 'sign', 'percent', 'presence'],
                   ['1.5 cm', '-5', '5%', 'yes'])]
        loss, accuracy = eval_vlm(Model(), loader, 'cpu')
        self.assertEqual(loss, 0.)
        self.assertEqual(accuracy, .25)


class NumericMetricVersionTests(unittest.TestCase):
    def test_checkpoint_records_metric_and_resume_rejects_old_scoring_state(self):
        args = SimpleNamespace(n_clients=0)
        algorithm = SimpleNamespace(
            args=args, server_adapter_state=lambda: {}, client_adapter_state=lambda _i: {})
        with tempfile.TemporaryDirectory() as directory:
            best = str(Path(directory) / 'run.pth')
            save_vlm_checkpoint(algorithm, best)
            state = torch.load(best, map_location='cpu', weights_only=False)
            self.assertEqual(state['answer_metric_protocol'], ANSWER_METRIC_PROTOCOL)
            with patch('util.vlm.evaluation.ANSWER_METRIC_PROTOCOL', 'legacy_strip_all_punctuation'):
                old_fingerprint = _fingerprint(args)
            self.assertNotEqual(_fingerprint(args), old_fingerprint)
            torch.save({'protocol_version': PROTOCOL_VERSION,
                        'experiment_fingerprint': old_fingerprint,
                        'early_stop_ref': .5}, Path(directory) / 'run_last.pth')
            with self.assertRaisesRegex(ValueError, 'incompatible VLM resume'):
                load_vlm_resume(algorithm, best)


if __name__ == '__main__':
    unittest.main()
