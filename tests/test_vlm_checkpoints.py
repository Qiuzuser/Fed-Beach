"""Exercise VLM checkpoint cadence through the real training/evaluation loop on CPU."""

import contextlib
import copy
import csv
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from util.vlm import legacy as main_vlm
from tests.test_vlm_metrics import FakeAlgorithm
from util.vlm.evaluation import _fingerprint, load_vlm_resume


class VLMCheckpointTests(unittest.TestCase):
    def test_cadence_best_models_final_save_and_early_stop(self):
        # Include checkpoint rounds without evaluation and exits not divisible by 10.
        cases = [
            (5, 22, 0, [10, 20, 22], [5, 15], [5, 10, 15, 20, 22]),
            (7, 12, 0, [10, 12], [7, 12], [7, 12]),
            (5, 30, 2, [10, 15], [5], [5, 10, 15]),
            (5, 3, 0, [3], [3], [3]),
        ]
        for eval_every, iters, patience, last_rounds, best_rounds, eval_rounds in cases:
            with self.subTest(eval_every=eval_every, iters=iters, patience=patience), \
                    tempfile.TemporaryDirectory() as tmp, \
                    contextlib.redirect_stdout(io.StringIO()):
                args = main_vlm.parse_args([
                    '--save_path', tmp, '--iters', str(iters),
                    '--eval_every', str(eval_every), '--patience', str(patience),
                    '--min_train_rounds', '0',
                ])
                self.assertEqual(args.checkpoint_every, 10)
                args.n_clients = 2
                alg = FakeAlgorithm(args)
                alg.n_gpus = 1
                alg.server_aggre = lambda: None
                alg.training_state_dict = lambda: {'local_steps': alg.completed}

                class Loader(str):
                    dataset = [None]

                def data(data_args):
                    data_args.unseen_data = Loader('unseen')
                    return ([Loader('tr0'), Loader('tr1')],
                            [Loader('v0'), Loader('v1')], [Loader('t0'), Loader('t1')])

                def train(_alg, _loaders, index, _clients, _epochs):
                    alg.completed = index + 1
                    score = .8 if index >= 10 and not patience else .2
                    alg.server_scores = {'v0': score, 'v1': score,
                                         't0': .3, 't1': .4, 'unseen': .5}
                    alg.client_scores = {(0, 'v0'): score, (1, 'v1'): score,
                                         (0, 't0'): .3, (1, 't1'): .4}
                    alg.server_adapter['weight'].fill_(alg.completed)
                    alg.efficiency['communication_bytes'] = 30 * alg.completed
                    return {0: .1, 1: .2}

                saved = []
                real_save = torch.save

                def save(state, path):
                    saved.append((Path(path).name, copy.deepcopy(state)))
                    real_save(state, path)

                with patch.object(main_vlm, 'parse_args', return_value=args), \
                        patch.object(main_vlm, 'N_VLM_CLIENTS', 2), \
                        patch.object(main_vlm, 'CLIENT_NAMES', ['A', 'B']), \
                        patch.object(main_vlm, 'fed_vqa_vlm', side_effect=data), \
                        patch.object(main_vlm, 'get_vlm_algorithm', return_value=lambda _: alg), \
                        patch.object(main_vlm, '_parallel_train_round', side_effect=train), \
                        patch.object(main_vlm, '_plot_loss_curve'), \
                        patch('util.vlm.evaluation.torch.save', side_effect=save):
                    main_vlm.main()

                latest = [state for name, state in saved if name.endswith('_last.pth')]
                best = [state for name, state in saved if not name.endswith('_last.pth')]
                self.assertEqual([s['completed_round'] for s in latest], last_rounds)
                self.assertEqual([s['best_round'] for s in best], best_rounds)
                if eval_every == 7:
                    # Round 10 is saved without inventing a round-10 validation score.
                    self.assertNotIn('X_val', latest[0])
                    self.assertAlmostEqual(latest[0]['best_val_mean'], .2)
                for state in latest:
                    completed = state['completed_round']
                    self.assertEqual(state['server_adapter']['weight'].item(), completed)
                    self.assertEqual(state['training_state']['local_steps'], completed)
                    self.assertEqual(state['efficiency']['communication_bytes'], 30 * completed)
                with next(Path(tmp).glob('*_metrics.csv')).open() as f:
                    self.assertEqual([int(row['round']) for row in csv.DictReader(f)], eval_rounds)
                with next(Path(tmp).glob('*_loss.csv')).open() as f:
                    self.assertEqual([int(row['round']) for row in csv.DictReader(f)],
                                     list(range(1, last_rounds[-1] + 1)))

                restored = FakeAlgorithm(args)
                restored.load_training_state_dict = lambda state: setattr(
                    restored, 'restored_steps', state['local_steps'])
                best_path = str(next(p for p in Path(tmp).glob('*.pth')
                                     if not p.name.endswith('_last.pth')))
                resumed = load_vlm_resume(restored, best_path)
                self.assertEqual(resumed['start_iter'], last_rounds[-1])
                self.assertEqual(restored.restored_steps, last_rounds[-1])
                self.assertAlmostEqual(resumed['best_val_mean'], best[-1]['X_val'])
                self.assertEqual(resumed['best_no_improve'], latest[-1]['best_no_improve'])

    def test_interval_is_positive_and_does_not_invalidate_existing_checkpoints(self):
        for method in main_vlm.VLM_ALGORITHMS:
            with self.subTest(method=method):
                args = main_vlm.parse_args(['--alg', method])
                original = _fingerprint(args)
                del args.checkpoint_every
                self.assertEqual(_fingerprint(args), original)
                args.checkpoint_every = 5
                self.assertEqual(_fingerprint(args), original)
        for invalid in ('0', '-1'):
            with self.subTest(interval=invalid), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as caught:
                    main_vlm.parse_args(['--checkpoint_every', invalid])
                self.assertEqual(caught.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
