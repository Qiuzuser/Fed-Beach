"""main_sam.py 主循环、汇总脚本和启动脚本的 CPU 回归测试：用小模型替身代替 SAM，不需要 GPU、数据或权重。"""

import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

import main_sam
from alg.SAM.fedavg_sam import FedAvgSAM
from tests.test_sam_components import TinySegmenter, tiny_dataset
from tools.sam import summarize_sam

ROOT = Path(__file__).resolve().parents[1]
TRAIN_SIZES = {0: 6, 1: 4, 2: 2, 3: 3}


def fake_loaders(args, unseen):
    visible = [c for c in range(4) if c != unseen]
    train = {c: DataLoader(tiny_dataset(TRAIN_SIZES[c], seed=10 + c), batch_size=args.batch,
                           shuffle=True, generator=torch.Generator()) for c in visible}
    val = {c: DataLoader(tiny_dataset(3, seed=20 + c), batch_size=args.eval_batch) for c in visible}
    test = {c: DataLoader(tiny_dataset(3, seed=30 + c), batch_size=args.eval_batch) for c in visible}
    return train, val, test, DataLoader(tiny_dataset(5, seed=40 + unseen), batch_size=args.eval_batch)


def run(save_path, *extra, unseen=3):
    args = _legacy_args(['--recipe', 'legacy', '--eval_every', '5', '--device', 'cpu', '--num_workers', '0', '--save_path', save_path,
                                '--batch', '2', '--eval_batch', '4', '--lr', '0.01', *extra])
    with patch('network.SAM.sam_seg.build_sam_segmenter', lambda a: TinySegmenter()), \
            patch('main_sam.get_nuclei_loaders', fake_loaders):
        main_sam.run_single_experiment(args, unseen)
    prefix = os.path.join(save_path, f'{args.alg}_unseen{unseen}_seed0')
    with open(prefix + '_result.json') as f:
        result = json.load(f)
    return prefix, result


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def check_best_checkpoint_and_early_stop(test, runner):
    """严格新高就保存最佳（包括不足 min_delta 的新高）；只有超过 min_delta 才清零早停计数；
    patience 按评估次数计；最佳权重在任意评估轮单独保存，不依赖每 10 轮的最新 checkpoint。
    runner(save_path, *extra) 跑一折并返回 (prefix, result)，供各方法共用。"""
    x_by_round = {5: 0.5000, 10: 0.5005, 15: 0.5008, 20: 0.4000}
    states = {}

    def scripted_evaluate(method, val_loaders, test_loaders, unseen_loader, device):
        round_num = 5 * (len(states) + 1)
        states[round_num] = copy.deepcopy(method.state_dict())
        x = x_by_round[round_num]
        details = {key: {} for key in ('G_val', 'P_val', 'G_test', 'P_test', 'U')}
        return {'G_val': x, 'P_val': x, 'X_val': x, 'A_G': x, 'A_P': x, 'A_U': x, 'O_bar': x,
                'details': details}

    with tempfile.TemporaryDirectory() as tmp, patch('main_sam.evaluate_round', scripted_evaluate):
        prefix, result = runner(tmp, '--iters', '60', '--patience', '3', '--min_train_rounds', '10')
        test.assertEqual([e['improved'] for e in read_jsonl(prefix + '_evals.jsonl')],
                         [True, True, True, False])
        # 第 15 轮的 0.5008 只比第 5 轮高 0.0008，仍是最佳；早停基准停在第 5 轮，3 次评估后在第 20 轮停止
        test.assertEqual((result['best_round'], result['X_val']), (15, 0.5008))
        test.assertEqual((result['stopped_round'], result['stopped_early']), (20, True))
        best = torch.load(prefix + '.pth', weights_only=False)
        last = torch.load(prefix + '_last.pth', weights_only=False)
        test.assertEqual((best['round'], last['round']), (15, 20))
        for name, value in states[15]['global_state'].items():
            test.assertTrue(torch.equal(best['method']['global_state'][name], value), name)
        test.assertFalse(all(torch.equal(states[20]['global_state'][n], v)
                             for n, v in best['method']['global_state'].items()))
        selection = last['selection']
        test.assertEqual((selection['best_x_val'], selection['early_stop_ref'], selection['bad_evaluations']),
                         (0.5008, 0.5, 3))


class MainLoopTests(unittest.TestCase):
    def test_resume_after_crash_matches_uninterrupted_run(self):
        common = ['--iters', '10', '--eval_every', '2', '--checkpoint_every', '4', '--patience', '0']
        with tempfile.TemporaryDirectory() as tmp:
            full_prefix, full = run(os.path.join(tmp, 'full'), *common)

            original = FedAvgSAM.client_train

            def crash_in_round_7(self, client_id, loader, round_idx):
                if round_idx == 6:
                    raise RuntimeError('simulated crash')
                return original(self, client_id, loader, round_idx)

            with patch.object(FedAvgSAM, 'client_train', crash_in_round_7):
                with self.assertRaisesRegex(RuntimeError, 'simulated crash'):
                    run(os.path.join(tmp, 'crash'), *common)
            crash_prefix = os.path.join(tmp, 'crash', 'fedavg_sam_unseen3_seed0')
            self.assertEqual(torch.load(crash_prefix + '_last.pth', weights_only=False)['round'], 4)
            _, resumed = run(os.path.join(tmp, 'crash'), *common, '--resume')

            self.assertEqual(resumed, full)
            rounds = read_jsonl(crash_prefix + '_rounds.jsonl')
            self.assertEqual([r['round'] for r in rounds], list(range(1, 11)))
            self.assertEqual([r['loss'] for r in rounds],
                             [r['loss'] for r in read_jsonl(full_prefix + '_rounds.jsonl')])
            self.assertEqual(read_jsonl(crash_prefix + '_evals.jsonl'), read_jsonl(full_prefix + '_evals.jsonl'))
            for suffix in ('.pth', '_last.pth'):
                a = torch.load(full_prefix + suffix, weights_only=False)
                b = torch.load(crash_prefix + suffix, weights_only=False)
                self.assertEqual(a['round'], b['round'])
                state_a = a['method']['global_state']
                for name, value in b['method']['global_state'].items():
                    self.assertTrue(torch.equal(value, state_a[name]), name)

    def test_early_stopping_and_efficiency_at_best_and_stop(self):
        with tempfile.TemporaryDirectory() as tmp:
            # lr=0：模型不变，验证 X 恒定，第一次评估后每次都记为未改善
            prefix, result = run(tmp, '--lr', '0', '--iters', '60', '--patience', '2',
                                 '--min_train_rounds', '20')
            self.assertEqual((result['best_round'], result['stopped_round'], result['stopped_early']),
                             (5, 20, True))
            self.assertEqual([e['round'] for e in read_jsonl(prefix + '_evals.jsonl')], [5, 10, 15, 20])
            per_round = 3 * 2 * 4 * sum(p.numel() for p in TinySegmenter().parameters() if p.requires_grad)
            self.assertEqual(result['efficiency_at_best']['comm_bytes'], 5 * per_round)
            self.assertEqual(result['efficiency_at_stop']['comm_bytes'], 20 * per_round)
            self.assertEqual(result['A_P'], result['A_G'])
            self.assertAlmostEqual(result['O_bar'], (result['A_G'] + result['A_P'] + result['A_U']) / 3)

            # 已经结束的实验再 --resume 不会重新训练，只重写结果
            with patch.object(FedAvgSAM, 'client_train', side_effect=AssertionError('retrained')):
                _, again = run(tmp, '--lr', '0', '--iters', '60', '--patience', '2',
                               '--min_train_rounds', '20', '--resume')
            self.assertEqual(again, result)

    def test_best_checkpoint_and_early_stop_are_separate(self):
        check_best_checkpoint_and_early_stop(self, run)

    def test_resume_rejects_a_different_configuration(self):
        with tempfile.TemporaryDirectory() as tmp:
            run(tmp, '--iters', '2', '--eval_every', '1', '--checkpoint_every', '1')
            with self.assertRaisesRegex(RuntimeError, 'different configuration'):
                run(tmp, '--iters', '2', '--eval_every', '1', '--checkpoint_every', '1',
                    '--weight_decay', '0.1', '--resume')


class SummaryAndLauncherTests(unittest.TestCase):
    def test_summary_table(self):
        def fake_result(fold, a_g, best_round):
            efficiency = {'trainable_params': 93_596_650, 'reference_params': 93_735_472,
                          'comm_bytes': best_round * 1024 ** 3, 'peak_cuda_bytes': 36 * 1024 ** 3}
            return {'alg': 'fedavg_sam', 'unseen_client': fold, 'best_round': best_round,
                    'stopped_round': best_round + 40, 'stopped_early': True, 'X_val': 0.8,
                    'A_G': a_g, 'A_P': a_g, 'A_U': 0.6, 'O_bar': (2 * a_g + 0.6) / 3,
                    'efficiency_at_best': efficiency,
                    'efficiency_at_stop': dict(efficiency, comm_bytes=(best_round + 40) * 1024 ** 3)}

        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, 'fedavg_sam'))
            for fold, a_g, best_round in ((0, 0.8, 30), (2, 0.9, 50)):
                with open(os.path.join(tmp, 'fedavg_sam', f'fedavg_sam_unseen{fold}_seed0_result.json'), 'w') as f:
                    json.dump(fake_result(fold, a_g, best_round), f)
            results = summarize_sam.collect(tmp, seed=0)
            md = summarize_sam.build_markdown(results, [], 'test', 4)
        row = next(line for line in md.splitlines()
                   if line.startswith('| FedAvg (Full FT) | 93.6M(99.85%) |'))
        cells = [c.strip() for c in row.strip('|').split('|')]
        self.assertEqual(cells[2:9], ['2/4（阶段统计）', '40.0±10.0', '80.0±10.0', '40.00±10.00 GiB',
                                      '80.00±10.00 GiB', '36.00±0.00 GiB', '0.8500±0.0500'])

    def test_launcher_plan_uses_the_protocol(self):
        env = dict(os.environ, SAM_PLAN_ONLY='1', SAM_PYTHON=sys.executable,
                   SAM_SPLIT_DIR='/prepared split with spaces')
        env.pop('SAM_SAVE_DIR', None)
        out = subprocess.run(['bash', 'run_sam_benchmark.sh', '1,2', 'fedavg_sam', 'all'], cwd=ROOT,
                             env=env, check=True, capture_output=True, text=True).stdout
        plans = [json.loads(line) for line in out.splitlines()]
        self.assertEqual([p['fold'] for p in plans], list(range(7)))
        for plan in plans:
            argv = plan['command']
            self.assertEqual(argv[argv.index('--split_dir') + 1], '/prepared split with spaces')
            self.assertEqual(argv[argv.index('--save_path') + 1], './result/SAM/nuclei_70_10_20/sam_unified_v1/sam/fedavg_sam')
            command = ' '.join(plan['command'])
            for flag in ('--batch 4', '--iters 200', '--eval_every 1', '--patience 40',
                         '--min_train_rounds 50', '--min_delta 0.001', '--checkpoint_every 10',
                         f'--unseen_client_id {plan["fold"]}', '--resume'):
                self.assertIn(flag, command)
        bad = subprocess.run(['bash', 'run_sam_benchmark.sh', '1', 'fedavg_sam', '7'], cwd=ROOT,
                             env=env, capture_output=True, text=True)
        self.assertEqual(bad.returncode, 2)



def _legacy_args(argv):
    from main_sam import parse_args
    return parse_args(['--recipe', 'legacy', '--eval_every', '5', '--patience', '8', *argv])

if __name__ == '__main__':
    unittest.main()
