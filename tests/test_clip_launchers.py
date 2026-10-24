"""Model-specific CLIP entries, executable snapshots and queue isolation; no GPU training."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from tools.clip.run_clip_unified import snapshot_code
from util.clip.protocol import (ROOT, METHODS, LORA_METHODS, FULL_LORA_METHODS,
                                        PROMPT_METHODS, ADAPTER_METHODS, SELECTIVE_METHODS, sha256_file)

ENTRIES = {'biomedclip': 'run_biomedclip_benchmark.sh', 'openai_clip': 'run_openai_clip_benchmark.sh'}


def option(argv, name):
    return argv[argv.index('--' + name) + 1]


class CLIPLauncherTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name)
        self.output = self.base / 'output with spaces'
        self.env = {**os.environ, 'CLIP_PLAN_ONLY': '1', 'CLIP_UNIFIED_PYTHON': sys.executable,
                    'CLIP_UNIFIED_SAVE_DIR': str(self.output), 'CLIP_BACKBONES': 'both',
                    'CLIP_UNIFIED_DATA_ROOT': str(self.base / 'data with spaces'),
                    'CLIP_UNIFIED_ASSETS': str(self.base / 'assets with spaces'),
                    'CUDA_VISIBLE_DEVICES': '3,5'}

    def launch(self, backbone, *args, source=ROOT, env=None):
        return subprocess.run(['bash', str(source / ENTRIES[backbone]), *args],
                              cwd=self.base, env=self.env if env is None else env,
                              capture_output=True, text=True, timeout=30)

    def plan(self, backbone, *args, **kwargs):
        process = self.launch(backbone, *args, **kwargs)
        self.assertEqual(process.returncode, 0, process.stderr)
        return [json.loads(row) for row in process.stdout.splitlines()]

    def test_all_defaults_are_fixed_models_with_same_78_folds_and_234_trials(self):
        normalized = {}
        for backbone in ENTRIES:
            tasks = self.plan(backbone)
            self.assertEqual(len(tasks), 78)
            self.assertEqual(sum(t['trials'] for t in tasks), 234)
            self.assertEqual({(t['method'], t['fold']) for t in tasks},
                             {(method, fold) for method in METHODS for fold in range(6)})
            self.assertEqual(len({t['output'] for t in tasks}), 78)
            normalized[backbone] = {}
            for task in tasks:
                self.assertEqual(task['backbone'], backbone)
                args = task['command']
                expected = dict(backbone=backbone, batch='32', eval_batch='32', local_epochs='1',
                                rounds='200', eval_every='1', checkpoint_every='10',
                                min_train_rounds='50', patience='40', min_delta='0.001')
                for key, value in expected.items():
                    self.assertEqual(args.count('--' + key), 1)
                    self.assertEqual(option(args, key), value)
                self.assertIn('--search', args)
                self.assertIn('--resume', args)
                self.assertEqual(Path(task['output']).parts[-3:],
                                 (backbone, task['method'], f"unseen{task['fold']}_seed0"))
                args = list(args)
                for flag in ('backbone', 'output'):
                    args[args.index('--' + flag) + 1] = '<model-specific>'
                normalized[backbone][task['method'], task['fold']] = args
        self.assertEqual(normalized['biomedclip'], normalized['openai_clip'])
        self.assertFalse(self.output.exists(), 'plan mode must not create result directories')

    def test_family_groups_and_single_fold_options(self):
        groups = {'lora': LORA_METHODS, 'full_lora': FULL_LORA_METHODS, 'prompt': PROMPT_METHODS,
                  'adapter': ADAPTER_METHODS, 'selective': SELECTIVE_METHODS}
        for backbone in ENTRIES:
            for group, methods in groups.items():
                tasks = self.plan(backbone, '0,2', group, 'all')
                self.assertEqual(len(tasks), len(methods) * 6)
                self.assertEqual({t['method'] for t in tasks}, set(methods))
            task, = self.plan(backbone, '', 'fedspu', '5', '--seed', '7', '--single_lr')
            self.assertEqual((task['fold'], task['trials']), (5, 1))
            self.assertEqual(option(task['command'], 'seed'), '7')
            self.assertNotIn('--search', task['command'])
        self.assertFalse(self.output.exists())

    def test_invalid_arguments_do_not_launch_or_override_entry_model(self):
        invalid = [('0,0', 'all', 'all'), ('0', 'unknown', 'all'), ('0', 'fedclip', '6'),
                   ('0', 'all', 'all', 'extra'), ('0', 'lora', 'all', '--backbones', 'both'),
                   ('0', 'lora', 'all', '--backbones=openai_clip'),
                   ('0', 'lora', 'all', '--backbon', 'biomedclip')]
        for backbone in ENTRIES:
            for arguments in invalid:
                with self.subTest(backbone=backbone, arguments=arguments):
                    process = self.launch(backbone, *arguments)
                    self.assertEqual(process.returncode, 2, process.stderr)
                    self.assertEqual(process.stdout, '')
        self.assertFalse(self.output.exists())

    def test_snapshot_includes_new_entries_and_can_plan_from_another_directory(self):
        code = self.base / 'code snapshot'
        hashes = snapshot_code(code)
        for name in (*ENTRIES.values(), 'tools/clip/run_clip_benchmark.sh', 'tools/clip/run_clip_unified.py'):
            self.assertEqual(hashes[name], sha256_file(code / name))
        self.assertNotIn('run_clip_lora_benchmark.sh', hashes)
        for backbone in ENTRIES:
            task, = self.plan(backbone, '0', 'fedclip', '2', source=code)
            self.assertEqual(task['backbone'], backbone)
        self.assertFalse(self.output.exists())

    def simulated_training_env(self, failure=''):
        # Only the queue/snapshot code runs: the training interpreter and nvidia-smi are stubs.
        stub = self.base / 'training-python'
        stub.write_text(f'#!{sys.executable}\n' + '''import json, os, sys
from pathlib import Path
args = sys.argv[1:]
def option(name): return args[args.index('--' + name) + 1]
if '--alg' not in args:
    print(json.dumps({'summary_args': args}))
    raise SystemExit(0)
if '--validate_only' in args:
    print('validated')
    raise SystemExit(0)
if option('alg') == os.environ.get('FAIL_METHOD'):
    raise SystemExit(7)
output = Path(option('output'))
output.mkdir(parents=True, exist_ok=True)
(output / 'result.json').write_text(json.dumps({'args': args, 'gpu': os.environ['CUDA_VISIBLE_DEVICES']}))
''')
        stub.chmod(0o700)
        nvidia = self.base / 'nvidia-smi'
        nvidia.write_text(f'#!{sys.executable}\nprint(80000)\n')
        nvidia.chmod(0o700)
        return {**self.env, 'CLIP_PLAN_ONLY': '0', 'FAIL_METHOD': failure,
                'PATH': str(self.base) + os.pathsep + os.environ['PATH']}, stub

    def test_concurrent_model_entries_keep_snapshots_preflight_outputs_and_queues_separate(self):
        env, stub = self.simulated_training_env()
        with ThreadPoolExecutor(max_workers=2) as pool:
            futures = {backbone: pool.submit(self.launch, backbone, '0,2', 'adapter', '0',
                       '--python', str(stub), '--seed', '7', env=env) for backbone in ENTRIES}
            for future in futures.values():
                process = future.result()
                self.assertEqual(process.returncode, 0, process.stderr)
                self.assertEqual(option(json.loads(process.stdout)['summary_args'], 'seed'), '7')
        runs = list((self.output / '_run').iterdir())
        self.assertEqual(len(runs), 2)
        observed = set()
        for run in runs:
            manifest = json.loads((run / 'launch_manifest.json').read_text())
            status = json.loads((run / 'queue_status.json').read_text())
            self.assertEqual(status['status'], 'completed')
            self.assertEqual((manifest['fold_experiments'], manifest['training_trials']), (3, 9))
            self.assertEqual(status['counts']['completed'], 3)
            backbones = {t['backbone'] for t in manifest['tasks']}
            self.assertEqual(len(backbones), 1)
            backbone = next(iter(backbones))
            observed.add(backbone)
            self.assertEqual([p.name for p in run.glob('preflight_*.log')], [f'preflight_{backbone}.log'])
            for task in status['tasks']:
                record = json.loads((Path(task['output']) / 'result.json').read_text())
                self.assertEqual(option(record['args'], 'backbone'), backbone)
                self.assertEqual(option(record['args'], 'seed'), '7')
                self.assertIn(record['gpu'], ('0', '2'))
        self.assertEqual(observed, set(ENTRIES))

    def test_failed_training_is_recorded_and_returns_failure(self):
        env, stub = self.simulated_training_env(failure='fedmedclip')
        process = self.launch('biomedclip', '0,2', 'adapter', '0', '--python', str(stub), env=env)
        self.assertEqual(process.returncode, 1, process.stderr)
        run, = (self.output / '_run').iterdir()
        status = json.loads((run / 'queue_status.json').read_text())
        self.assertEqual(status['status'], 'completed_with_failures')
        self.assertEqual((status['counts']['failed'], status['counts']['completed']), (1, 2))


if __name__ == '__main__':
    unittest.main()
