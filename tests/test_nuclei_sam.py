"""Nuclei grouping, held-out isolation, backbone identity and single-class training."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

import main_sam
from datautil.sam import nuclei_split
from datautil.common.split_common import _load_array
from datautil.sam.nuclei_sam import get_nuclei_loaders, NucleiSegDataset
from network.SAM.sam_seg import SAMInputNormalization
from tests.test_sam_components import TinySegmenter
from tools.sam import summarize_sam

ROOT = Path(__file__).resolve().parents[1]


def fixture(root):
    """Small arrays plus actual file hashes; repeated source patients per client."""
    rows = []
    for cid, client in enumerate(nuclei_split.CLIENTS):
        for i in range(12):
            if client in ('MoNuSAC2018', 'MoNuSAC2020'):
                patient = i // 3 if client == 'MoNuSAC2020' else i
                name = f'TCGA-A{cid}-{patient:04X}-01Z-00-DX1_{i:03d}.npy'
            elif client == 'TNBC':
                name = f'{i // 3 + 1:02d}_{i % 3 + 1}.png.npy'
            else:
                name = f'{client}_{i}.npy'
            image = np.random.default_rng(cid * 100 + i).uniform(0, 255, (8, 8, 3))
            label = (image[..., :1] > 180).astype(np.uint8)
            values = {}
            for kind, folder, array in [('image', 'data_npy', image), ('label', 'label_npy', label)]:
                path = root / client / folder / name
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, array)
                _, info = _load_array(path)
                values.update({f'{kind}_{k}': v for k, v in info.items()})
            patient, grouping = nuclei_split.source_group(client, name)
            rows.append(dict(sample_id=f'{client}/{name}', client=client, filename=name,
                             patient_id=patient, grouping=grouping, foreground_pixels=int(label.sum()),
                             image_dtype=str(image.dtype), **values))
    return pd.DataFrame(rows)


class NucleiIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name) / 'source'
        cls.split = Path(cls.temporary.name) / 'split'
        cls.frame = fixture(cls.root)
        with patch.object(nuclei_split, 'audit_sources', return_value=cls.frame):
            cls.assigned, cls.manifest = nuclei_split.prepare_split(cls.root, cls.split)
        cls.checkpoint = Path(cls.temporary.name) / 'base.pth'
        cls.checkpoint.write_bytes(b'checkpoint identity for mocked model tests')

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def args(self, *extra):
        return main_sam.parse_args([
            '--dataset', 'nuclei', '--data_root', str(self.root), '--split_dir', str(self.split),
            '--sam_checkpoint', str(self.checkpoint), '--device', 'cpu', '--num_workers', '0',
            '--batch', '4', '--eval_batch', '4', *extra])

    def test_groups_are_indivisible_and_unknown_patients_are_disclosed(self):
        frame, manifest, _ = nuclei_split.load_split(self.root, self.split, verify_content=True)
        for column in ('group_id', 'patient_id'):
            grouped = frame[frame[column] != '']
            self.assertTrue(grouped.groupby(column).split.nunique().eq(1).all())
        self.assertFalse(manifest['patient_disjoint'])
        self.assertEqual(manifest['patient_unknown_clients'], nuclei_split.CLIENTS[:4])
        self.assertEqual(len(frame), 84)
        # Three-image groups cannot be cut to force a one-image validation set.
        local = frame[frame.client == 'MoNuSAC2020']
        self.assertTrue((local.groupby('split').size() % 3).eq(0).all())
        with self.assertRaises(FileExistsError):
            nuclei_split.prepare_split(self.root, self.split)

    def test_seed_reproduces_group_membership(self):
        repeated, _ = nuclei_split.assign_groups(self.frame, seed=0)
        self.assertEqual(repeated[['sample_id', 'split']].to_dict('records'),
                         self.assigned[['sample_id', 'split']].to_dict('records'))

    def test_pannuke_membership_does_not_depend_on_foreground_labels(self):
        altered = self.frame.copy()
        mask = altered.client.isin(nuclei_split.CLIENTS[:4])
        altered.loc[mask, 'foreground_pixels'] = 0
        assigned, _ = nuclei_split.assign_groups(altered, seed=0)
        columns = ['sample_id', 'split']
        selected = assigned.client.isin(nuclei_split.CLIENTS[:4])
        self.assertEqual(assigned.loc[selected, columns].to_dict('records'),
                         self.assigned.loc[selected, columns].to_dict('records'))
        changed, _ = nuclei_split.assign_groups(self.frame, seed=1)
        self.assertNotEqual(changed.loc[selected, columns].to_dict('records'),
                            self.assigned.loc[selected, columns].to_dict('records'))

    def test_seven_leave_one_out_folds_and_single_channel_batches(self):
        for unseen in range(7):
            args = self.args()
            train, val, test, target = get_nuclei_loaders(args, unseen)
            self.assertEqual(set(train), set(range(7)) - {unseen})
            self.assertEqual(len(target.dataset), 12)
            for cid in train:
                parts = [set(d[cid].dataset.files) for d in (train, val, test)]
                self.assertEqual(len(set.union(*parts)), 12)
                self.assertFalse(parts[0] & parts[1] or parts[0] & parts[2] or parts[1] & parts[2])
                images, masks = next(iter(train[cid]))
                self.assertEqual(masks.shape[1], 1)
                self.assertEqual(images.dtype, torch.float32)
                self.assertFalse(train[cid].drop_last)
            self.assertEqual(args.dataset_split_fingerprint, self.manifest['assignments_sha256'])

    def test_float_images_are_not_truncated_to_uint8(self):
        row = self.frame.iloc[0]
        dataset = NucleiSegDataset(self.root, row.client, [row.filename])
        x, _ = dataset[0]
        raw = np.load(self.root / row.client / 'data_npy' / row.filename)
        torch.testing.assert_close(x, torch.from_numpy(raw.transpose(2, 0, 1).astype(np.float32)) / 255)
        self.assertGreater(float((x * 255 - (x * 255).round()).abs().max()), .1)

    def test_invalid_patient_or_cross_domain_identity_is_rejected(self):
        broken = self.assigned.copy()
        indexes = broken.index[broken.client == 'MoNuSAC2020'][:3]
        broken.loc[indexes[0], 'split'] = 'train'
        broken.loc[indexes[1], 'split'] = 'test'
        with self.assertRaisesRegex(ValueError, 'crosses'):
            nuclei_split.validate_assignments(broken)
        broken = self.assigned.copy()
        broken.loc[0, 'patient_id'] = 'invented'
        with self.assertRaisesRegex(ValueError, 'identity'):
            nuclei_split.validate_assignments(broken)
        broken = self.assigned.copy()
        broken.loc[12, 'image_content_sha256'] = broken.loc[0, 'image_content_sha256']
        with self.assertRaisesRegex(ValueError, 'crosses'):
            nuclei_split.validate_assignments(broken)

    def test_both_backbones_complete_training_and_reject_cross_backbone_resume(self):
        def build(args):
            model = TinySegmenter()
            model.head = torch.nn.Conv2d(4, args.num_classes, 1)
            return model

        for backbone in ('sam', 'medsam'):
            with tempfile.TemporaryDirectory() as output:
                args = self.args('--backbone', backbone, '--iters', '2', '--checkpoint_every', '1',
                                 '--save_path', output)
                with patch('network.SAM.sam_seg.build_sam_segmenter', build), contextlib.redirect_stdout(io.StringIO()):
                    main_sam.run_single_experiment(args, 6)
                prefix = Path(output) / 'fedavg_sam_unseen6_seed0'
                result = json.loads(Path(str(prefix) + '_result.json').read_text())
                self.assertEqual((result['dataset'], result['class_names']), ('Nuclei', ['Nucleus']))
                self.assertEqual(result['model']['backbone'], backbone)
                self.assertEqual(len(result['model']['checkpoint_sha256']), 64)
                self.assertEqual(result['A_P'], result['A_G'])
                self.assertIn('nucleus_dice', result['details_at_best']['U'])
                self.assertNotIn('od_dice', result['details_at_best']['U'])
                with patch('network.SAM.sam_seg.build_sam_segmenter', build), contextlib.redirect_stdout(io.StringIO()):
                    args.resume = True
                    main_sam.run_single_experiment(args, 6)
                    args.backbone = 'medsam' if backbone == 'sam' else 'sam'
                    with self.assertRaisesRegex(RuntimeError, 'different configuration'):
                        main_sam.run_single_experiment(args, 6)
                md = summarize_sam.build_markdown({'fedavg_sam': {6: result}}, [], 'Nuclei', 7)
                self.assertIn('1/7', md)
                self.assertIn('MoNuSAC2018', md)
                self.assertIn('Nucleus', md)
                other = copy.deepcopy(result)
                other['model']['backbone'] = args.backbone
                with self.assertRaisesRegex(ValueError, 'backbones'):
                    summarize_sam.build_markdown({'fedavg_sam': {6: result, 5: other}}, [], 'mixed', 7)

    def test_launcher_plans_fourteen_separate_backbone_fold_jobs(self):
        env = dict(os.environ, SAM_PLAN_ONLY='1', SAM_PYTHON=sys.executable)
        for key in ('SAM_SAVE_DIR', 'SAM_SPLIT_DIR', 'SAM_INPUT_NORMALIZATION', 'SAM_RECIPE'):
            env.pop(key, None)
        plans = []
        for script in ('run_sam_benchmark.sh', 'run_medsam_benchmark.sh'):
            proc = subprocess.run(['bash', script, '1,3', 'fedavg_sam', 'all'],
                                  cwd=ROOT, env=env, check=True, capture_output=True, text=True)
            plans.extend(json.loads(line) for line in proc.stdout.splitlines())
        self.assertEqual({(p['backbone'], p['fold']) for p in plans},
                         {(b, f) for b in ('sam', 'medsam') for f in range(7)})
        self.assertEqual(len({p['log'] for p in plans}), 14)
        for plan in plans:
            args = main_sam.parse_args(plan['command'][3:])
            self.assertEqual((args.dataset, args.num_classes, args.eval_every, args.patience),
                             ('nuclei', 1, 1, 40))
            self.assertIn('/' + plan['backbone'] + '/', args.save_path)


class NormalizationTests(unittest.TestCase):
    def test_native_preprocessing_and_constant_images(self):
        image = torch.tensor([0., .5, 1.]).view(1, 3, 1, 1)
        sam = SAMInputNormalization('sam')
        expected = (image * 255 - torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1))
        expected /= torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
        torch.testing.assert_close(sam(image), expected)
        med = SAMInputNormalization('medsam')
        torch.testing.assert_close(med(image * .5 + .2), image)
        torch.testing.assert_close(med(torch.ones_like(image)), torch.zeros_like(image))
        torch.testing.assert_close(SAMInputNormalization('unit')(image), image)


if __name__ == '__main__':
    unittest.main()
