"""Four-source VQA membership, held-out isolation, hashes and actual loader paths."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PIL import Image

from datautil.vlm.vlm_split import CLIENT_NAMES, PROTOCOL, DEFAULT_SPLIT_DIR, load_fold
from datautil.vlm.prepare_data_vlm import fed_vqa_vlm
from datautil.common.split_common import SPLITS, sha256_file


class VLMDataSplitTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.bundle = self.root/'splits'/DEFAULT_SPLIT_DIR.name
        self.bundle.mkdir(parents=True)
        self.expected = {name: (1, 1, 1) for name in CLIENT_NAMES}
        self.patch = patch('datautil.vlm.vlm_split.EXPECTED_QA', self.expected)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.manifest = {'protocol': PROTOCOL, 'datasets': {}, 'dataset_files': {}, 'folds': []}
        for name in CLIENT_NAMES:
            self.manifest['datasets'][name] = {}
            self.manifest['dataset_files'][name] = {}
            for split in SPLITS:
                relative = f'{name}/{split}.json'
                image = f'{name}/{split}.png'
                (self.root/name).mkdir(exist_ok=True)
                Image.new('RGB', (8, 8), (25, 80, 125)).save(self.root/image)
                self.write(relative, [{'id': f'{name}/{split}', 'dataset': name,
                    'image': image, 'pixel_sha256': f'{name}/{split}', 'question': 'Is this normal?',
                    'answer': 'Yes', 'answer_type': 'CLOSED', 'split': split}])
                self.manifest['datasets'][name][split] = {'qa_records': 1}
                self.manifest['dataset_files'][name][split] = relative
        for index, target in enumerate(CLIENT_NAMES):
            visible = [name for name in CLIENT_NAMES if name != target]
            relative = f'folds/{index}.json'
            self.write(relative, {'held_out_dataset': target, 'source_datasets': visible,
                **{'source_'+split: {name: f'{name}/{split}.json' for name in visible} for split in SPLITS},
                'source_train_qa_counts': {name: 1 for name in visible}, 'source_exclusions': {},
                'unseen_test': {'files': [f'{target}/{s}.json' for s in SPLITS]}})
            self.manifest['folds'].append({'path': relative})
        self.update_hashes()

    def write(self, relative, value):
        path = self.bundle/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def update_hashes(self):
        self.manifest['output_file_hashes'] = {str(p.relative_to(self.bundle)): sha256_file(p)
            for p in self.bundle.rglob('*.json') if p.name != 'manifest.json'}
        self.write('manifest.json', self.manifest)

    def test_all_four_folds_train_three_clients_and_test_all_target_splits(self):
        for unseen in range(4):
            args = SimpleNamespace(root_dir=str(self.root), split_dir=None if unseen == 1 else str(self.bundle),
                                   unseen_client_id=unseen, seed=0, batch=2)
            train, val, test = fed_vqa_vlm(args)
            self.assertEqual(len(train), 3)
            self.assertEqual(len(args.unseen_data.dataset), 3)
            self.assertNotIn(CLIENT_NAMES[unseen], args.client_names)
            self.assertEqual(args.visible_client_ids, [i for i in range(4) if i != unseen])
            self.assertEqual(args.train_sample_counts, [1, 1, 1])
            images, questions, answers = next(iter(train[0]))
            self.assertEqual(images[0].mode, 'RGB')
            self.assertEqual((questions, answers), (['Is this normal?'], ['Yes']))
            self.assertEqual({r['split'] for r in args.unseen_data.dataset.records}, set(SPLITS))

    def test_modified_qa_file_fails_checksum(self):
        path = self.bundle/'SLAKE-EN/train.json'
        path.write_text(path.read_text()+' ')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            load_fold(self.root, self.bundle, 0)

    def test_source_target_overlap_is_rejected_even_with_updated_checksums(self):
        path = self.bundle/'VQA-RAD/train.json'
        rows = json.loads(path.read_text())
        rows[0]['pixel_sha256'] = 'SLAKE-EN/train'
        self.write('VQA-RAD/train.json', rows)
        self.update_hashes()
        with self.assertRaisesRegex(ValueError, 'overlap'):
            load_fold(self.root, self.bundle, 0)

    def test_empty_reference_is_rejected_in_source_and_held_out_pools(self):
        path = self.bundle/'SLAKE-EN/train.json'
        rows = json.loads(path.read_text())
        rows[0]['answer'] = ' \t\n'
        self.write('SLAKE-EN/train.json', rows)
        self.update_hashes()
        for unseen in range(4):
            with self.subTest(unseen=unseen), self.assertRaisesRegex(ValueError, 'Empty VQA reference'):
                load_fold(self.root, self.bundle, unseen)

    def test_image_paths_cannot_escape_data_root(self):
        path = self.bundle/'VQA-RAD/train.json'
        rows = json.loads(path.read_text())
        rows[0]['image'] = '../outside.png'
        self.write('VQA-RAD/train.json', rows)
        self.update_hashes()
        with self.assertRaisesRegex(ValueError, 'unsafe'):
            load_fold(self.root, self.bundle, 0, verify_images=False)


if __name__ == '__main__':
    unittest.main()
